"""Isolated child-process entry point that executes exactly one composite skill.

Launched by `agent.rsi.sandbox` as `python -I -S sandbox_child.py` with a scrubbed environment and
an empty working directory. This file deliberately depends on the standard library only (no
site-packages, no project imports) and talks to the parent exclusively through newline-delimited
JSON messages on stdin/stdout. The child never holds a reference to the real platform adapter:
every adapter or sub-skill call is forwarded to the parent as an RPC request that the parent
validates before acting on it.

Kernel limits applied before any untrusted code is compiled:
  - RLIMIT_CPU (soft = requested seconds, hard = soft + 1 s kernel granularity grace),
  - RLIMIT_AS (where the kernel supports it; reported back to the parent either way),
  - RLIMIT_FSIZE = 0, RLIMIT_CORE = 0, RLIMIT_NPROC = 0 (no file writes, cores, or forks),
  - RLIMIT_NOFILE = highest standard stream fd + 1 (no new files or sockets).

The module is importable without side effects so the parent can share protocol constants.
"""

from __future__ import annotations

import builtins
import json
import resource
import sys
import traceback
from typing import Any

MSG_INIT = "init"
MSG_READY = "ready"
MSG_RPC = "rpc"
MSG_RPC_RESULT = "rpc_result"
MSG_RPC_ERROR = "rpc_error"
MSG_RESULT = "result"
MSG_ERROR = "error"

ERR_LOAD = "load_error"
ERR_SKILL_EXCEPTION = "skill_exception"
ERR_MEMORY = "memory_error"
ERR_INVALID_RETURN = "invalid_return"

RPC_SUBSKILL = "subskill"

# RLIMIT_CPU has one-second kernel granularity: SIGXCPU fires at the soft limit and SIGKILL at the
# hard limit, so the hard limit sits exactly one granule above the soft limit.
CPU_HARD_LIMIT_GRACE_S = 1

INIT_REQUIRED_KEYS = frozenset(
    {"type", "skill_name", "source", "args", "adapter_methods", "subskills", "builtins", "cpu_time_s", "memory_bytes"}
)


class AdapterCallError(RuntimeError):
    """Raised inside the skill when the parent reports that a forwarded call failed."""


class ParentProtocolError(RuntimeError):
    """Raised when the parent sends a malformed or out-of-order message."""


def _send(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def _read_message() -> dict[str, Any]:
    line = sys.stdin.readline()
    if not line:
        raise ParentProtocolError("parent closed the RPC channel")
    msg = json.loads(line)
    if not isinstance(msg, dict):
        raise ParentProtocolError(f"expected a JSON object from parent, got {type(msg).__name__}")
    return msg


def apply_kernel_limits(cpu_time_s: int, memory_bytes: int) -> dict[str, Any]:
    """Apply irreversible (hard) resource limits to this process before running untrusted code."""
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_time_s, cpu_time_s + CPU_HARD_LIMIT_GRACE_S))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))

    address_space_error: str | None = None
    try:
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
    except (ValueError, OSError) as exc:
        # Darwin kernels reject RLIMIT_AS; the parent's resident-memory watchdog is then the
        # sole memory boundary, and the parent is told so explicitly.
        address_space_error = f"{type(exc).__name__}: {exc}"

    max_std_fd = max(sys.stdin.fileno(), sys.stdout.fileno(), sys.stderr.fileno())
    resource.setrlimit(resource.RLIMIT_NOFILE, (max_std_fd + 1, max_std_fd + 1))
    return {
        "address_space_rlimit": address_space_error is None,
        "address_space_rlimit_error": address_space_error,
    }


class _RpcChannel:
    def __init__(self) -> None:
        self._next_id = 0

    def call(self, method: str, params: dict[str, Any]) -> Any:
        self._next_id += 1
        rid = self._next_id
        _send({"type": MSG_RPC, "id": rid, "method": method, "params": params})
        reply = _read_message()
        if reply.get("id") != rid:
            raise ParentProtocolError(f"RPC reply id {reply.get('id')!r} does not match request {rid}")
        kind = reply.get("type")
        if kind == MSG_RPC_RESULT:
            return reply.get("result")
        if kind == MSG_RPC_ERROR:
            raise AdapterCallError(str(reply.get("error")))
        raise ParentProtocolError(f"unexpected RPC reply type {kind!r}")


def _bind_params(method: str, param_names: list[str], args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    if len(args) > len(param_names):
        raise TypeError(f"{method}() takes {len(param_names)} arguments, got {len(args)}")
    bound = dict(zip(param_names, args))
    for key, value in kwargs.items():
        if key not in param_names:
            raise TypeError(f"{method}() got an unexpected keyword argument {key!r}")
        if key in bound:
            raise TypeError(f"{method}() got multiple values for argument {key!r}")
        bound[key] = value
    missing = [p for p in param_names if p not in bound]
    if missing:
        raise TypeError(f"{method}() missing required arguments: {missing}")
    return bound


def build_adapter_proxy(channel: _RpcChannel, adapter_methods: dict[str, list[str]]) -> Any:
    """Build an attribute-free proxy exposing only the allowed adapter methods as RPC stubs."""

    def make_method(name: str, param_names: list[str]) -> Any:
        def method(_self: Any, *args: Any, **kwargs: Any) -> Any:
            return channel.call(name, _bind_params(name, param_names, args, kwargs))

        method.__name__ = name
        return method

    attrs: dict[str, Any] = {"__slots__": ()}
    for name, params in adapter_methods.items():
        attrs[name] = make_method(name, list(params))
    return type("AdapterProxy", (), attrs)()


def build_subskill_stub(channel: _RpcChannel, name: str) -> Any:
    """Sub-skills keep the in-process calling convention `sub_skill(adapter, args=None)`."""

    def call(_adapter: Any, args: Any = None) -> Any:
        return channel.call(RPC_SUBSKILL, {"name": name, "args": {} if args is None else args})

    call.__name__ = name
    return call


def _error(kind: str, detail: str) -> None:
    _send({"type": MSG_ERROR, "kind": kind, "detail": detail})


def _run(init: dict[str, Any]) -> None:
    channel = _RpcChannel()
    skill_name = str(init["skill_name"])
    try:
        safe_builtins = {name: getattr(builtins, name) for name in init["builtins"]}
        namespace: dict[str, Any] = {"__builtins__": safe_builtins}
        for sub_name in init["subskills"]:
            namespace[str(sub_name)] = build_subskill_stub(channel, str(sub_name))
        proxy = build_adapter_proxy(channel, dict(init["adapter_methods"]))
        code = compile(str(init["source"]), f"<composite_skill:{skill_name}>", "exec")
        exec(code, namespace, namespace)  # noqa: S102 - this process is the isolation boundary.
        fn = namespace[skill_name]
    except MemoryError:
        _error(ERR_MEMORY, "MemoryError while loading skill")
        return
    except BaseException:  # noqa: BLE001 - every load failure is reported to the parent.
        _error(ERR_LOAD, traceback.format_exc())
        return

    try:
        result = fn(proxy, init["args"])
    except MemoryError:
        _error(ERR_MEMORY, "MemoryError while executing skill")
        return
    except ParentProtocolError:
        raise
    except BaseException:  # noqa: BLE001 - every skill failure is reported to the parent.
        _error(ERR_SKILL_EXCEPTION, traceback.format_exc())
        return

    if not isinstance(result, dict):
        _error(ERR_INVALID_RETURN, f"skill must return a dict, got {type(result).__name__}")
        return
    try:
        payload = json.dumps({"type": MSG_RESULT, "result": result})
    except (TypeError, ValueError) as exc:
        _error(ERR_INVALID_RETURN, f"skill result is not JSON-serializable: {exc}")
        return
    sys.stdout.write(payload + "\n")
    sys.stdout.flush()


def main() -> int:
    init = _read_message()
    missing = INIT_REQUIRED_KEYS - set(init)
    if init.get("type") != MSG_INIT or missing:
        raise ParentProtocolError(f"malformed init message (missing={sorted(missing)})")
    status = apply_kernel_limits(int(init["cpu_time_s"]), int(init["memory_bytes"]))
    _send({"type": MSG_READY, **status})
    _run(init)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
