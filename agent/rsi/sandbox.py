"""Process-isolated execution of AST-validated composite skills (second security layer).

`validate_skill_code_ast` is a static filter, not a security boundary. Every composite skill is
therefore executed in a fresh child interpreter (`sys.executable -I -S agent/rsi/sandbox_child.py`)
with:
  - a scrubbed environment (`env={}`) and an empty temporary working directory,
  - kernel rlimits on CPU time, address space (where the kernel supports it), file size,
    process count, core dumps, and open file descriptors,
  - a parent-side resident-memory watchdog (the only memory boundary on Darwin, whose kernel
    rejects RLIMIT_AS),
  - a mandatory wall-clock deadline,
  - no reference to the real adapter: the child gets a proxy whose methods forward JSON-RPC
    requests over stdin/stdout to `AdapterRpcGateway`, which validates them on the caller's thread.

Every crash, timeout, limit breach, protocol violation, or skill exception is returned as an
explicit failed `SandboxOutcome`; nothing is swallowed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import io
import json
import logging
import math
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import IO, Any, Protocol, Sequence

from agent.rsi import sandbox_child as proto
from agent.rsi.sandbox_gateway import RpcCallFailed, RpcRejected, to_jsonable
from agent.rsi.sandbox_memory import ProcessMemoryProbe, create_memory_probe

logger = logging.getLogger(__name__)

CHILD_SCRIPT = Path(proto.__file__).resolve()
_EOF = object()


@dataclass(frozen=True)
class SandboxLimits:
    """Resource budget for one sandboxed skill invocation (all fields required, no defaults)."""

    wall_timeout_s: float
    cpu_time_s: int
    memory_bytes: int
    memory_poll_interval_s: float

    def __post_init__(self) -> None:
        for name in ("wall_timeout_s", "memory_poll_interval_s"):
            val = getattr(self, name)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"SandboxLimits.{name} must be a positive finite number, got {val!r}")
        for name in ("cpu_time_s", "memory_bytes"):
            val = getattr(self, name)
            if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                raise ValueError(f"SandboxLimits.{name} must be a positive integer, got {val!r}")
        if self.memory_poll_interval_s >= self.wall_timeout_s:
            raise ValueError("SandboxLimits.memory_poll_interval_s must be shorter than wall_timeout_s")


class SandboxFailureKind(str, Enum):
    TIMEOUT = "timeout"
    CPU_LIMIT = "cpu_limit"
    MEMORY_LIMIT = "memory_limit"
    CRASH = "crash"
    LOAD_ERROR = "load_error"
    SKILL_EXCEPTION = "skill_exception"
    INVALID_RETURN = "invalid_return"
    PROTOCOL_VIOLATION = "protocol_violation"


_CHILD_ERROR_KINDS = {
    proto.ERR_LOAD: SandboxFailureKind.LOAD_ERROR,
    proto.ERR_SKILL_EXCEPTION: SandboxFailureKind.SKILL_EXCEPTION,
    proto.ERR_MEMORY: SandboxFailureKind.MEMORY_LIMIT,
    proto.ERR_INVALID_RETURN: SandboxFailureKind.INVALID_RETURN,
}


@dataclass(frozen=True)
class SandboxOutcome:
    skill_name: str
    ok: bool
    result: dict[str, Any] | None
    failure_kind: SandboxFailureKind | None
    detail: str
    wall_s: float
    rpc_calls: int
    peak_memory_bytes: int
    address_space_rlimit: bool | None
    rejected_methods: tuple[str, ...] = field(default_factory=tuple)

    def as_skill_result(self) -> dict[str, Any]:
        """Skill return value on success, otherwise an explicit failure receipt."""
        if self.ok and self.result is not None:
            return self.result
        return {
            "ok": False,
            "stage": "sandbox",
            "sandbox_failure": {
                "skill": self.skill_name,
                "kind": self.failure_kind.value if self.failure_kind else "unknown",
                "detail": self.detail,
                "wall_s": round(self.wall_s, 3),
                "rpc_calls": self.rpc_calls,
                "peak_memory_bytes": self.peak_memory_bytes,
            },
        }


class SandboxGateway(Protocol):
    @property
    def adapter_methods(self) -> dict[str, list[str]]: ...

    @property
    def subskill_names(self) -> frozenset[str]: ...

    def dispatch(self, method: Any, params: Any) -> Any: ...


class _LinePump(threading.Thread):
    """Forwards child stdout lines into a queue so the caller can wait with a deadline."""

    def __init__(self, stream: IO[bytes], sink: queue.Queue[Any]) -> None:
        super().__init__(daemon=True)
        self._stream = stream
        self._sink = sink

    def run(self) -> None:
        try:
            for line in iter(self._stream.readline, b""):
                self._sink.put(line)
        except (OSError, ValueError):
            pass  # Stream closed during teardown; EOF is signalled below either way.
        finally:
            self._sink.put(_EOF)


class _StderrTail(threading.Thread):
    """Drains child stderr (avoids pipe back-pressure) keeping only the most recent buffer."""

    def __init__(self, stream: IO[bytes]) -> None:
        super().__init__(daemon=True)
        self._stream = stream
        self._chunks: list[bytes] = []

    def run(self) -> None:
        try:
            for chunk in iter(lambda: self._stream.read1(io.DEFAULT_BUFFER_SIZE), b""):
                self._chunks = (self._chunks + [chunk])[-2:]
        except (OSError, ValueError):
            return

    def text(self) -> str:
        return b"".join(self._chunks)[-io.DEFAULT_BUFFER_SIZE :].decode("utf-8", errors="replace")


class _MemoryWatchdog(threading.Thread):
    """Kills the child as soon as its resident footprint exceeds the configured budget."""

    def __init__(self, proc: subprocess.Popen[bytes], probe: ProcessMemoryProbe, limits: SandboxLimits) -> None:
        super().__init__(daemon=True)
        self._proc = proc
        self._probe = probe
        self._limit = limits.memory_bytes
        self._interval = limits.memory_poll_interval_s
        self._stop_evt = threading.Event()
        self.peak_bytes = 0
        self.breached_bytes: int | None = None

    def run(self) -> None:
        # `returncode` is checked around each sample so a reaped (possibly reused) PID is never
        # measured or signalled; `Popen.kill` is itself a no-op once the child was reaped.
        while not self._stop_evt.is_set() and self._proc.returncode is None:
            current = self._probe.resident_bytes(self._proc.pid)
            if current is None or self._proc.returncode is not None:
                return
            self.peak_bytes = max(self.peak_bytes, current)
            if current > self._limit:
                self.breached_bytes = current
                self._proc.kill()
                return
            self._stop_evt.wait(self._interval)

    def stop(self) -> None:
        self._stop_evt.set()
        self.join()


class _SandboxSession:
    def __init__(
        self,
        *,
        skill_name: str,
        limits: SandboxLimits,
        gateway: SandboxGateway,
        probe: ProcessMemoryProbe,
        hard_deadline: float,
    ) -> None:
        self._skill_name = skill_name
        self._limits = limits
        self._gateway = gateway
        self._probe = probe
        self._deadline = hard_deadline
        self._t0 = time.monotonic()
        self._rpc_calls = 0
        self._address_space_rlimit: bool | None = None
        self._rejected: list[str] = []
        self._proc: subprocess.Popen[bytes] | None = None
        self._watchdog: _MemoryWatchdog | None = None
        self._stderr: _StderrTail | None = None
        self._lines: queue.Queue[Any] = queue.Queue()

    def run(self, init_message: dict[str, Any]) -> SandboxOutcome:
        workdir = tempfile.mkdtemp(prefix="fulcrum_skill_sandbox_")
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-S", str(CHILD_SCRIPT)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={},
                cwd=workdir,
                close_fds=True,
                start_new_session=True,
            )
            assert self._proc.stdout is not None and self._proc.stderr is not None
            _LinePump(self._proc.stdout, self._lines).start()
            self._stderr = _StderrTail(self._proc.stderr)
            self._stderr.start()
            self._watchdog = _MemoryWatchdog(self._proc, self._probe, self._limits)
            self._watchdog.start()
            return self._converse(init_message)
        finally:
            self._teardown()
            shutil.rmtree(workdir, ignore_errors=True)

    # -- conversation -------------------------------------------------------------------------

    def _converse(self, init_message: dict[str, Any]) -> SandboxOutcome:
        if not self._send(init_message):
            return self._classify_exit()
        while True:
            remaining = self._deadline - time.monotonic()
            if remaining <= 0:
                return self._timeout()
            try:
                line = self._lines.get(timeout=remaining)
            except queue.Empty:
                return self._timeout()
            if line is _EOF:
                return self._classify_exit()
            try:
                msg = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                return self._fail(SandboxFailureKind.PROTOCOL_VIOLATION, f"non-JSON line from child: {line[:200]!r}")
            if not isinstance(msg, dict):
                return self._fail(SandboxFailureKind.PROTOCOL_VIOLATION, f"child sent {type(msg).__name__}, expected object")
            kind = msg.get("type")
            if kind == proto.MSG_READY:
                self._address_space_rlimit = bool(msg.get("address_space_rlimit"))
                continue
            if self._address_space_rlimit is None:
                return self._fail(SandboxFailureKind.PROTOCOL_VIOLATION, f"child sent {kind!r} before confirming kernel limits")
            if kind == proto.MSG_RPC:
                failure = self._serve_rpc(msg)
                if failure is not None:
                    return failure
                continue
            if kind == proto.MSG_RESULT:
                result = msg.get("result")
                if not isinstance(result, dict):
                    return self._fail(SandboxFailureKind.INVALID_RETURN, f"result is {type(result).__name__}, expected dict")
                return self._outcome(True, result, None, "ok")
            if kind == proto.MSG_ERROR:
                err_kind = _CHILD_ERROR_KINDS.get(str(msg.get("kind")))
                if err_kind is None:
                    return self._fail(SandboxFailureKind.PROTOCOL_VIOLATION, f"unknown child error kind {msg.get('kind')!r}")
                return self._fail(err_kind, str(msg.get("detail", "")))
            return self._fail(SandboxFailureKind.PROTOCOL_VIOLATION, f"unknown message type {kind!r}")

    def _serve_rpc(self, msg: dict[str, Any]) -> SandboxOutcome | None:
        rid = msg.get("id")
        method = msg.get("method")
        self._rpc_calls += 1
        try:
            result = to_jsonable(self._gateway.dispatch(method, msg.get("params")))
            reply = {"type": proto.MSG_RPC_RESULT, "id": rid, "result": result}
        except RpcRejected as exc:
            self._rejected.append(str(method))
            return self._fail(SandboxFailureKind.PROTOCOL_VIOLATION, f"rejected RPC: {exc}")
        except (RpcCallFailed, TypeError) as exc:
            logger.warning("sandboxed skill %r: RPC %r reported back as error: %s", self._skill_name, method, exc)
            reply = {"type": proto.MSG_RPC_ERROR, "id": rid, "error": f"{type(exc).__name__}: {exc}"}
        if time.monotonic() >= self._deadline:
            return self._timeout()
        if not self._send(reply):
            return self._classify_exit()
        return None

    def _send(self, message: dict[str, Any]) -> bool:
        assert self._proc is not None and self._proc.stdin is not None
        try:
            self._proc.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError):
            return False

    # -- termination --------------------------------------------------------------------------

    def _timeout(self) -> SandboxOutcome:
        budget = self._deadline - self._t0
        return self._fail(SandboxFailureKind.TIMEOUT, f"wall-clock deadline of {budget:.3f}s exceeded")

    def _classify_exit(self) -> SandboxOutcome:
        assert self._proc is not None and self._watchdog is not None
        try:
            rc = self._proc.wait(timeout=max(0.0, self._deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            return self._timeout()
        self._watchdog.stop()
        if self._watchdog.breached_bytes is not None:
            return self._fail(
                SandboxFailureKind.MEMORY_LIMIT,
                f"resident memory {self._watchdog.breached_bytes} B exceeded limit {self._limits.memory_bytes} B",
            )
        if rc == -signal.SIGXCPU:
            return self._fail(SandboxFailureKind.CPU_LIMIT, f"CPU-time limit of {self._limits.cpu_time_s}s exceeded (SIGXCPU)")
        stderr_tail = self._stderr.text() if self._stderr is not None else ""
        cause = f"signal {signal.Signals(-rc).name}" if rc < 0 else f"exit code {rc}"
        return self._fail(SandboxFailureKind.CRASH, f"child exited without a result ({cause}); stderr tail: {stderr_tail}")

    def _fail(self, kind: SandboxFailureKind, detail: str) -> SandboxOutcome:
        logger.warning("sandboxed skill %r failed [%s]: %s", self._skill_name, kind.value, detail)
        return self._outcome(False, None, kind, detail)

    def _outcome(
        self, ok: bool, result: dict[str, Any] | None, kind: SandboxFailureKind | None, detail: str
    ) -> SandboxOutcome:
        peak = self._watchdog.peak_bytes if self._watchdog is not None else 0
        return SandboxOutcome(
            skill_name=self._skill_name,
            ok=ok,
            result=result,
            failure_kind=kind,
            detail=detail,
            wall_s=time.monotonic() - self._t0,
            rpc_calls=self._rpc_calls,
            peak_memory_bytes=peak,
            address_space_rlimit=self._address_space_rlimit,
            rejected_methods=tuple(self._rejected),
        )

    def _teardown(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.kill()
        if self._watchdog is not None:
            self._watchdog.stop()
        self._proc.wait()
        for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


def run_sandboxed_skill(
    *,
    skill_name: str,
    source: str,
    args: dict[str, Any],
    allowed_builtins: Sequence[str],
    limits: SandboxLimits,
    gateway: SandboxGateway,
    deadline: float | None = None,
) -> SandboxOutcome:
    """Execute `def <skill_name>(adapter, args)` from `source` in an isolated child process.

    `deadline` is an absolute `time.monotonic()` instant shared by nested sub-skill invocations;
    the effective deadline is the earlier of it and `now + limits.wall_timeout_s`.
    """
    if not isinstance(args, dict):
        raise TypeError(f"skill args must be a dict, got {type(args).__name__}")
    json_args = to_jsonable(args)
    probe = create_memory_probe()
    now = time.monotonic()
    hard_deadline = now + limits.wall_timeout_s
    if deadline is not None:
        hard_deadline = min(hard_deadline, deadline)
    if hard_deadline <= now:
        return SandboxOutcome(
            skill_name=skill_name,
            ok=False,
            result=None,
            failure_kind=SandboxFailureKind.TIMEOUT,
            detail="shared wall-clock deadline already expired before launch",
            wall_s=0.0,
            rpc_calls=0,
            peak_memory_bytes=0,
            address_space_rlimit=None,
        )
    init_message = {
        "type": proto.MSG_INIT,
        "skill_name": skill_name,
        "source": source,
        "args": json_args,
        "adapter_methods": gateway.adapter_methods,
        "subskills": sorted(gateway.subskill_names),
        "builtins": list(allowed_builtins),
        "cpu_time_s": limits.cpu_time_s,
        "memory_bytes": limits.memory_bytes,
    }
    session = _SandboxSession(
        skill_name=skill_name, limits=limits, gateway=gateway, probe=probe, hard_deadline=hard_deadline
    )
    return session.run(init_message)
