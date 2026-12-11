"""Security and failure-surfacing tests for the composite-skill process sandbox.

Covers both layers: the AST validator (first layer) and the isolated child process (second
layer), including escape attempts that deliberately bypass the AST validator.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from agent.rsi.code_rsi import ALLOWED_BUILTINS, CompositeSkillRegistry, validate_skill_code_ast
from agent.rsi.sandbox import SandboxFailureKind, SandboxLimits, run_sandboxed_skill
from agent.rsi.sandbox_gateway import AdapterRpcGateway, RpcRejected

MIB = 1024 * 1024


def _limits(*, wall_timeout_s: float, cpu_time_s: int, memory_mib: int) -> SandboxLimits:
    return SandboxLimits(
        wall_timeout_s=wall_timeout_s,
        cpu_time_s=cpu_time_s,
        memory_bytes=memory_mib * MIB,
        memory_poll_interval_s=0.01,
    )


GENEROUS = _limits(wall_timeout_s=20.0, cpu_time_s=10, memory_mib=256)


class _RecordingAdapter:
    """Stand-in adapter recording every call that reaches the real (parent-side) object."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.closed = False

    def observe_world(self) -> dict[str, Any]:
        self.calls.append(("observe_world", None))
        return {"clusters": [{"cluster_id": 7, "centroid": np.array([0.1, 0.2, 0.3])}], "steps": np.int64(4)}

    def execute_skill(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("execute_skill", (name, dict(args))))
        if name == "explode":
            raise RuntimeError("actuator fault")
        return {"ok": True, "skill": name}

    def check_success(self) -> bool:
        self.calls.append(("check_success", None))
        return True

    def close(self) -> None:
        self.closed = True


def _run_unvalidated(source: str, adapter: _RecordingAdapter, limits: SandboxLimits, args: dict[str, Any] | None = None):
    """Run source in the sandbox WITHOUT the AST layer to prove the process boundary holds alone."""
    gateway = AdapterRpcGateway(
        adapter,  # type: ignore[arg-type]
        subskill_names=frozenset(),
        subskill_invoker=lambda name, _a: pytest.fail(f"unexpected sub-skill call {name}"),
    )
    return run_sandboxed_skill(
        skill_name="esc",
        source=source,
        args=args or {},
        allowed_builtins=tuple(ALLOWED_BUILTINS),
        limits=limits,
        gateway=gateway,
    )


_FIND_MODULES = """
def esc(adapter, args):
    found = {}
    for c in ().__class__.__base__.__subclasses__():
        try:
            g = c.__init__.__globals__
        except:
            continue
        if 'sys' in g and 'sys' not in found:
            found['sys'] = g['sys']
    sysmod = found['sys']
    osmod = sysmod.modules['os']
    bmod = sysmod.modules['builtins']
"""


def test_sandbox_limits_are_required_and_validated() -> None:
    with pytest.raises(TypeError):
        SandboxLimits(cpu_time_s=1, memory_bytes=MIB, memory_poll_interval_s=0.01)  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        _limits(wall_timeout_s=0.0, cpu_time_s=1, memory_mib=64)
    with pytest.raises(ValueError):
        _limits(wall_timeout_s=1.0, cpu_time_s=0, memory_mib=64)
    with pytest.raises(ValueError):
        SandboxLimits(wall_timeout_s=0.01, cpu_time_s=1, memory_bytes=MIB, memory_poll_interval_s=0.5)
    with pytest.raises(TypeError):
        CompositeSkillRegistry()  # type: ignore[call-arg]


def test_registry_executes_skills_and_subskills_via_rpc_proxy_only() -> None:
    reg = CompositeSkillRegistry(sandbox_limits=GENEROUS)
    reg.register("tag_helper", "def tag_helper(adapter, args):\n    return adapter.execute_skill('tag_object', args)")
    reg.register(
        "top",
        "def top(adapter, args):\n"
        "    w = adapter.observe_world()\n"
        "    h = tag_helper(adapter, {'label': args['label']})\n"
        "    y = w['clusters'][0]['centroid'][1]\n"
        "    r = adapter.execute_skill('carry', {'label': args['label'], 'y': y})\n"
        "    return {'ok': bool(adapter.check_success()), 'helper': h, 'carry': r, 'steps': w['steps']}\n",
    )
    adapter = _RecordingAdapter()
    outcome = reg.invoke_with_outcome("top", adapter, {"label": "mug"})  # type: ignore[arg-type]
    assert outcome.ok, outcome
    assert outcome.result == {
        "ok": True,
        "helper": {"ok": True, "skill": "tag_object"},
        "carry": {"ok": True, "skill": "carry"},
        "steps": 4,
    }
    assert adapter.calls == [
        ("observe_world", None),
        ("execute_skill", ("tag_object", {"label": "mug"})),
        ("execute_skill", ("carry", {"label": "mug", "y": 0.2})),
        ("check_success", None),
    ]
    assert outcome.peak_memory_bytes > 0 and outcome.address_space_rlimit is not None

    # Adapter-side exceptions surface inside the skill and, if unhandled, as an explicit failure.
    reg.register("boom", "def boom(adapter, args):\n    return adapter.execute_skill('explode', {})")
    res = reg.invoke("boom", adapter, {})  # type: ignore[arg-type]
    assert res["ok"] is False and res["sandbox_failure"]["kind"] == "skill_exception"
    assert "actuator fault" in res["sandbox_failure"]["detail"]


def test_ast_layer_rejects_subclass_walk_escape() -> None:
    src = "def esc(adapter, args):\n    s = ().__class__.__base__.__subclasses__()\n    return adapter.execute_skill('pick', {'n': len(s)})"
    ok, reason = validate_skill_code_ast(src, expected_fn_name="esc")
    assert not ok and "private/dunder attribute" in reason
    reg = CompositeSkillRegistry(sandbox_limits=GENEROUS)
    with pytest.raises(ValueError, match="Rejected unsafe composite skill"):
        reg.register("esc", src)


def test_process_layer_contains_subclass_walk_escape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FULCRUM_SANDBOX_SECRET", "parent-only-token")
    target = tmp_path / "pwned.txt"
    src = _FIND_MODULES + """
    report = {'secret': osmod.environ.get('FULCRUM_SANDBOX_SECRET'), 'env_keys': sorted(osmod.environ)}
    try:
        fd = osmod.open(args['path'], osmod.O_WRONLY | osmod.O_CREAT)
        report['open_write'] = 'allowed'
    except:
        report['open_write'] = 'blocked'
    try:
        pid = osmod.fork()
        report['fork'] = 'allowed'
        if pid == 0:
            osmod._exit(0)
    except:
        report['fork'] = 'blocked'
    report['system_status'] = osmod.system('true')
    report['has_adapter_attrs'] = sorted(n for n in bmod.dir(adapter) if not n.startswith('__'))
    return report
"""
    adapter = _RecordingAdapter()
    outcome = _run_unvalidated(src, adapter, GENEROUS, {"path": str(target)})
    assert outcome.ok, outcome
    report = outcome.result
    assert report is not None
    assert report["secret"] is None
    assert "FULCRUM_SANDBOX_SECRET" not in report["env_keys"]
    assert report["open_write"] == "blocked" and not target.exists()
    assert report["fork"] == "blocked"
    assert report["system_status"] != 0
    # The proxy exposes nothing but the allowed RPC stubs: no adapter state, no `close`.
    assert report["has_adapter_attrs"] == ["check_success", "execute_skill", "observe_world", "query_pixels_3d"]
    assert adapter.calls == [] and adapter.closed is False


def test_process_layer_rejects_forged_rpc_to_unlisted_adapter_method() -> None:
    src = _FIND_MODULES + """
    sysmod.stdout.write('{"type": "rpc", "id": 1, "method": "close", "params": {}}\\n')
    sysmod.stdout.flush()
    sysmod.stdin.readline()
    return {'ok': True}
"""
    adapter = _RecordingAdapter()
    outcome = _run_unvalidated(src, adapter, GENEROUS)
    assert not outcome.ok
    assert outcome.failure_kind is SandboxFailureKind.PROTOCOL_VIOLATION
    assert outcome.rejected_methods == ("close",)
    assert adapter.closed is False and adapter.calls == []


def test_gateway_validates_method_names_and_param_types() -> None:
    adapter = _RecordingAdapter()
    gw = AdapterRpcGateway(adapter, subskill_names=frozenset({"helper"}), subskill_invoker=lambda n, a: {"ok": True})  # type: ignore[arg-type]
    with pytest.raises(RpcRejected):
        gw.dispatch("close", {})
    with pytest.raises(RpcRejected):
        gw.dispatch("execute_skill", {"name": "carry", "args": ["not", "a", "dict"]})
    with pytest.raises(RpcRejected):
        gw.dispatch("execute_skill", {"name": "carry"})
    with pytest.raises(RpcRejected):
        gw.dispatch("subskill", {"name": "not_registered", "args": {}})
    assert gw.dispatch("subskill", {"name": "helper", "args": {}}) == {"ok": True}
    assert adapter.calls == []


def test_infinite_loop_hits_wall_clock_timeout() -> None:
    reg = CompositeSkillRegistry(sandbox_limits=_limits(wall_timeout_s=0.75, cpu_time_s=30, memory_mib=256))
    reg.register(
        "spin",
        "def spin(adapter, args):\n    for _ in range(10 ** 15):\n        pass\n    return adapter.execute_skill('pick', {})",
    )
    adapter = _RecordingAdapter()
    outcome = reg.invoke_with_outcome("spin", adapter, {})  # type: ignore[arg-type]
    assert not outcome.ok and outcome.failure_kind is SandboxFailureKind.TIMEOUT
    assert 0.75 <= outcome.wall_s < 5.0
    receipt = outcome.as_skill_result()
    assert receipt["ok"] is False and receipt["sandbox_failure"]["kind"] == "timeout"
    assert adapter.calls == []


def test_cpu_bound_loop_hits_cpu_rlimit() -> None:
    reg = CompositeSkillRegistry(sandbox_limits=_limits(wall_timeout_s=30.0, cpu_time_s=1, memory_mib=256))
    reg.register(
        "burn",
        "def burn(adapter, args):\n    for _ in range(10 ** 15):\n        pass\n    return adapter.execute_skill('pick', {})",
    )
    outcome = reg.invoke_with_outcome("burn", _RecordingAdapter(), {})  # type: ignore[arg-type]
    assert not outcome.ok and outcome.failure_kind is SandboxFailureKind.CPU_LIMIT, outcome


def test_memory_bomb_hits_memory_limit() -> None:
    reg = CompositeSkillRegistry(sandbox_limits=_limits(wall_timeout_s=30.0, cpu_time_s=20, memory_mib=128))
    reg.register(
        "bomb",
        "def bomb(adapter, args):\n"
        "    chunks = []\n"
        "    for _ in range(10 ** 6):\n"
        "        chunks.append([0] * (10 ** 6))\n"
        "    return adapter.execute_skill('pick', {'n': len(chunks)})\n",
    )
    outcome = reg.invoke_with_outcome("bomb", _RecordingAdapter(), {})  # type: ignore[arg-type]
    assert not outcome.ok and outcome.failure_kind is SandboxFailureKind.MEMORY_LIMIT, outcome


def test_invalid_return_and_shared_deadline_for_subskills() -> None:
    reg = CompositeSkillRegistry(sandbox_limits=_limits(wall_timeout_s=1.0, cpu_time_s=30, memory_mib=256))
    reg.register("bad_ret", "def bad_ret(adapter, args):\n    adapter.execute_skill('pick', {})\n    return [1, 2]")
    out = reg.invoke_with_outcome("bad_ret", _RecordingAdapter(), {})  # type: ignore[arg-type]
    assert out.failure_kind is SandboxFailureKind.INVALID_RETURN

    reg.register("slow_sub", "def slow_sub(adapter, args):\n    for _ in range(10 ** 15):\n        pass\n    return adapter.execute_skill('pick', {})")
    reg.register("parent", "def parent(adapter, args):\n    r = slow_sub(adapter, {})\n    return {'ok': False, 'sub': r}")
    out2 = reg.invoke_with_outcome("parent", _RecordingAdapter(), {})  # type: ignore[arg-type]
    # The sub-skill timeout is returned to the parent skill as an explicit failure receipt, and the
    # parent itself is bounded by the same shared deadline.
    assert not out2.ok and out2.failure_kind is SandboxFailureKind.TIMEOUT
    assert out2.wall_s < 5.0
