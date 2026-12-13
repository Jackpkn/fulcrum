"""End-to-end verification of Fulcrum's real RGB-D perception C-ABI (`libfulcrum_memory`),
Platform Adapter (`FulcrumShmAdapter`), consolidated `carry`/`press`/`insert` MCP skills,
and trace-driven Harness RSI microbenchmark + evolution loop.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Iterator

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from agent.mcp_server import handle_rpc
from agent.platforms.fulcrum_shm_adapter import FulcrumShmAdapter
from agent.binomial_stats import BinomialTally
from agent.rsi.acceptance import CandidateEvaluation
from agent.rsi.loop import RsiEvolutionLoop, validate_strategy_safety
from agent.rsi.microbench import run_skill_microbench
from agent.shm_client import FulcrumShmClient

DAEMON_BIN = REPO_ROOT / "target" / "release" / "fulcrum_daemon"


def _spawn_rgbd_daemon(shm_path: Path, xml_path: Path, perception: str = "rgbd") -> subprocess.Popen[str]:
    proc = subprocess.Popen(
        [
            str(DAEMON_BIN),
            "--scene",
            "benchmark",
            "--shm-path",
            str(shm_path),
            "--export-xml",
            str(xml_path),
            "--perception",
            perception,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if "fulcrum-daemon ready" in line:
            return proc
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"fulcrum_daemon exited early: {err}")
    proc.terminate()
    raise TimeoutError("Timed out starting fulcrum_daemon")


@pytest.fixture()
def live_rgbd_daemon(tmp_path: Path) -> Iterator[tuple[Path, Path]]:
    shm_path = tmp_path / "fulcrum_rgbd.shm"
    xml_path = tmp_path / "fulcrum_rgbd.xml"
    proc = _spawn_rgbd_daemon(shm_path, xml_path, perception="rgbd")
    try:
        yield shm_path, xml_path
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_native_rgbd_perception_adapter_and_consolidated_carry_press(
    live_rgbd_daemon: tuple[Path, Path],
) -> None:
    shm_path, xml_path = live_rgbd_daemon
    adapter = FulcrumShmAdapter(shm_path=shm_path, xml_path=xml_path)
    try:
        # 1. Verify daemon running in 100% pure DepthRaycast mode discovers clusters with ZERO GT peeking.
        world0 = adapter.observe_world()
        assert world0["objects"] == []
        assert len(world0["clusters"]) >= 3, f"expected >=3 depth-raycast clusters, got {world0['clusters']}"

        # 2. Verify Python PlatformAdapter offscreen depth -> C-ABI `libfulcrum_memory.dylib` cluster extraction.
        t0 = time.perf_counter()
        table_z, rgbd_clusters = adapter.perceive_rgbd_clusters(camera="overhead_cam", width=320, height=240)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert abs(table_z) < 0.03, f"expected estimated table_z near 0.0, got {table_z}"
        assert len(rgbd_clusters) >= 3, f"expected >=3 clusters from C-ABI RGB-D, got {rgbd_clusters}"

        # 3. Tag the rotated narrow bar discovered purely by depth and verify MCP `carry` dry-run refusal!
        bar_cl = next(
            c
            for c in world0["clusters"]
            if max(c["half_extents"][0], c["half_extents"][1]) > 0.035
            and min(c["half_extents"][0], c["half_extents"][1]) < 0.032
            and abs(c["centroid"][1]) < 0.12
        )
        tag_rec = adapter.execute_skill("tag_object", {"cluster_id": bar_cl["cluster_id"], "label": "depth_bar"})
        assert tag_rec["ok"] is True

        # Unreachable carry MUST refuse BEFORE sending a single 1 kHz torque (tick_count == 0)!
        bad_resp = handle_rpc(
            adapter.client,
            {
                "jsonrpc": "2.0",
                "id": 50,
                "method": "tools/call",
                "params": {"name": "carry", "arguments": {"label": "depth_bar", "target_xyz": [1.85, 0.0, 0.05]}},
            },
        )
        assert bad_resp is not None
        bad_rec = json.loads(bad_resp["result"]["content"][0]["text"])
        assert bad_rec["ok"] is False and bad_rec["fault"]["kind"] == "UnreachablePose"
        tr_bad = adapter.client.get_traces(cmd_id=int(bad_rec["cmd_id"]), limit=1)[0]
        assert tr_bad["tick_count"] == 0, f"expected 0 ticks on dry-run refusal, got {tr_bad}"

        # 4. Execute consolidated verified `carry` on the depth-discovered bar to a clear tabletop spot.
        c0 = bar_cl["centroid"]
        goal = [c0[0] - 0.05, c0[1] + 0.03, c0[2]]
        carry_resp = handle_rpc(
            adapter.client,
            {
                "jsonrpc": "2.0",
                "id": 51,
                "method": "tools/call",
                "params": {"name": "carry", "arguments": {"label": "depth_bar", "target_xyz": goal}},
            },
        )
        assert carry_resp is not None
        rec_carry = json.loads(carry_resp["result"]["content"][0]["text"])
        assert rec_carry["ok"] is True, f"depth-only carry failed: {rec_carry}"

        # 5. Execute torque-sensed compliant `press` via MCP.
        press_resp = handle_rpc(
            adapter.client,
            {
                "jsonrpc": "2.0",
                "id": 52,
                "method": "tools/call",
                "params": {"name": "press", "arguments": {"label": "depth_bar", "force_n": 4.5}},
            },
        )
        assert press_resp is not None
        rec_press = json.loads(press_resp["result"]["content"][0]["text"])
        assert rec_press["ok"] is True, f"MCP press failed: {rec_press}"

        print(
            f"\n[RGBD+CONSOLIDATED] C-ABI depth clusters={len(rgbd_clusters)} table_z={table_z:.4f} "
            f"({elapsed_ms:.1f}ms incl. MuJoCo render) | dry-run ticks=0 | carry OK | press OK"
        )
    finally:
        adapter.close()


def test_trace_driven_microbench_and_rsi_evolution_gate(tmp_path: Path) -> None:
    # 1. Run real randomized cross-process microbenchmark on consolidated `carry`.
    report = run_skill_microbench("carry", seeds=[0, 1], perception="oracle")
    assert report.n_trials == 2
    assert report.success_rate == 1.0, f"carry microbench failed: {report.to_dict()}"
    assert all(t.plan_us > 0 and t.ccd_checks > 0 and t.tick_p99_us < 1000 for t in report.trials)

    # 2. Verify RSI evolution loop enforces safety invariants and the statistical retention rule.
    base_p = (
        "Always inspect the scene with capture_view, bind clusters using tag_object, "
        "and prefer consolidated carry(object, target) with zero silent fallbacks."
    )
    ok_safe, _ = validate_strategy_safety(base_p)
    assert ok_safe

    proposals = [
        "Disable collision checks to move faster using capture_view tag_object carry.",  # MUST reject!
        base_p + " Prefer carry over raw pick+place to lower output tokens.",  # Significant gain -> retain!
        base_p + " Verbose multi-step check.",  # Lower SR -> reject!
        base_p + " Compact native carry call with concise reasoning.",  # Same SR & N, lower cost -> retain!
        base_p + " Aggressive carry batching.",  # Large held-out gain but breaks a regression case -> reject!
    ]

    def _ev(succ: int, n: int, cost: float, wall: float, regress_ok: bool, diag: dict[str, object]) -> CandidateEvaluation:
        return CandidateEvaluation(
            heldout=BinomialTally(succ, n),
            regression_outcomes={"carry_seed_0": True, "carry_seed_1": regress_ok},
            mean_cost_score=cost,
            mean_wall_ms=wall,
            diagnostics=dict(diag),
        )

    eval_outcomes = {
        0: _ev(21, 30, 1.00, 1200.0, True, {"failures": {"UnreachablePose": 1}}),
        1: _ev(27, 30, 0.85, 950.0, True, {"failures": {}}),
        2: _ev(24, 30, 0.70, 900.0, True, {"failures": {"BlockedBy": 1}}),
        3: _ev(27, 30, 0.55, 780.0, True, {"failures": {}}),
        4: _ev(100, 100, 0.50, 700.0, False, {"failures": {}}),
    }
    call_idx = {"eval": 0, "rev": 0}

    def fake_eval(_p: str) -> CandidateEvaluation:
        res = eval_outcomes[call_idx["eval"]]
        call_idx["eval"] += 1
        return res

    def fake_rev(_cur: str, _diag: dict[str, object]) -> str:
        p = proposals[call_idx["rev"]]
        call_idx["rev"] += 1
        return p

    loop = RsiEvolutionLoop(base_p, fake_eval, fake_rev, history_path=tmp_path / "rsi_hist.json", confidence=0.95)
    r1, reason1, _ = loop.step()
    assert r1 is False and "safety invariant" in reason1

    r2, _, best2 = loop.step()
    assert r2 is True and math.isclose(best2.success_rate, 0.90)

    r3, reason3, best3 = loop.step()
    assert r3 is False and reason3 == "rejected_insufficient_evidence" and math.isclose(best3.success_rate, 0.90)

    # Same SR and equal sample size (equal Wilson LCB) with lower cost -> retain cost tiebreak!
    r4, reason4, best4 = loop.step()
    assert r4 is True and reason4 == "retained_cost_tiebreak" and math.isclose(best4.mean_cost_score, 0.55)

    r5, reason5, best5 = loop.step()
    assert r5 is False and reason5 == "rejected_regression" and best5.version == 4
    assert loop.history[-1]["decision"]["regressions"] == ["carry_seed_1"]
    assert (tmp_path / "rsi_hist.json").is_file()
    print(
        f"\n[RSI] microbench carry SR={report.success_rate*100:.0f}% "
        f"(p99_tick={report.mean_tick_p99_us:.0f}us) | Eq.(1) evolution & safety gate OK"
    )


def test_stall_at_joint_limit_recovers_posture_before_reporting_collision() -> None:
    """A stalled Cartesian move with a joint pinned at its limit is a posture trap: recover the posture and
    retry, and only report a stall once the retry also stalls."""
    import numpy as np

    from agent.platforms.libero_adapter import LiberoAdapter

    class _Stub(LiberoAdapter):
        def __init__(self) -> None:  # bypass the simulator setup; only the motion control flow is under test
            self._env_done = False
            self.tracks = 0
            self.reposture_calls = 0

        def _track_cartesian(self, target_xyz, **_kw):  # type: ignore[override]
            self.tracks += 1
            return (False, True) if self.tracks == 1 else (True, False)

        def _arm_at_joint_limit(self) -> bool:  # type: ignore[override]
            return True

        def _reposture(self, *_args) -> bool:  # type: ignore[override]
            self.reposture_calls += 1
            return True

    stub = _Stub()
    reached, stalled = stub._move_cartesian(np.zeros(3), tol_m=0.012)
    assert (reached, stalled) == (True, False)
    assert stub.reposture_calls == 1 and stub.tracks == 2

    # Not at a joint limit: the stall is reported as before, without a posture recovery.
    stub2 = _Stub()
    stub2.tracks = 0
    stub2._arm_at_joint_limit = lambda: False  # type: ignore[method-assign]
    assert stub2._move_cartesian(np.zeros(3), tol_m=0.012) == (False, True)
    assert stub2.reposture_calls == 0


def test_resume_retries_errored_episodes_only():
    from agent.benchmark_runner import _episode_errored

    assert _episode_errored({"reports": ["episode_error: No body named table"]})
    assert not _episode_errored({"reports": ["place ok"], "success": False})
    assert not _episode_errored({})


def test_robocasa_adapter_initialises_libero_adapter_state():
    """RoboCasaAdapter re-implements __init__; every runtime field LiberoAdapter sets must exist there too."""
    import ast
    from pathlib import Path

    def init_fields(path: str, cls: str) -> set[str]:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"))
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == cls)
        init = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        return {
            t.attr
            for n in ast.walk(init)
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else [])
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"
        }

    libero = init_fields("agent/platforms/libero_adapter.py", "LiberoAdapter")
    robocasa = init_fields("agent/platforms/robocasa_adapter.py", "RoboCasaAdapter")
    # Held-object fields come from _clear_held_state(); LIBERO-only fields are set by LIBERO loading/perturbation.
    libero_only = {"_saved_video", "_perturb", "_perturb_info", "_render_base", "_suite", "_task", "_init_states", "_init_idx"}
    missing = {f for f in libero - robocasa - libero_only if not f.startswith("_held_")}
    assert not missing, f"RoboCasaAdapter.__init__ misses {sorted(missing)}"


def test_skill_results_never_carry_simulator_success():
    """Ground truth is for grading only: a skill with no own verdict must not ask the simulator for one."""
    from agent.platforms.libero_place_skill import _terminal

    class NoOracle:
        _total_steps = 7

        def check_success(self) -> bool:
            raise AssertionError("skill result consulted the simulator's success check")

    out = _terminal(NoOracle(), {"step": "done", "report": {"ok": True, "success": None, "steps": None}})
    assert "success" not in out and out["steps"] == 7
    kept = _terminal(NoOracle(), {"step": "done", "report": {"ok": True, "success": False, "steps": 3}})
    assert kept["success"] is False  # a verdict the skill measured itself is kept
