"""Unit and live cross-process tests for Fulcrum's advanced capabilities:
  - Persistent 3D Object Permanence & Episodic Memory (`EpisodicMemoryGraph`)
  - 3D Topple-Invariant & Chromatic-Contrast Re-ID (`compute_visual_sig_py`)
  - Lateral Detour Planning & Blocker Auto-Parking (`planner_bridge`)
  - Physical Robot Safety Invariants (`HardwareRgbdArmAdapter`)
  - AST-Sandboxed Executable Composite-Skill RSI (`CodeRsiEvolutionLoop`)
  - Dual-Arm Bimanual MCP Coordination & Corridor Conflict Refusal (`BimanualMcpSession`)
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
import pytest

from agent.binomial_stats import BinomialTally
from agent.bimanual_mcp import BimanualMcpSession
from agent.episodic_memory import EpisodicMemoryGraph
from agent.mcp_server import handle_rpc
from agent.platforms.arm_collision import compute_visual_sig_py
from agent.platforms.base import RgbdFrame, RobotProfile
from agent.platforms.hardware_adapter import (
    HARD_CEILING_JOINT_VEL_RAD_S,
    HardwareRgbdArmAdapter,
    cosine_interpolate_joints,
)
from agent.platforms.planner_bridge import (
    diagnose_nearest_blocker,
    find_clear_parking_xyz,
    plan_clear_transit_waypoints,
)
from agent.rsi.acceptance import CandidateEvaluation
from agent.rsi.code_rsi import (
    CodeRsiEvolutionLoop,
    CompositeSkillRegistry,
    validate_skill_code_ast,
)
from agent.rsi.sandbox import SandboxLimits
from agent.scene_predicates import enrich_world_state, format_stateless_snapshot
from agent.shm_client import FulcrumShmClient


def test_episodic_object_permanence_closed_container_and_demo_rules() -> None:
    mem = EpisodicMemoryGraph()
    w0 = enrich_world_state(
        {
            "table_z": 0.42,
            "total_steps": 0,
            "telemetry": {"ee_pos": [0.0, 0.0, 0.7], "jaw_width_m": 0.08, "gripper_closed": False},
            "objects": [
                {"label": "mug", "pos_world": [-0.10, -0.15, 0.47], "half_extents": [0.04, 0.04, 0.05], "mean_rgb": [0.85, 0.2, 0.2]},
                {"label": "drawer", "pos_world": [0.05, 0.22, 0.48], "half_extents": [0.10, 0.10, 0.06], "is_container": True},
            ],
            "clusters": [],
        }
    )
    mem.update(w0, visible_labels={"mug", "drawer"})
    mem.note_pickup("mug", [-0.10, -0.15, 0.47], step=40)

    # Mug placed inside drawer, then drawer closes so mug vanishes from live depth (`visible_labels={"drawer"}`).
    w_closed = enrich_world_state(
        {
            "table_z": 0.42,
            "total_steps": 180,
            "telemetry": {"ee_pos": [0.0, 0.0, 0.7], "jaw_width_m": 0.08, "gripper_closed": False},
            "objects": [
                {"label": "mug", "pos_world": [0.05, 0.22, 0.47], "half_extents": [0.04, 0.04, 0.05], "mean_rgb": [0.85, 0.2, 0.2], "visibility": "Occluded"},
                {"label": "drawer", "pos_world": [0.05, 0.26, 0.48], "half_extents": [0.10, 0.10, 0.06], "is_container": True},
            ],
            "clusters": [],
        }
    )
    summary = mem.update(w_closed, visible_labels={"drawer"})
    w_closed["episodic_memory"] = summary
    perm = mem.resolve_permanence_position("mug", {"drawer": w_closed["objects"][1]})
    assert perm is not None and perm["status"] == "STORED_INSIDE" and perm["container"] == "drawer"
    assert mem.records["mug"].pickup_count == 1
    snap_txt = format_stateless_snapshot(w_closed, goal="find the mug")
    assert "STORED_INSIDE drawer" in snap_txt

    rules = mem.infer_sorting_rules_from_demo(w0, w_closed)
    assert len(rules) == 1 and rules[0]["subject"] == "mug" and rules[0]["destination"] == "drawer"


def test_topple_invariant_visual_signature_and_lateral_detour_planner() -> None:
    s_upright = compute_visual_sig_py([0.3, 0.1, 0.08], [0.032, 0.032, 0.075], [0.8, 0.2, 0.1], 0.05)
    s_toppled = compute_visual_sig_py([0.4, -0.1, 0.035], [0.075, 0.032, 0.032], [0.8, 0.2, 0.1], 0.05)
    assert float(np.linalg.norm(s_upright - s_toppled)) < 1e-6

    # Straight chord along y=0 is blocked by a tall pillar at (0.45, 0.0) at ALL heights; lateral arc clears it!
    def check_seg(a: np.ndarray, b: np.ndarray, _excl: list[str] | None) -> tuple[float, str]:
        pillar = np.array([0.45, 0.0])
        ab = b[:2] - a[:2]
        t = float(np.clip(np.dot(pillar - a[:2], ab) / max(float(np.dot(ab, ab)), 1e-8), 0.0, 1.0))
        closest = a[:2] + t * ab
        clear = float(np.linalg.norm(closest - pillar)) - 0.065
        return clear, "hand"

    wps, clear_m, _ = plan_clear_transit_waypoints(
        np.array([0.30, 0.0, 0.28]),
        (0.60, 0.0),
        0.28,
        0.0,
        (0.0, 0.0, 0.0),
        (0.18, -0.40, -0.05),
        (0.82, 0.40, 0.65),
        check_seg,
    )
    assert wps is not None and len(wps) == 2 and clear_m >= 0.012

    tags = {"cereal_box": {"pos_world": [0.46, 0.02, 0.10], "half_extents": [0.04, 0.05, 0.10]}}
    clusters = [{"cluster_id": 1, "centroid": [0.46, 0.02, 0.10], "half_extents": [0.04, 0.05, 0.10]}]
    bl = diagnose_nearest_blocker((0.48, 0.03), "mug", tags, clusters)
    assert bl is not None and bl["blocker_label"] == "cereal_box"
    park = find_clear_parking_xyz([0.46, 0.02, 0.10], [0.04, 0.05, 0.10], [(0.48, 0.03)], clusters, 0.0, (0.18, -0.40, 0.0), (0.82, 0.40, 0.6))
    assert park is not None


def test_hardware_adapter_enforces_speed_limits_heartbeat_and_drop_proof_park() -> None:
    with pytest.raises(ValueError):
        cosine_interpolate_joints(np.zeros(6), np.ones((2, 3)))

    traj = cosine_interpolate_joints(np.zeros(7), np.full(7, 0.40), max_vel_rad_s=0.50, control_hz=100.0)
    diffs = np.diff(np.vstack([np.zeros(7), *traj]), axis=0) * 100.0
    assert float(np.max(np.abs(diffs))) <= 0.51
    assert float(np.max(np.abs(diffs[-1]))) < 0.05  # Zero endpoint velocity!

    class _FakeArm:
        def __init__(self) -> None:
            self.q = np.full(7, 0.35)
            self.park_q = np.zeros(7)
            self.heartbeats = 0
            self.parked_before_shutdown = False
            self.shutdown_called = False

        def get_profile(self) -> RobotProfile:
            return RobotProfile("hw_test", 7, 0.0, (0, 0, 0), 0.08, (0.2, -0.4, -0.05), (0.8, 0.4, 0.6))

        def get_joint_positions(self) -> np.ndarray:
            return self.q.copy()

        def get_park_joint_positions(self) -> np.ndarray:
            return self.park_q.copy()

        def get_ee_pose(self) -> tuple[np.ndarray, float]:
            return np.array([0.45, 0.0, 0.05]), 0.0

        def get_jaw_width_m(self) -> float:
            return 0.08

        def get_world_capsules(self) -> np.ndarray:
            return np.array([[0.0, 0.0, 0.1, 0.0, 0.0, 0.4, 0.04]], dtype=np.float32)

        def solve_ik(self, target_xyz: np.ndarray, _yaw: float) -> np.ndarray | None:
            return np.full(7, 0.20) if target_xyz[2] > 0.10 else None

        def command_joint_positions(self, q_rad: np.ndarray) -> None:
            self.q = q_rad.copy()

        def command_gripper(self, close: bool) -> None:
            _ = close

        def send_heartbeat(self) -> None:
            self.heartbeats += 1

        def shutdown_after_park(self) -> None:
            self.parked_before_shutdown = bool(np.allclose(self.q, self.park_q, atol=1e-4))
            self.shutdown_called = True

    class _FakeCam:
        def __init__(self) -> None:
            self.closed = False

        def capture(self, camera: str) -> RgbdFrame:
            return RgbdFrame(
                camera=camera,
                rgb=np.zeros((64, 64, 3), dtype=np.uint8),
                depth_m=np.full((64, 64), 0.60, dtype=np.float32),
                fx=60.0,
                fy=60.0,
                cx=32.0,
                cy=32.0,
                z_sign=1.0,
                cam_pos=(0.45, 0.0, 0.60),
                cam_rot=(1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0),
            )

        def close(self) -> None:
            self.closed = True

    arm, cam = _FakeArm(), _FakeCam()
    with pytest.raises(ValueError):
        HardwareRgbdArmAdapter(arm, cam, max_joint_vel_rad_s=HARD_CEILING_JOINT_VEL_RAD_S + 0.2)

    hw = HardwareRgbdArmAdapter(arm, cam, max_joint_vel_rad_s=0.50, control_hz=250.0, heartbeat_hz=60.0)
    time.sleep(0.06)
    assert arm.heartbeats >= 1
    hw.close()
    assert arm.shutdown_called and arm.parked_before_shutdown and cam.closed


def test_executable_composite_skill_ast_sandbox_and_code_rsi_loop() -> None:
    ok_bad1, _ = validate_skill_code_ast("def bad(adapter, args):\n    import os\n    return adapter.execute_skill('pick', args)")
    ok_bad2, _ = validate_skill_code_ast("def bad(adapter, args):\n    while True:\n        adapter.execute_skill('pick', args)")
    ok_bad3, _ = validate_skill_code_ast("def bad(adapter, args):\n    return adapter._secret()")
    assert not ok_bad1 and not ok_bad2 and not ok_bad3

    v0 = (
        "def verified_place_retry(adapter, args):\n"
        "    r = adapter.execute_skill('carry', args)\n"
        "    return r\n"
    )
    v1 = (
        "def verified_place_retry(adapter, args):\n"
        "    for _ in range(2):\n"
        "        r = adapter.execute_skill('carry', args)\n"
        "        if r.get('ok'):\n"
        "            return r\n"
        "    return {'ok': False}\n"
    )
    scores = [
        CandidateEvaluation(BinomialTally(18, 30), {"seed_0": True}, 1.0, 100.0, {"missed": 2}),
        CandidateEvaluation(BinomialTally(27, 30), {"seed_0": True}, 0.8, 95.0, {"missed": 0}),
    ]
    idx = {"i": 0}

    def eval_fn(_reg: CompositeSkillRegistry) -> CandidateEvaluation:
        out = scores[idx["i"]]
        idx["i"] += 1
        return out

    limits = SandboxLimits(wall_timeout_s=10.0, cpu_time_s=5, memory_bytes=256 * 1024 * 1024, memory_poll_interval_s=0.01)
    loop = CodeRsiEvolutionLoop(
        "verified_place_retry", v0, eval_fn, lambda _src, _diag: v1, sandbox_limits=limits, confidence=0.95
    )
    retained, reason, best = loop.step()
    assert retained and reason == "retained_improved" and best.success_rate == 0.90
    assert loop.history[-1]["decision"]["candidate_wilson_low"] >= 0.60


def test_live_dual_daemon_bimanual_mcp_parallel_and_conflict_refusal(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    daemon_bin = repo_root / "target" / "release" / "fulcrum_daemon"
    left_shm = tmp_path / "left.shm"
    right_shm = tmp_path / "right.shm"
    p_left = subprocess.Popen(
        [str(daemon_bin), "--scene", "stack", "--perception", "oracle", "--shm-path", str(left_shm)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    p_right = subprocess.Popen(
        [str(daemon_bin), "--scene", "stack", "--perception", "oracle", "--shm-path", str(right_shm)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 5.0
        while (not left_shm.is_file() or not right_shm.is_file()) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert left_shm.is_file() and right_shm.is_file()
        time.sleep(0.25)

        bim = BimanualMcpSession(left_shm=left_shm, right_shm=right_shm)
        with FulcrumShmClient(left_shm) as lc:
            # 1. Conflicting destination corridor (< 16 cm apart) must be refused BEFORE moving!
            conflict_rpc = handle_rpc(
                lc,
                {
                    "jsonrpc": "2.0",
                    "id": 91,
                    "method": "tools/call",
                    "params": {
                        "name": "bimanual_parallel",
                        "arguments": {
                            "left": {"skill": "carry", "args": {"label": "top_cube", "target_xyz": [0.45, 0.02, 0.08]}},
                            "right": {"skill": "carry", "args": {"label": "top_cube", "target_xyz": [0.45, 0.05, 0.08]}},
                        },
                    },
                },
                bimanual_session=bim,
            )
            assert conflict_rpc is not None
            c_res = json.loads(conflict_rpc["result"]["content"][0]["text"])
            assert c_res["ok"] is False and c_res["fault"]["kind"] == "SweptCollision"

            # 2. Well-separated left (+0.22) and right (-0.22) carries execute simultaneously at 1 kHz!
            ok_rpc = handle_rpc(
                lc,
                {
                    "jsonrpc": "2.0",
                    "id": 92,
                    "method": "tools/call",
                    "params": {
                        "name": "bimanual_parallel",
                        "arguments": {
                            "left": {"skill": "carry", "args": {"label": "top_cube", "target_xyz": [0.42, 0.22, 0.08]}},
                            "right": {"skill": "carry", "args": {"label": "top_cube", "target_xyz": [0.42, -0.22, 0.08]}},
                        },
                    },
                },
                bimanual_session=bim,
            )
            assert ok_rpc is not None
            p_res = json.loads(ok_rpc["result"]["content"][0]["text"])
            assert p_res["ok"] is True, p_res
    finally:
        for p in (p_left, p_right):
            p.terminate()
            try:
                p.wait(timeout=2.0)
            except Exception:
                p.kill()
