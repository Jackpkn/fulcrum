"""Unit and live cross-process tests for Fulcrum's advanced capabilities:
  - Persistent 3D Object Permanence & Episodic Memory (`EpisodicMemoryGraph`)
  - 3D Topple-Invariant & Chromatic-Contrast Re-ID (`compute_visual_sig_py`)
  - Lateral Detour Planning & Blocker Auto-Parking (`planner_bridge`)
  - AST-Sandboxed Executable Composite-Skill RSI (`CodeRsiEvolutionLoop`)
  - Dual-Arm Bimanual MCP Coordination & Corridor Conflict Refusal (`fulcrum_mcp`)
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import time

import numpy as np

from evals.common.binomial_stats import BinomialTally
from evals.common.episodic_memory import EpisodicMemoryGraph
from evals.common.native_core import (
    compute_visual_sig as compute_visual_sig_py,
    find_clear_parking_xyz,
)
from evals.common.planner_bridge import (
    diagnose_nearest_blocker,
    plan_clear_transit_waypoints,
)
from evals.rsi.acceptance import CandidateEvaluation
from evals.rsi.code_rsi import (
    CodeRsiEvolutionLoop,
    CompositeSkillRegistry,
    validate_skill_code_ast,
)
from evals.common.scene_predicates import enrich_world_state, format_stateless_snapshot
from evals.tests.mcp_client import FulcrumMcpSubprocess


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

    loop = CodeRsiEvolutionLoop(
        "verified_place_retry", v0, eval_fn, lambda _src, _diag: v1, confidence=0.95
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

        with FulcrumMcpSubprocess(left_shm, left_shm=left_shm, right_shm=right_shm) as mcp:
            # 1. Conflicting destination corridor (< 16 cm apart) must be refused BEFORE moving!
            c_res = mcp.call_tool_json(
                "bimanual_parallel",
                {
                    "left": {"skill": "carry", "args": {"label": "top_cube", "target_xyz": [0.45, 0.02, 0.08]}},
                    "right": {"skill": "carry", "args": {"label": "top_cube", "target_xyz": [0.45, 0.05, 0.08]}},
                },
            )
            assert c_res["ok"] is False and c_res["fault"]["kind"] == "SweptCollision"

            # 2. Well-separated left (+0.22) and right (-0.22) carries execute simultaneously at 1 kHz!
            p_res = mcp.call_tool_json(
                "bimanual_parallel",
                {
                    "left": {"skill": "carry", "args": {"label": "top_cube", "target_xyz": [0.42, 0.22, 0.08]}},
                    "right": {"skill": "carry", "args": {"label": "top_cube", "target_xyz": [0.42, -0.22, 0.08]}},
                },
            )
            assert p_res["ok"] is True, p_res
    finally:
        for p in (p_left, p_right):
            p.terminate()
            try:
                p.wait(timeout=2.0)
            except Exception:
                p.kill()
