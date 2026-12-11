"""Live cross-process test for dual-arm bimanual `fulcrum_mcp` coordination and corridor conflict refusal."""

from __future__ import annotations

from pathlib import Path
import subprocess
import time

from evals.tests.mcp_client import FulcrumMcpSubprocess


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
