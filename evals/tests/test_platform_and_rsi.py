"""End-to-end verification of Fulcrum's pure RGB-D daemon and consolidated `carry`/`press` MCP skills."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time
from typing import Iterator

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from evals.shm_client import FulcrumShmClient
from evals.tests.mcp_client import FulcrumMcpSubprocess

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


def test_native_rgbd_daemon_and_consolidated_carry_press(
    live_rgbd_daemon: tuple[Path, Path],
) -> None:
    shm_path, xml_path = live_rgbd_daemon
    with FulcrumShmClient(shm_path) as client, FulcrumMcpSubprocess(shm_path, xml_path=xml_path) as mcp:
        # 1. Verify daemon running in 100% pure DepthRaycast mode discovers clusters with ZERO GT peeking.
        world0 = client.observe_world()
        assert world0["objects"] == []
        assert len(world0["clusters"]) >= 3, f"expected >=3 depth-raycast clusters, got {world0['clusters']}"

        # 2. Tag the rotated narrow bar discovered purely by depth and verify MCP `carry` dry-run refusal!
        bar_cl = next(
            c
            for c in world0["clusters"]
            if max(c["half_extents"][0], c["half_extents"][1]) > 0.035
            and min(c["half_extents"][0], c["half_extents"][1]) < 0.032
            and abs(c["centroid"][1]) < 0.12
        )
        tag_rec = mcp.call_tool_json("tag_object", {"cluster_id": bar_cl["cluster_id"], "label": "depth_bar"})
        assert tag_rec["ok"] is True

        # Unreachable carry MUST refuse BEFORE sending a single 1 kHz torque (tick_count == 0)!
        bad_rec = mcp.call_tool_json("carry", {"label": "depth_bar", "target_xyz": [1.85, 0.0, 0.05]})
        assert bad_rec["ok"] is False and bad_rec["fault"]["kind"] == "UnreachablePose"
        tr_bad = client.get_traces(cmd_id=int(bad_rec["cmd_id"]), limit=1)[0]
        assert tr_bad["tick_count"] == 0, f"expected 0 ticks on dry-run refusal, got {tr_bad}"

        # 3. Execute consolidated verified `carry` on the depth-discovered bar to a clear tabletop spot.
        c0 = bar_cl["centroid"]
        goal = [c0[0] - 0.05, c0[1] + 0.03, c0[2]]
        rec_carry = mcp.call_tool_json("carry", {"label": "depth_bar", "target_xyz": goal})
        assert rec_carry["ok"] is True, f"depth-only carry failed: {rec_carry}"

        # 4. Execute torque-sensed compliant `press` via MCP.
        rec_press = mcp.call_tool_json("press", {"label": "depth_bar", "force_n": 4.5})
        assert rec_press["ok"] is True, f"MCP press failed: {rec_press}"

        print(
            f"\n[RGBD+CONSOLIDATED] depth_clusters={len(world0['clusters'])} | "
            "dry-run ticks=0 | carry OK | press OK"
        )
