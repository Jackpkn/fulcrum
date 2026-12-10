"""End-to-end cross-process verification of Fulcrum's zero-copy SHM IPC, stdio MCP server,
and model-agnostic VLM providers against a live 1 kHz Rust/MuJoCo daemon process.
"""

from __future__ import annotations

import base64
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
from agent.providers import AnthropicProvider, GeminiStudioProvider, OpenAICompatProvider, create_provider
from agent.shm_client import FulcrumShmClient, class_hash

DAEMON_BIN = REPO_ROOT / "target" / "release" / "fulcrum_daemon"


def _spawn_daemon(scene: str, shm_path: Path, export_xml: Path | None = None) -> subprocess.Popen[str]:
    assert DAEMON_BIN.is_file(), f"Missing {DAEMON_BIN}; run `cargo build --release` first."
    xml_out = export_xml if export_xml is not None else shm_path.with_suffix(".xml")
    cmd = [
        str(DAEMON_BIN),
        "--scene",
        scene,
        "--perception",
        "oracle",
        "--shm-path",
        str(shm_path),
        "--export-xml",
        str(xml_out),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if "fulcrum-daemon ready" in line:
            return proc
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"fulcrum-daemon exited early (rc={proc.returncode}): {err}")
    proc.terminate()
    raise TimeoutError("Timed out waiting for fulcrum-daemon ready banner")


@pytest.fixture()
def live_stack_daemon(tmp_path: Path) -> Iterator[Path]:
    shm_path = tmp_path / "fulcrum_stack.shm"
    proc = _spawn_daemon("stack", shm_path)
    try:
        yield shm_path
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.fixture()
def live_flip_daemon(tmp_path: Path) -> Iterator[Path]:
    shm_path = tmp_path / "fulcrum_flip.shm"
    proc = _spawn_daemon("flip", shm_path)
    try:
        yield shm_path
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.fixture()
def live_blocker_daemon(tmp_path: Path) -> Iterator[Path]:
    shm_path = tmp_path / "fulcrum_blocker.shm"
    proc = _spawn_daemon("blocker", shm_path)
    try:
        yield shm_path
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_class_hash_normalization() -> None:
    assert class_hash("Top Cube") == class_hash("  top_cube ")
    assert class_hash("top-cube") == class_hash("TOP_CUBE")
    assert class_hash("top_cube") != class_hash("base_block")


def test_provider_factory_supports_any_model_name() -> None:
    p_gpt = create_provider("openai", model="gpt-6.2-astra")
    assert isinstance(p_gpt, OpenAICompatProvider)
    assert p_gpt.name == "openai:gpt-6.2-astra"

    p_claude = create_provider("anthropic", model="claude-opus-4-6")
    assert isinstance(p_claude, AnthropicProvider)
    assert p_claude.name == "anthropic:claude-opus-4-6"

    p_gemini = create_provider("gemini", model="gemini-3-flash-preview")
    assert isinstance(p_gemini, GeminiStudioProvider)
    assert p_gemini.name == "gemini:gemini-3-flash-preview"

    with pytest.raises(ValueError):
        create_provider("unknown_backend")


def test_cross_process_shm_latency_and_mcp_stack(live_stack_daemon: Path) -> None:
    with FulcrumShmClient(live_stack_daemon) as client:
        # 1. Measure cross-process zero-copy SHM read latency (Python ctypes -> Rust mmap SeqLock)
        t0 = time.perf_counter_ns()
        iters = 200
        world = {}
        for _ in range(iters):
            world = client.observe_world()
        avg_us = (time.perf_counter_ns() - t0) / iters / 1_000.0
        assert avg_us < 2000.0, f"expected fast SHM read (<2ms including Python dict alloc), got {avg_us:.1f}us"

        labels = {o["label"] for o in world["objects"]}
        assert labels == {"base_block", "top_cube"}
        assert world["telemetry"]["ee_pos"][2] > 0.1

        # 2. Verify stdio MCP JSON-RPC protocol: initialize -> tools/list -> tools/call(stack)
        init_resp = handle_rpc(client, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp is not None
        assert init_resp["result"]["serverInfo"]["name"] == "fulcrum-mcp"

        list_resp = handle_rpc(client, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert list_resp is not None
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        assert {"observe_world", "pick", "place", "stack", "flip", "emergency_stop", "get_trace"} <= tool_names

        stack_resp = handle_rpc(
            client,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "stack",
                    "arguments": {"top_label": "top_cube", "base_label": "base_block"},
                },
            },
        )
        assert stack_resp is not None
        receipt = json.loads(stack_resp["result"]["content"][0]["text"])
        assert receipt["ok"] is True, f"cross-process MCP stack failed: {receipt}"
        assert receipt["fault"]["kind"] == "None"

        # 3. Verify post-stack world state via SHM confirms top_cube is physically elevated onto base_block
        after = client.observe_world()
        by_label = {o["label"]: o for o in after["objects"]}
        assert by_label["top_cube"]["pos_world"][2] > by_label["base_block"]["pos_world"][2] + 0.03

        # 4. Verify flight-recorder trace over SHM + MCP get_trace
        trace_resp = handle_rpc(
            client,
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_trace", "arguments": {"limit": 1}}},
        )
        assert trace_resp is not None
        traces = json.loads(trace_resp["result"]["content"][0]["text"])["traces"]
        assert len(traces) == 1
        tr = traces[0]
        assert tr["ok"] is True and tr["dof"] == 7
        assert tr["tick_count"] > 50 and tr["tick_avg_us"] < 1000
        assert tr["ccd_checks"] > 0 and len(tr["stages"]) >= 3
        print(
            f"\n[SHM] observe_world={avg_us:.1f}us | [TRACE] plan={tr['plan_us']}us "
            f"tick(avg/p99)={tr['tick_avg_us']}/{tr['tick_p99_us']}us ccd={tr['ccd_checks']}"
        )


def test_cross_process_mcp_flip_180(live_flip_daemon: Path) -> None:
    with FulcrumShmClient(live_flip_daemon) as client:
        resp = handle_rpc(
            client,
            {
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "flip",
                    "arguments": {"label": "brick_a", "axis": [1.0, 0.0, 0.0], "angle_rad": 3.14159265},
                },
            },
        )
        assert resp is not None
        rec = json.loads(resp["result"]["content"][0]["text"])
        assert rec["ok"] is True, f"cross-process MCP flip failed: {rec}"
        after = client.observe_world()
        brick = next(o for o in after["objects"] if o["label"] == "brick_a")
        assert brick["top_normal_world"][2] < -0.5


def test_cross_process_mcp_blocker_refusal_and_auto_clear(live_blocker_daemon: Path) -> None:
    with FulcrumShmClient(live_blocker_daemon) as client:
        # Strict mode (allow_auto_clear=False) MUST fail fast with BlockedBy(tall_blocker)
        strict_resp = handle_rpc(
            client,
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "pick",
                    "arguments": {"label": "target_cube", "allow_auto_clear": False},
                },
            },
        )
        assert strict_resp is not None
        rec_strict = json.loads(strict_resp["result"]["content"][0]["text"])
        assert rec_strict["ok"] is False
        assert rec_strict["fault"]["kind"] == "BlockedBy"
        assert rec_strict["fault"]["blocker"]["class_hash"] == hex(class_hash("tall_blocker"))

        # Auto-clear mode moves tall_blocker to free parking pocket and picks target_cube cleanly
        auto_resp = handle_rpc(
            client,
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "pick",
                    "arguments": {"label": "target_cube", "allow_auto_clear": True},
                },
            },
        )
        assert auto_resp is not None
        rec_auto = json.loads(auto_resp["result"]["content"][0]["text"])
        assert rec_auto["ok"] is True, f"cross-process auto-clear failed: {rec_auto}"
        assert rec_auto["auto_cleared_blocker"] is True


@pytest.fixture()
def live_benchmark_daemon(tmp_path: Path) -> Iterator[tuple[Path, Path]]:
    shm_path = tmp_path / "fulcrum_benchmark.shm"
    xml_path = tmp_path / "fulcrum_benchmark.xml"
    proc = _spawn_daemon("benchmark", shm_path, export_xml=xml_path)
    try:
        yield shm_path, xml_path
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_cross_process_open_world_vision_tag_push_pull_and_rotated_pick(
    live_benchmark_daemon: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shm_path, xml_path = live_benchmark_daemon
    monkeypatch.setenv("FULCRUM_SCENE_XML", str(xml_path))

    with FulcrumShmClient(shm_path) as client:
        # 1. Verify benchmark starts 100% untagged with unlabeled 3D clusters discovered live.
        world0 = client.observe_world()
        assert world0["objects"] == [], f"expected zero pre-registered labels, got {world0['objects']}"
        clusters = world0["clusters"]
        assert len(clusters) == 5, f"expected 5 unlabeled foreground clusters, got {len(clusters)}"

        # 2. Verify multimodal MCP `capture_view` returns real RGB PNG + Set-of-Mark pixel projections.
        for cam_name in ("overhead_cam", "wrist_cam"):
            view_resp = handle_rpc(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": 30,
                    "method": "tools/call",
                    "params": {"name": "capture_view", "arguments": {"camera": cam_name}},
                },
            )
            assert view_resp is not None
            blocks = view_resp["result"]["content"]
            assert blocks[0]["type"] == "image" and blocks[0]["mimeType"] == "image/png"
            png_bytes = base64.b64decode(blocks[0]["data"])
            assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n") and len(png_bytes) > 1000
            meta = json.loads(blocks[1]["text"])
            assert meta["camera"] == cam_name
            if cam_name == "overhead_cam":
                projected = [c for c in meta["clusters"] if c["pixel_uv"] is not None]
                assert len(projected) >= 4, f"expected >=4 projected badges on overhead_cam, got {meta['clusters']}"

        # 3. Discover objects purely by live cluster geometry (zero hardcoded names/coords) & tag via MCP.
        bowl_cl = next(c for c in clusters if max(c["half_extents"][0], c["half_extents"][1]) > 0.072)
        crate_cl = next(
            c
            for c in clusters
            if c["cluster_id"] != bowl_cl["cluster_id"]
            and min(c["half_extents"][0], c["half_extents"][1]) > 0.045
        )
        pitcher_cl = next(
            c
            for c in clusters
            if c["half_extents"][2] > 0.030 and max(c["half_extents"][0], c["half_extents"][1]) < 0.040
        )
        bar_cl = next(
            c
            for c in clusters
            if max(c["half_extents"][0], c["half_extents"][1]) > 0.045
            and min(c["half_extents"][0], c["half_extents"][1]) < 0.025
        )
        handle_cl = next(c for c in clusters if abs(c["half_extents"][2] - 0.014) < 0.004)

        for req_id, cid, lbl, is_cont, has_liq in (
            (31, crate_cl["cluster_id"], "heavy_box", False, False),
            (32, bar_cl["cluster_id"], "red_bar", False, False),
            (33, handle_cl["cluster_id"], "cabinet_handle", False, False),
            (34, pitcher_cl["cluster_id"], "water_pitcher", True, True),
            (35, bowl_cl["cluster_id"], "catch_bowl", True, False),
        ):
            tag_resp = handle_rpc(
                client,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "tools/call",
                    "params": {
                        "name": "tag_object",
                        "arguments": {
                            "cluster_id": cid,
                            "label": lbl,
                            "material": "wood",
                            "is_container": is_cont,
                            "has_liquid": has_liq,
                        },
                    },
                },
            )
            assert tag_resp is not None
            rec = json.loads(tag_resp["result"]["content"][0]["text"])
            assert rec["ok"] is True, f"tag_object failed for {lbl}: {rec}"

        world1 = client.observe_world()
        assert {o["label"] for o in world1["objects"]} == {
            "heavy_box",
            "red_bar",
            "cabinet_handle",
            "water_pitcher",
            "catch_bowl",
        }

        # 4. Non-prehensile `push` slides the wide ungraspable crate cleanly along -Y.
        c0 = crate_cl["centroid"]
        push_resp = handle_rpc(
            client,
            {
                "jsonrpc": "2.0",
                "id": 36,
                "method": "tools/call",
                "params": {
                    "name": "push",
                    "arguments": {"label": "heavy_box", "target_xyz": [c0[0], c0[1] - 0.08, c0[2]]},
                },
            },
        )
        assert push_resp is not None
        rec_push = json.loads(push_resp["result"]["content"][0]["text"])
        assert rec_push["ok"] is True, f"cross-process push failed: {rec_push}"
        after_push = {o["label"]: o for o in client.observe_world()["objects"]}
        moved_crate = math.hypot(
            after_push["heavy_box"]["pos_world"][0] - c0[0],
            after_push["heavy_box"]["pos_world"][1] - c0[1],
        )
        assert moved_crate >= 0.035, f"expected crate to slide >=3.5cm, moved {moved_crate:.3f}m"

        # 5. Compliant `pull_articulated` opens the +18 deg rotated wooden drawer with zero yaw knowledge.
        h0 = handle_cl["centroid"]
        pull_resp = handle_rpc(
            client,
            {
                "jsonrpc": "2.0",
                "id": 37,
                "method": "tools/call",
                "params": {
                    "name": "pull_articulated",
                    "arguments": {
                        "handle_label": "cabinet_handle",
                        "pull_axis_hint": [0.0, -1.0, 0.0],
                        "distance_m": 0.11,
                    },
                },
            },
        )
        assert pull_resp is not None
        rec_pull = json.loads(pull_resp["result"]["content"][0]["text"])
        assert rec_pull["ok"] is True, f"cross-process pull_articulated failed: {rec_pull}"
        after_pull = {o["label"]: o for o in client.observe_world()["objects"]}
        moved_drawer = math.hypot(
            after_pull["cabinet_handle"]["pos_world"][0] - h0[0],
            after_pull["cabinet_handle"]["pos_world"][1] - h0[1],
        )
        assert moved_drawer >= 0.05, f"expected drawer to open >=5cm, moved {moved_drawer:.3f}m"

        # 6. Verified SO(3) `pour` from hollow pitcher into catching bowl.
        pour_resp = handle_rpc(
            client,
            {
                "jsonrpc": "2.0",
                "id": 38,
                "method": "tools/call",
                "params": {
                    "name": "pour",
                    "arguments": {"source_label": "water_pitcher", "target_label": "catch_bowl"},
                },
            },
        )
        assert pour_resp is not None
        rec_pour = json.loads(pour_resp["result"]["content"][0]["text"])
        assert rec_pour["ok"] is True, f"cross-process pour failed: {rec_pour}"

        # Place pitcher cleanly back onto table before picking rotated bar.
        p0 = pitcher_cl["centroid"]
        place_resp = handle_rpc(
            client,
            {
                "jsonrpc": "2.0",
                "id": 39,
                "method": "tools/call",
                "params": {"name": "place", "arguments": {"xyz": [p0[0], p0[1], p0[2]]}},
            },
        )
        assert place_resp is not None
        assert json.loads(place_resp["result"]["content"][0]["text"])["ok"] is True

        # 7. Orientation-aware `pick` aligns gripper jaws to the +34 deg rotated bar.
        pick_resp = handle_rpc(
            client,
            {
                "jsonrpc": "2.0",
                "id": 40,
                "method": "tools/call",
                "params": {"name": "pick", "arguments": {"label": "red_bar"}},
            },
        )
        assert pick_resp is not None
        rec_pick = json.loads(pick_resp["result"]["content"][0]["text"])
        assert rec_pick["ok"] is True, f"cross-process rotated pick failed: {rec_pick}"
        after_pick = {o["label"]: o for o in client.observe_world()["objects"]}
        assert after_pick["red_bar"]["visibility"] == "HeldByGripper"
        assert after_pick["red_bar"]["pos_world"][2] > 0.065
        print(
            f"\n[OPEN-WORLD] clusters=5 -> capture_view OK -> tag_object x5 -> "
            f"push={moved_crate * 100:.1f}cm -> drawer_pull={moved_drawer * 100:.1f}cm -> pour OK -> rotated_pick OK"
        )
