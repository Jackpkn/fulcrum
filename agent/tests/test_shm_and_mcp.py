"""End-to-end cross-process verification of Fulcrum's zero-copy SHM IPC, stdio MCP server,
and model-agnostic VLM providers against a live 1 kHz Rust/MuJoCo daemon process.
"""

from __future__ import annotations

import json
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


def _spawn_daemon(scene: str, shm_path: Path) -> subprocess.Popen[str]:
    assert DAEMON_BIN.is_file(), f"Missing {DAEMON_BIN}; run `cargo build --release` first."
    proc = subprocess.Popen(
        [str(DAEMON_BIN), "--scene", scene, "--shm-path", str(shm_path)],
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
