"""Shared stdio JSON-RPC helper driving the compiled native `fulcrum_mcp` binary in tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class FulcrumMcpSubprocess:
    """Persistent stdio JSON-RPC connection to `target/release/fulcrum_mcp`."""

    def __init__(
        self,
        shm_path: str | Path,
        *,
        xml_path: str | Path | None = None,
        left_shm: str | Path | None = None,
        right_shm: str | Path | None = None,
    ) -> None:
        mcp_bin = REPO_ROOT / "target" / "release" / "fulcrum_mcp"
        if not mcp_bin.is_file():
            raise FileNotFoundError(f"Missing {mcp_bin}; run `cargo build --release` first.")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT)
        if xml_path is not None:
            env["FULCRUM_SCENE_XML"] = str(xml_path)
        if left_shm is not None:
            env["FULCRUM_LEFT_SHM"] = str(left_shm)
        if right_shm is not None:
            env["FULCRUM_RIGHT_SHM"] = str(right_shm)

        self._proc = subprocess.Popen(
            [str(mcp_bin), "--shm-path", str(shm_path)],
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._next_id = 1

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        req: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            req["params"] = params
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(req) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"fulcrum_mcp closed stdout (rc={self._proc.poll()}): {err}")
        return json.loads(line)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self.rpc("tools/call", {"name": name, "arguments": arguments or {}})
        assert "result" in resp, f"MCP tool `{name}` error: {resp}"
        return resp

    def call_tool_json(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self.call_tool(name, arguments)
        return json.loads(resp["result"]["content"][0]["text"])

    def close(self) -> None:
        if self._proc.stdin:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
        try:
            self._proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            self._proc.kill()

    def __enter__(self) -> "FulcrumMcpSubprocess":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
