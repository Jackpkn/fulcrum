"""Lightweight local Unix-socket CLI bridge around `LiberoMcpSession`.

Reuses `agent.libero_mcp.LiberoMcpSession` directly (zero duplicated logic) so interactive
agents or scripts can drive LIBERO-Long with live video recording and desktop preview even
without restarting an already-running stdio MCP host.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import socket
import sys

from agent.libero_mcp import LiberoMcpSession

DEFAULT_SOCK = "/tmp/fulcrum_libero_bridge.sock"


def serve(sock_path: str) -> int:
    sp = Path(sock_path)
    if sp.exists():
        sp.unlink()
    session = LiberoMcpSession()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(4)
    print(f"libero-bridge ready | sock={sock_path}", flush=True)
    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                data = b""
                while not data.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                if not data.strip():
                    continue
                req = json.loads(data.decode("utf-8"))
                tool = str(req["tool"])
                args = dict(req.get("args") or {})
                try:
                    if tool == "__shutdown__":
                        session.close()
                        conn.sendall(b'{"ok": true}\n')
                        return 0
                    res = session.handle_tool(tool, args)
                    # Offload PNG images to /tmp so CLI stdout stays tiny and readable.
                    out_content = []
                    img_idx = 0
                    for item in res.get("content", []):
                        if item.get("type") == "image":
                            img_path = f"/tmp/libero_view_{img_idx}.png"
                            Path(img_path).write_bytes(base64.b64decode(item["data"]))
                            out_content.append({"type": "image_path", "path": img_path})
                            img_idx += 1
                        else:
                            out_content.append(item)
                    resp = {"ok": True, "content": out_content}
                except Exception as exc:
                    resp = {"ok": False, "error": str(exc)}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
    finally:
        session.close()
        srv.close()
        if sp.exists():
            sp.unlink()


def call_tool(sock_path: str, tool: str, args_json: str) -> int:
    args = json.loads(args_json)
    cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    cli.connect(sock_path)
    try:
        cli.sendall((json.dumps({"tool": tool, "args": args}) + "\n").encode("utf-8"))
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = cli.recv(65536)
            if not chunk:
                break
            buf += chunk
        print(buf.decode("utf-8").strip())
    finally:
        cli.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Local Unix-socket CLI bridge for LiberoMcpSession")
    parser.add_argument("--sock", default=DEFAULT_SOCK)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve")
    c = sub.add_parser("call")
    c.add_argument("tool")
    c.add_argument("args_json", nargs="?", default="{}")
    args = parser.parse_args()
    if args.cmd == "serve":
        return serve(args.sock)
    return call_tool(args.sock, args.tool, args.args_json)


if __name__ == "__main__":
    raise SystemExit(main())
