"""Generate or install the MCP server config for Claude Code, Antigravity, or Cursor.

Usage:
    python scripts/install_mcp.py --client claude
    python scripts/install_mcp.py --client antigravity
    python scripts/install_mcp.py --client cursor
    python scripts/install_mcp.py --client antigravity --write
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def build_mcp_entry(repo_root: Path, python_bin: str, shm_path: str) -> dict[str, object]:
    mcp_bin = repo_root / "target" / "release" / "fulcrum_mcp"
    return {
        "command": str(mcp_bin),
        "args": ["--shm-path", shm_path],
        "cwd": str(repo_root),
        "env": {
            "FULCRUM_PYTHON": python_bin,
            "PYTHONPATH": str(repo_root),
        },
    }


def target_config_path(client: str) -> Path:
    home = Path.home()
    if client == "claude":
        return home / ".claude.json"
    if client == "antigravity":
        return home / ".gemini" / "antigravity" / "mcp_config.json"
    if client == "cursor":
        return home / ".cursor" / "mcp.json"
    raise ValueError(f"Unsupported client {client!r} (choose claude|antigravity|cursor)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Print or install Fulcrum MCP server configuration")
    parser.add_argument("--client", choices=("claude", "antigravity", "cursor"), default="claude")
    parser.add_argument("--shm-path", default="/tmp/fulcrum_bus.shm")
    parser.add_argument("--write", action="store_true", help="Merge into the client's MCP config file")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    venv_py = repo_root / ".venv" / "bin" / "python"
    python_bin = str(venv_py) if venv_py.is_file() else sys.executable
    entry = build_mcp_entry(repo_root, python_bin, args.shm_path)

    if not args.write:
        print(json.dumps({"mcpServers": {"fulcrum": entry}}, indent=2))
        return 0

    cfg_path = target_config_path(args.client)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, object] = {}
    if cfg_path.is_file():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    servers = dict(data.get("mcpServers") or {}) if isinstance(data.get("mcpServers"), dict) else {}
    servers["fulcrum"] = entry
    data["mcpServers"] = servers
    cfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Installed 'fulcrum' MCP server in {cfg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
