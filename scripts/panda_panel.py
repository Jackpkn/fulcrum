"""Local stdio MCP client. Save observations separately from visual planner decisions."""

import argparse
import base64
import time
import json
import subprocess
import sys
from pathlib import Path


def reserve_trial(out, args):
    """Reserve before MCP execution so interrupted attempts count too."""
    seed = int(args["seed"])
    for request in out.glob("*/request.json"):
        if json.loads(request.read_text())["seed"] == seed:
            raise ValueError(f"Seed {seed} already used in {request.parent.name}")
    reserved = out / "first_attempts"
    reserved.mkdir(exist_ok=True)
    with (reserved / f"{seed}.json").open("x") as handle:
        json.dump(args, handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wrist-rgb",
        action="store_true",
        help="Include left and right wrist RGB views",
    )
    parser.add_argument(
        "--unseen", action="store_true",
        help="Reject seeds already run in the local Panda workcell history",
    )
    parser.add_argument("jobs", nargs="+", type=Path)
    options = parser.parse_args()
    out = Path("benchmarks/panda_lab")
    out.mkdir(exist_ok=True, parents=True)
    with subprocess.Popen(
        [sys.executable, "-m", "agent.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as server:
        events = out / "calls.jsonl"

        def record(**event):
            with events.open("a") as f:
                print(json.dumps(event), file=f)

        def rpc(method, params, idx):
            request = dict(jsonrpc="2.0", method=method, params=params)
            if idx is not None:
                request["id"] = idx
            start = time.perf_counter_ns()
            wall = time.time_ns()
            print(json.dumps(request), file=server.stdin, flush=True)
            if idx is None:
                return
            response = json.loads(server.stdout.readline())
            end = time.time_ns()
            record(
                method=method,
                params=params,
                start_ns=wall,
                end_ns=end,
                elapsed_ms=(time.perf_counter_ns() - start) / 1e6,
                error="error" in response
                or response.get("result", {}).get("isError", False),
            )
            if "error" in response:
                raise RuntimeError(response["error"])
            return response["result"]

        rpc(
            "initialize",
            dict(
                protocolVersion="2024-11-05",
                capabilities={},
                clientInfo=dict(name="contact-panel", version="1"),
            ),
            0,
        )
        rpc("notifications/initialized", {}, None)
        for i, job in enumerate(options.jobs, 1):
            args = json.loads(job.read_text())
            if options.wrist_rgb:
                args["wrist_rgb"] = True
            task = args["scene"] + "-" + str(args["seed"])
            name = "panda_run" if "moves" in args else "panda_scan"
            if options.unseen and name == "panda_run":
                reserve_trial(out, args)
            result = rpc("tools/call", dict(name=name, arguments=args), i)
            suffixes = iter(("", "_left_wrist", "_right_wrist"))
            for item in result["content"]:
                if item["type"] == "image":
                    (out / f"{task}_{name}{next(suffixes)}.png").write_bytes(
                        base64.b64decode(item["data"])
                    )
                else:
                    print(item["text"], flush=True)
            record(
                task=task,
                tool=name,
                saved_ns=time.time_ns(),
                text=[c["text"] for c in result["content"] if c["type"] == "text"],
            )
            if result.get("isError"):
                raise RuntimeError("MCP failed")
        server.stdin.close()


if __name__ == "__main__":
    main()
