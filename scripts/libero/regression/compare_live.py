"""Build a paired report from two seeded interactive runs."""

import argparse
import html
import json
import os
from pathlib import Path

from .panel import EPISODES, key


def metrics(folder, episode):
    row = json.loads((folder / (key(episode) + ".json")).read_text())
    assert row["via_mcp"] and row["planner_calls"] == len(row["usage"])
    captures = [t for t in row["control_timings"] if t["tool"] == "libero_capture_view"]
    return (
        dict(
            success=int(row["success"]),
            wall_s=row["wall_s"],
            local_s=round(row["wall_s"] - row["unoverlapped_inference_s"], 3),
            calls=row["planner_calls"],
            images=sum(u["images"] for u in row["usage"]),
            image_bytes=sum(u["image_bytes"] for u in row["usage"]),
            text_bytes=sum(
                u["snapshot_bytes"] + u["reply_bytes"] for u in row["usage"]
            ),
            captures=len(captures),
            capture_ms=round(sum(t["tool_ns"] for t in captures) / 1e6, 2),
            faults=row["fault_interrupts"],
            contacts=row["unintended_contact_count"],
            discarded=row["discarded_lookahead"],
        ),
        row,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    rows = {}
    page = ["""<!doctype html><meta charset="utf-8"><title>Fulcrum · LIBERO</title>
    <style>body{background:#101820;color:#def;font:16px system-ui;margin:4% auto;width:92%;max-width:1120px}
    section{display:grid;grid-template-columns:1fr 1fr;gap:2%} video{width:100%;border-radius:10px}
    h2{margin-top:2em}b{color:#8ed}p{line-height:1.6}</style>
    <h1>Fulcrum · Six paired LIBERO trials</h1>
    <p>Local time excludes non-overlapping planner wait. Runs shared the machine.
    Wall time includes interactive decisions. Tokens and billing unavailable.
    Contact flags are audit warnings, even on successful goals.</p>"""]
    for episode in EPISODES:
        pair = rows[key(episode)] = {}
        for label, folder in (
            ("Baseline", args.baseline),
            ("Visual events", args.candidate),
        ):
            m, row = metrics(folder, episode)
            pair[label] = m
            if label == "Baseline":
                seed = row["episode_seed"]
                page.append(f'<h2>{html.escape(row["task_language"])}</h2><section>')
            elif row["episode_seed"] != seed:
                raise ValueError("Unmatched seeds")
            video = folder / "videos" / Path(row["video_path"]).name
            url = html.escape(
                os.path.relpath(video.resolve(strict=True), args.candidate)
            )
            status = "PASS" if m["success"] else "FAIL"
            page.append(
                f"""<div><b>{label} · {status}</b>
            <p>{m["local_s"]:.2f}s local · {m["wall_s"]:.2f}s wall · {m["calls"]} calls ·
            {m["images"]} images · {m["faults"]} faults · {m["contacts"]} contact flags</p>
            <video controls muted playsinline preload="metadata" src="{url}"></video></div>"""
            )
        page.append("</section>")
    (args.candidate / "index.html").write_text("\n".join(page))
    (args.candidate / "comparison.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
