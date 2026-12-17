"""Compare immutable live results with separate diagnostics."""

import argparse
import csv
import html
import json
import os
import re
from pathlib import Path


def outcome(row):
    reports = row["reports"]
    for line in reversed(reports):
        fault = re.search(r"'kind': '([^']+)'", line)
        if fault:
            return fault[1]
        if "STALE_PLAN" in line:
            return "Stale plan"
    return "Goal reached" if row["success"] else "Goal unmet"


def planning_metrics(row):
    usage = row.get("usage", [])
    if row.get("adaptive") and len(usage) != row["planner_calls"]:
        raise ValueError("Missing adaptive call evidence")
    unmetered = not usage or any(call.get("unmetered") for call in usage)
    return dict(
        overlap_s=row.get("overlap_s", 0),
        discarded=row.get("discarded_lookahead", 0),
        lookahead_accepted=sum(e.get("commit") is True for e in row.get("lookahead", [])),
        images=sum(e.get("images", 0) for e in usage),
        image_bytes=sum(e.get("image_bytes", 0) for e in usage),
        snapshot_bytes=sum(e.get("snapshot_bytes", 0) for e in usage),
        reply_bytes=sum(e.get("reply_bytes", 0) for e in usage),
        **{key: None if unmetered else row.get(key)
           for key in ("input_tokens", "output_tokens", "total_tokens", "cost_usd")},
    )


def collect(roots):
    manifest = json.loads((roots[0] / "manifest.json").read_text())
    for base in roots[1:]:
        if json.loads((base / "manifest.json").read_text()) != manifest:
            raise ValueError("Different panels")
    if len(manifest["rows"]) != 100:
        raise ValueError("Incomplete panel")
    for i, case in enumerate(manifest["rows"]):
        matches = [
            root / f"{i:03d}"
            for root in roots
            if (root / f"{i:03d}/result.json").exists()
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one result for {i}")
        folder = matches[0]
        row = json.loads((folder / "result.json").read_text())
        if (
            row.get("replay")
            or not row["via_mcp"]
            or any(row[k] != case[k] for k in case)
        ):
            raise ValueError(f"Non-live or mismatched row {i}")
        video = folder.parent / "videos" / Path(row["video_path"]).name
        yield dict(
            index=i,
            **case,
            goal=row["task_language"],
            success=int(row["success"]),
            calls=row["planner_calls"],
            **planning_metrics(row),
            steps=row["sim_steps"],
            wall_s=row["wall_s"],
            planner_s=row["vlm_wall_s"],
            local_s=round(row["wall_s"] - row["unoverlapped_inference_s"], 3),
            contact_flags=row["unintended_contact_count"],
            last_event=outcome(row),
            video=os.path.relpath(video.resolve(strict=True), roots[0]),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--diagnostics", type=Path)
    parser.add_argument("--live-retries", type=Path)
    args = parser.parse_args()
    out = args.roots[0]
    rows = list(collect(args.roots))
    with (out / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    passed = sum(r["success"] for r in rows)
    page = [
        """<!doctype html><meta charset="utf-8"><title>Fulcrum · LIBERO 100</title>
    <style>body{margin:auto;padding:4%;max-width:1320px;background:#101823;color:#e8edf4;font:16px system-ui}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(380px,100%),1fr));gap:18px}
    section{background:#1b2839;padding:16px;border-radius:10px}video{width:100%}h3{min-height:52px}
    summary,button{cursor:pointer}button{padding:9px;margin:12px 6px 20px 0}b{color:#72e5cf}
    .fail b{color:#ffaf87}small{color:#bfd3e5}a{color:lightblue}</style>""",
        f"<h1>Fulcrum · {passed}/100 goals reached</h1>",
        '<p>New layouts on previously attempted task IDs. Local time excludes planner wait. The last reported fault can precede recovery. Token and cost fields are blank for unmetered requests. LIBERO scores the goal separately. <a href="scores.csv">Scores</a></p>',
    ]
    page.append(f'<p>{sum(r["calls"] for r in rows)} planner requests · '
                f'{sum(r["overlap_s"] > 0 for r in rows)} episodes with overlap · '
                f'{sum(r["success"] and r["contact_flags"] == 0 for r in rows)} successes without contact flags</p>')
    for title, mode in [
        ("All", ""),
        ("Failures", "fail"),
        ("Passes", "pass"),
        ("Multiple calls", "multi"),
        ("Overlapping", "overlap"),
        ("Contact flags", "contact"),
        ("Diagnostics", "paired"),
    ]:
        page.append(
            f"""<button onclick="document.querySelectorAll('section').forEach(e=>e.hidden=!e.className.includes('{mode}'))">{title}</button>"""
        )
    page.append("<main>")
    for row in rows:
        i = row["index"]
        state = "pass" if row["success"] else "fail"
        filters = " ".join(k for k, active in (
            ("multi", row["calls"] > 1), ("overlap", row["overlap_s"] > 0),
            ("contact", row["contact_flags"])) if active)
        diag = ""
        for folder, replay in [(args.live_retries, False), (args.diagnostics, True)]:
            if not folder:
                continue
            path = folder / f"{i:03d}" / "result.json"
            if path.exists():
                retry = json.loads(path.read_text())
                if retry["replay"] != replay or any(
                    retry[k] != row[k] for k in ("suite", "task_id", "init_state_idx")
                ):
                    raise ValueError("Unmatched diagnostic")
                url = os.path.relpath(
                    (folder / "videos" / Path(retry["video_path"]).name).resolve(
                        strict=True
                    ),
                    out,
                )
                label = "Program replay" if replay else "Live retry"
                diag += f'<details><summary>{label} · {"PASS" if retry["success"] else "FAIL"} · {html.escape(outcome(retry))}</summary><video controls muted preload="none" src="{html.escape(url)}"></video></details>'
        page.append(
            f"""<section class="{state} {filters} {'paired' if diag else ''}">
        <b>#{i:03d} · {state.upper()}</b> · {row["suite"]} / {row["task_id"]} · state {row["init_state_idx"]}
        <h3>{html.escape(row["goal"])}</h3>
        <video controls muted preload="none" poster="{html.escape(os.path.relpath(next(root/f'{i:03d}/views/1_agentview_som.png' for root in args.roots if (root/f'{i:03d}/result.json').exists()),out))}" src="{html.escape(row["video"])}"></video>
        <p>{row["local_s"]:.2f}s local · {row["wall_s"]:.2f}s wall · {row["calls"]} calls · {row["steps"]} steps</p>
        <p>{row["overlap_s"]:.2f}s overlap · {row["lookahead_accepted"]} accepted · {row["discarded"]} discarded</p>
        <small>{html.escape(row["last_event"])} · {row["contact_flags"]} contact flags</small>{diag}</section>"""
        )
    (out / "index.html").write_text("\n".join(page) + "</main>")


if __name__ == "__main__":
    main()
