"""Per-skill randomized microbenchmark runner backed by Fulcrum's SHM flight-recorder traces.

Directly implements Robota-RSI's microbenchmark diagnosis loop (Sec 2.3, Fig. 4):
runs each consolidated skill across randomized poses & yaw orientations (`--randomize-seed`),
collects exact failing stage `i`, offending collision link, force peak, clearance, and
1 kHz tick p99 jitter, and outputs a structured JSON report for the RSI reviser.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

from evals.common.shm_client import FulcrumShmClient

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DAEMON_BIN = REPO_ROOT / "target" / "release" / "fulcrum_daemon"


@dataclass
class MicrobenchTrial:
    skill: str
    seed: int
    perception: str
    ok: bool
    fault_kind: str
    fault_link: str
    last_stage: str
    wall_ms: float
    plan_us: int
    tick_avg_us: int
    tick_p99_us: int
    ccd_checks: int
    peak_force_n: float
    min_clearance_m: float


@dataclass
class MicrobenchReport:
    skill: str
    perception: str
    n_trials: int
    success_rate: float
    mean_wall_ms: float
    mean_tick_p99_us: float
    failure_breakdown: dict[str, int]
    trials: list[MicrobenchTrial]

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill": self.skill,
            "perception": self.perception,
            "n_trials": self.n_trials,
            "success_rate": round(self.success_rate, 4),
            "mean_wall_ms": round(self.mean_wall_ms, 2),
            "mean_tick_p99_us": round(self.mean_tick_p99_us, 1),
            "failure_breakdown": self.failure_breakdown,
            "trials": [asdict(t) for t in self.trials],
        }


def _spawn_trial_daemon(
    scene: str,
    shm_path: Path,
    xml_path: Path,
    seed: int,
    perception: str,
) -> subprocess.Popen[str]:
    proc = subprocess.Popen(
        [
            str(DAEMON_BIN),
            "--scene",
            scene,
            "--shm-path",
            str(shm_path),
            "--export-xml",
            str(xml_path),
            "--randomize-seed",
            str(seed),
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
    raise TimeoutError("Timed out starting fulcrum_daemon for microbench trial")


def run_skill_microbench(
    skill: str,
    *,
    seeds: list[int] | None = None,
    perception: str = "oracle",
) -> MicrobenchReport:
    """Run `skill` across randomized start states and diagnose exact failure stages via `CommandTrace`."""
    trial_seeds = seeds if seeds is not None else [0, 1, 2]
    trials: list[MicrobenchTrial] = []
    failures: dict[str, int] = {}

    for seed in trial_seeds:
        with tempfile.TemporaryDirectory(prefix="fulcrum_mb_") as tmp:
            tmp_dir = Path(tmp)
            shm_path = tmp_dir / "bus.shm"
            xml_path = tmp_dir / "scene.xml"
            scene = "benchmark" if skill in ("carry", "push", "pull_articulated", "pour", "press") else "stack"
            proc = _spawn_trial_daemon(scene, shm_path, xml_path, seed, perception)
            try:
                with FulcrumShmClient(shm_path) as client:
                    world = client.observe_world()
                    t0 = time.monotonic()
                    if scene == "benchmark":
                        clusters = world["clusters"]
                        # Discover target cluster purely by live geometry (zero hardcoded coords!).
                        bar = next(
                            (
                                c
                                for c in clusters
                                if max(c["half_extents"][0], c["half_extents"][1]) > 0.042
                                and min(c["half_extents"][0], c["half_extents"][1]) < 0.028
                            ),
                            clusters[0],
                        )
                        client.tag_object(bar["cluster_id"], "item_a", material="wood")
                        c0 = bar["centroid"]
                        if skill == "carry":
                            rec = client.carry("item_a", target_xyz=(c0[0] - 0.05, c0[1] + 0.03, c0[2]))
                        elif skill == "press":
                            rec = client.press("item_a", axis=(0.0, 0.0, -1.0), force_n=4.5)
                        elif skill == "push":
                            crate = next(
                                (c for c in clusters if min(c["half_extents"][0], c["half_extents"][1]) > 0.045),
                                bar,
                            )
                            client.tag_object(crate["cluster_id"], "crate_a", material="wood")
                            cc = crate["centroid"]
                            rec = client.push("crate_a", (cc[0], cc[1] - 0.07, cc[2]))
                        elif skill == "pull_articulated":
                            handle = min(clusters, key=lambda c: c["half_extents"][2])
                            client.tag_object(handle["cluster_id"], "drawer_h", material="metal")
                            rec = client.pull_articulated("drawer_h", distance_m=0.10)
                        else:
                            rec = client.pick("item_a")
                    else:
                        rec = client.stack("top_cube", "base_block")

                    wall_ms = (time.monotonic() - t0) * 1000.0
                    traces = client.get_traces(cmd_id=int(rec["cmd_id"]), limit=1)
                    tr = traces[0] if traces else {}
                    stages = tr.get("stages", [])
                    last_stage = stages[-1].get("stage", "pre_plan") if stages else "pre_plan"
                    fk = rec["fault"]["kind"]
                    ok = bool(rec["ok"])
                    if not ok:
                        key = f"{fk}@{last_stage}"
                        failures[key] = failures.get(key, 0) + 1
                    trials.append(
                        MicrobenchTrial(
                            skill=skill,
                            seed=seed,
                            perception=perception,
                            ok=ok,
                            fault_kind=fk,
                            fault_link=str(tr.get("fault_link", "")),
                            last_stage=last_stage,
                            wall_ms=round(wall_ms, 2),
                            plan_us=int(tr.get("plan_us", 0)),
                            tick_avg_us=int(tr.get("tick_avg_us", 0)),
                            tick_p99_us=int(tr.get("tick_p99_us", 0)),
                            ccd_checks=int(tr.get("ccd_checks", 0)),
                            peak_force_n=float(rec.get("peak_force_n", 0.0)),
                            min_clearance_m=float(rec.get("min_clearance_m", 0.0)),
                        )
                    )
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()

    n = max(1, len(trials))
    sr = sum(1 for t in trials if t.ok) / n
    return MicrobenchReport(
        skill=skill,
        perception=perception,
        n_trials=len(trials),
        success_rate=sr,
        mean_wall_ms=sum(t.wall_ms for t in trials) / n,
        mean_tick_p99_us=sum(t.tick_p99_us for t in trials) / n,
        failure_breakdown=failures,
        trials=trials,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Fulcrum trace-driven per-skill microbenchmarks")
    parser.add_argument("--skill", default="carry", choices=["carry", "stack", "push", "pull_articulated", "press"])
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--perception", default="oracle", choices=["oracle", "rgbd"])
    args = parser.parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    report = run_skill_microbench(args.skill, seeds=seeds, perception=args.perception)
    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
