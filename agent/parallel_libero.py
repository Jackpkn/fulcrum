"""Multi-CPU parallel LIBERO worker pool and MCP tool-surface bridge.

Runs LIBERO episodes concurrently across separate OS processes (`spawn` context so each worker
owns an isolated MuJoCo / OpenGL context, single-threaded BLAS/OMP, and its own warm VLM/agy
provider) and optionally routes every capture/tag/action through `LiberoMcpSession` (`libero_load`,
`libero_capture_view`, `libero_tag_object`, `libero_act`).
"""

from __future__ import annotations

import atexit
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any, Iterator

from agent.libero_mcp import LiberoMcpSession
from agent.platforms.base import PlatformAdapter, RgbdFrame, RobotProfile


class McpLiberoAdapter(PlatformAdapter):
    """Thin `PlatformAdapter` routing all LIBERO operations through `LiberoMcpSession` MCP tools."""

    def __init__(
        self,
        *,
        suite_name: str,
        task_id: int,
        init_state_idx: int = 0,
        record_path: Path | None = None,
        record_stride: int = 1,
    ) -> None:
        self._session = LiberoMcpSession()
        self._load_args: dict[str, Any] = {
            "suite": suite_name,
            "task_id": int(task_id),
            "init_state_idx": int(init_state_idx),
            "live_preview_path": None,
        }
        if record_path is not None:
            self._load_args["record_path"] = str(record_path)
            self._load_args["record_stride"] = record_stride
        self._last_world: dict[str, Any] = {}
        self._task_language = ""
        self._saved_video: dict[str, Any] | None = None
        self.reset()

    @property
    def control_timings(self):
        return list(self._session.trace.calls)

    def reset(self) -> dict[str, Any]:
        self._saved_video = None
        res = self._session.handle_tool("libero_load", dict(self._load_args))
        self._last_world = json.loads(res["content"][0]["text"])
        self._task_language = str(self._last_world.get("task", ""))
        return self._last_world

    @property
    def profile(self) -> RobotProfile:
        return self._session._require().profile

    @property
    def task_language(self) -> str:
        return self._task_language

    @property
    def total_steps(self) -> int:
        return int(self._session._require().total_steps)

    @property
    def success_at_any_step(self) -> bool:
        return bool(self._session._require().success_at_any_step)

    @property
    def contact_auditor(self) -> Any:
        return self._session._require().contact_auditor

    def capture_rgbd(self, camera: str = "agentview", width: int = 384, height: int = 384) -> RgbdFrame:
        return self._session._require().capture_rgbd(camera=camera, width=width, height=height)

    def observe_world(self) -> dict[str, Any]:
        self._last_world = self._session._require().observe_world()
        return self._last_world

    @property
    def _tags(self):
        return self._session._require()._tags

    def enable_motion(self, memory):
        from agent.motion_program import MotionSession
        self._session.motion = MotionSession(self._session._require(), memory)
        return self._session.motion

    def capture_mcp_views_and_world(self) -> tuple[str, str, dict[str, Any]]:
        """Invoke `libero_capture_view` MCP tool and return `(agentview_b64, wrist_b64, meta)`."""
        if self._session.motion is not None and self._last_world.get("total_steps") == self.total_steps:
            self._session.current_observation = self._last_world
        res = self._session.handle_tool("libero_capture_view", {})
        blocks = res["content"]
        ov_b64 = str(blocks[0]["data"])
        wr_b64 = str(blocks[1]["data"])
        meta = json.loads(blocks[2]["text"])
        return ov_b64, wr_b64, meta

    def execute_skill(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "tag_object":
            res = self._session.handle_tool("libero_tag_object", dict(args))
        else:
            res = self._session.handle_tool("libero_act", {"skill": name, "args": dict(args)})
        out = json.loads(res["content"][0]["text"])
        if "official_check_success" in out:
            self._last_world["success"] = bool(out["official_check_success"])
        if isinstance(out.get("video"), dict) and out["video"].get("exists"):
            self._saved_video = dict(out["video"])
        return out

    def check_success(self) -> bool:
        return bool(self._session._require().check_success())

    def save_video(self) -> dict[str, Any]:
        if self._saved_video is not None and self._saved_video.get("exists"):
            return dict(self._saved_video)
        res = self._session.handle_tool("libero_act", {"skill": "save_video", "args": {}})
        payload = json.loads(res["content"][0]["text"])
        vid = dict(payload.get("video") or {"exists": False})
        if vid.get("exists"):
            self._saved_video = vid
        return vid

    def close(self) -> None:
        self._session.close()


_WORKER_PROVIDER: Any = None


def _init_worker(backend: str, model: str | None, env_file: str) -> None:
    """Initialize one isolated CPU worker with single-threaded BLAS and its own warm VLM provider."""
    global _WORKER_PROVIDER
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"

    from agent.providers import create_provider, load_env_file

    load_env_file(env_file)
    load_env_file(".env")
    _WORKER_PROVIDER = create_provider(backend, model=model)
    atexit.register(_WORKER_PROVIDER.close)


def _run_worker_job(job: dict[str, Any]) -> dict[str, Any]:
    from agent.benchmark_runner import run_episode, task_key

    assert _WORKER_PROVIDER is not None, "worker provider not initialized"
    rec_dir = Path(job["record_dir"]) if job.get("record_dir") else None
    try:
        row = run_episode(
            suite=str(job["suite"]),
            task_id=task_key(job["task_id"]),
            init_state_idx=int(job["init_state_idx"]),
            mode=str(job["mode"]),
            provider=_WORKER_PROVIDER,
            max_wall_s=float(job["max_wall_s"]),
            record_dir=rec_dir,
            pose_tolerance_m=job.get("pose_tolerance_m"),
            via_mcp=bool(job.get("via_mcp", False)),
            max_usd=float(job.get("max_usd", 4.0)),
            perturb=job.get("perturb"),
        )
        row["worker_pid"] = os.getpid()
        return row
    except Exception as exc:
        return {
            "suite": str(job["suite"]),
            "task_id": task_key(job["task_id"]),
            "task_language": "",
            "init_state_idx": int(job["init_state_idx"]),
            "mode": str(job["mode"]),
            "model": _WORKER_PROVIDER.name,
            "via_mcp": bool(job.get("via_mcp", False)),
            "worker_pid": os.getpid(),
            "success": False,
            "wall_s": 0.0,
            "vlm_wall_s": 0.0,
            "sim_steps": 0,
            "planner_calls": 0,
            "ops_executed": 0,
            "reconciled_plans": 0,
            "fault_interrupts": 0,
            "stale_plan_invalidations": 0,
            "contact_audited": False,
            "unintended_contact_count": None,
            "unintended_contacts": [],
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "video_path": "",
            "reports": [f"episode_error: {exc}"],
        }


def run_jobs_parallel(
    jobs: list[dict[str, Any]],
    *,
    workers: int,
    backend: str,
    model: str | None,
    env_file: str,
) -> Iterator[dict[str, Any]]:
    """Execute LIBERO episode jobs across `workers` isolated OS processes (one per CPU core)."""
    n_workers = max(1, min(int(workers), len(jobs)))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(backend, model, env_file),
    ) as pool:
        futures = [pool.submit(_run_worker_job, job) for job in jobs]
        for fut in as_completed(futures):
            yield fut.result()
