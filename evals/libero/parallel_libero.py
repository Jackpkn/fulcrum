"""Multi-CPU parallel LIBERO worker pool.

Runs LIBERO episodes concurrently across separate OS processes (`spawn` context so each worker
owns an isolated MuJoCo / OpenGL context, single-threaded BLAS/OMP, and its own warm VLM/agy
provider).
"""

from __future__ import annotations

import atexit
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any, Iterator

_WORKER_PROVIDER: Any = None


def _init_worker(backend: str, model: str | None, env_file: str) -> None:
    """Initialize one isolated CPU worker with single-threaded BLAS and its own warm VLM provider."""
    global _WORKER_PROVIDER
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"

    from evals.common.providers import create_provider, load_env_file

    load_env_file(env_file)
    load_env_file(".env")
    _WORKER_PROVIDER = create_provider(backend, model=model)
    atexit.register(_WORKER_PROVIDER.close)


def _run_worker_job(job: dict[str, Any]) -> dict[str, Any]:
    from evals.libero.benchmark_runner import run_episode

    assert _WORKER_PROVIDER is not None, "worker provider not initialized"
    rec_dir = Path(job["record_dir"]) if job.get("record_dir") else None
    try:
        row = run_episode(
            suite=str(job["suite"]),
            task_id=int(job["task_id"]),
            init_state_idx=int(job["init_state_idx"]),
            mode=str(job["mode"]),
            provider=_WORKER_PROVIDER,
            max_wall_s=float(job["max_wall_s"]),
            record_dir=rec_dir,
            pose_tolerance_m=job.get("pose_tolerance_m"),
        )
        row["worker_pid"] = os.getpid()
        return row
    except Exception as exc:
        return {
            "suite": str(job["suite"]),
            "task_id": int(job["task_id"]),
            "task_language": "",
            "init_state_idx": int(job["init_state_idx"]),
            "mode": str(job["mode"]),
            "model": _WORKER_PROVIDER.name,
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
