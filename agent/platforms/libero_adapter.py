"""Platform Adapter (`Omega_libero` + `kappa_libero`) porting Fulcrum's strategy, native RGB-D
perception (`libfulcrum_memory.dylib`), and verified composite skills directly onto the public
LIBERO benchmark (LIBERO-Long / LIBERO-Spatial / LIBERO-Object / LIBERO-Goal on Franka Panda).

Requires optional LIBERO + robosuite packages (`uv pip install robosuite bddl` + LIBERO editable).
Zero ground-truth object peeking: extracts 3D clusters purely from calibrated `agentview` and
`robot0_eye_in_hand` metric depth buffers via Fulcrum's native Rust/C11 perception engine.
"""

from __future__ import annotations

import argparse
import math
from typing import Any

import numpy as np

from agent.platforms.base import (
    NativeRgbdPerception,
    PlatformAdapter,
    RgbdFrame,
    RobotProfile,
)


def _linearize_opengl_depth(depth_buf: np.ndarray, znear: float, zfar: float) -> np.ndarray:
    """Convert normalized MuJoCo/robosuite OpenGL depth buffer [0, 1] into metric Z-depth (m)."""
    d = np.asarray(depth_buf, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    denom = np.maximum(1.0 - d * (1.0 - znear / max(zfar, 1e-6)), 1e-6)
    return (znear / denom).astype(np.float32)


class LiberoAdapter(PlatformAdapter):
    """LIBERO-Long / LIBERO-100 single-arm Franka Panda Platform Adapter (`Omega_libero`)."""

    def __init__(
        self,
        suite_name: str = "libero_10",
        task_id: int = 0,
        init_state_idx: int = 0,
        camera_size: int = 256,
    ) -> None:
        try:
            from libero.libero import benchmark, get_libero_path  # type: ignore[import-not-found]
            from libero.libero.envs import OffScreenRenderEnv  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "LIBERO is not installed in this Python environment. Install it cleanly with:\n"
                "  git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /tmp/LIBERO\n"
                "  uv pip install robosuite bddl easydict h5py && uv pip install --no-deps -e /tmp/LIBERO"
            ) from exc

        bench_dict = benchmark.get_benchmark_dict()
        self._suite = bench_dict[suite_name]()
        self._task = self._suite.get_task(task_id)
        self._init_states = self._suite.get_task_init_states(task_id)
        self._init_idx = init_state_idx % max(1, len(self._init_states))
        bddl_path = f"{get_libero_path('bddl_files')}/{self._task.problem_folder}/{self._task.bddl_file}"

        self._cam_size = camera_size
        self._env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=camera_size,
            camera_widths=camera_size,
            camera_depths=True,
        )
        self._rgbd = NativeRgbdPerception()
        self._tags: dict[str, dict[str, Any]] = {}
        self._last_clusters: list[dict[str, Any]] = []
        self._last_obs: dict[str, Any] = {}
        self._gripper_cmd = -1.0  # -1 = open, +1 = closed in robosuite OSC_POSE
        self._profile = RobotProfile(
            name=f"libero_panda:{suite_name}:{self._task.name}",
            dof=7,
            table_z_m=0.82,
            arm_base_xyz=(-0.56, 0.0, 0.912),
            gripper_max_width_m=0.08,
            workspace_min_m=(-0.45, -0.45, 0.78),
            workspace_max_m=(0.45, 0.45, 1.35),
            cameras=("agentview", "robot0_eye_in_hand"),
            depth_source="robosuite_opengl_depth",
        )
        self.reset()

    @property
    def profile(self) -> RobotProfile:
        return self._profile

    @property
    def task_language(self) -> str:
        return str(self._task.language)

    def reset(self) -> dict[str, Any]:
        self._env.reset()
        self._last_obs = self._env.set_init_state(self._init_states[self._init_idx])
        self._gripper_cmd = -1.0
        self._tags.clear()
        return self.observe_world()

    def _ee_pos(self) -> np.ndarray:
        return np.asarray(self._last_obs["robot0_eef_pos"], dtype=np.float64)

    def capture_rgbd(self, camera: str = "agentview", width: int = 256, height: int = 256) -> RgbdFrame:
        cam_name = "agentview" if camera in ("overhead_cam", "agentview") else "robot0_eye_in_hand"
        rgb = np.flipud(np.asarray(self._last_obs[f"{cam_name}_image"], dtype=np.uint8))
        raw_depth = np.flipud(np.asarray(self._last_obs[f"{cam_name}_depth"], dtype=np.float32))

        sim = self._env.env.sim
        extent = float(sim.model.stat.extent)
        znear = float(sim.model.vis.map.znear) * extent
        zfar = float(sim.model.vis.map.zfar) * extent
        depth_m = _linearize_opengl_depth(raw_depth, znear, zfar)

        cam_id = sim.model.camera_name2id(cam_name)
        h, w = rgb.shape[:2]
        fovy = math.radians(float(sim.model.cam_fovy[cam_id]))
        fy = 0.5 * h / math.tan(0.5 * fovy)
        cpos = tuple(float(v) for v in sim.data.cam_xpos[cam_id])
        crot = tuple(float(v) for v in sim.data.cam_xmat[cam_id].reshape(9))
        return RgbdFrame(
            camera=cam_name,
            rgb=rgb,
            depth_m=depth_m,
            fx=fy,
            fy=fy,
            cx=0.5 * w,
            cy=0.5 * h,
            z_sign=-1.0,
            cam_pos=cpos,
            cam_rot=crot,
        )

    def observe_world(self) -> dict[str, Any]:
        frame = self.capture_rgbd("agentview", self._cam_size, self._cam_size)
        table_z, clusters = self._rgbd.extract_clusters(frame, self._profile, stride_px=2, voxel_size_m=0.015)
        self._last_clusters = clusters
        # Re-lock tagged labels to nearest live depth cluster automatically.
        for label, meta in self._tags.items():
            best = min(
                clusters,
                key=lambda c: float(np.linalg.norm(np.asarray(c["centroid"]) - np.asarray(meta["pos_world"]))),
                default=None,
            )
            if best is not None and float(np.linalg.norm(np.asarray(best["centroid"]) - np.asarray(meta["pos_world"]))) < 0.14:
                meta["pos_world"] = best["centroid"]
                meta["half_extents"] = best["half_extents"]
                meta["quat_world"] = best["quat_world"]
        return {
            "task": self.task_language,
            "table_z": round(table_z, 4),
            "telemetry": {
                "ee_pos": [round(float(v), 4) for v in self._ee_pos()],
                "gripper_closed": self._gripper_cmd > 0.0,
            },
            "objects": [{"label": k, **v} for k, v in self._tags.items()],
            "clusters": clusters,
            "success": self.check_success(),
        }

    def _move_cartesian(self, target_xyz: np.ndarray, *, max_steps: int = 80, tol_m: float = 0.015) -> bool:
        """Closed-loop OSC_POSE Cartesian transit with contact-stall detection."""
        ws_min = np.asarray(self._profile.workspace_min_m, dtype=np.float64)
        ws_max = np.asarray(self._profile.workspace_max_m, dtype=np.float64)
        if np.any(target_xyz < ws_min) or np.any(target_xyz > ws_max):
            return False
        for _ in range(max_steps):
            err = target_xyz - self._ee_pos()
            if float(np.linalg.norm(err)) <= tol_m:
                return True
            delta = np.clip(err * 5.0, -0.5, 0.5)
            action = np.array([delta[0], delta[1], delta[2], 0.0, 0.0, 0.0, self._gripper_cmd], dtype=np.float64)
            self._last_obs, _, _, _ = self._env.step(action)
        return float(np.linalg.norm(target_xyz - self._ee_pos())) <= tol_m * 2.5

    def _set_gripper(self, closed: bool, settle_steps: int = 12) -> None:
        self._gripper_cmd = 1.0 if closed else -1.0
        action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self._gripper_cmd], dtype=np.float64)
        for _ in range(settle_steps):
            self._last_obs, _, _, _ = self._env.step(action)

    def execute_skill(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "tag_object":
            cid = int(args["cluster_id"])
            cl = next((c for c in self._last_clusters if c["cluster_id"] == cid), None)
            if cl is None:
                return {"ok": False, "fault": {"kind": "InvalidTarget"}}
            self._tags[str(args["label"])] = {
                "pos_world": list(cl["centroid"]),
                "half_extents": list(cl["half_extents"]),
                "quat_world": list(cl["quat_world"]),
            }
            return {"ok": True, "tagged": args["label"], "pos_world": cl["centroid"]}

        if name == "pick":
            obj = self._tags.get(str(args["label"]))
            if obj is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            p = np.asarray(obj["pos_world"], dtype=np.float64)
            hover = p + np.array([0.0, 0.0, 0.14])
            self._set_gripper(False, 6)
            if not self._move_cartesian(hover) or not self._move_cartesian(p + np.array([0.0, 0.0, 0.01])):
                return {"ok": False, "fault": {"kind": "UnreachablePose"}}
            self._set_gripper(True, 14)
            self._move_cartesian(hover)
            return {"ok": True, "success": self.check_success()}

        if name == "place":
            dst = np.asarray(args["xyz"], dtype=np.float64)
            hover = dst + np.array([0.0, 0.0, 0.14])
            if not self._move_cartesian(hover) or not self._move_cartesian(dst + np.array([0.0, 0.0, 0.02])):
                return {"ok": False, "fault": {"kind": "UnreachablePose"}}
            self._set_gripper(False, 12)
            self._move_cartesian(hover)
            return {"ok": True, "success": self.check_success()}

        if name == "carry":
            r_pick = self.execute_skill("pick", {"label": args["label"]})
            if not r_pick.get("ok"):
                return r_pick
            if args.get("target_label") and args["target_label"] in self._tags:
                dst_obj = self._tags[args["target_label"]]
                dst_xyz = [
                    dst_obj["pos_world"][0],
                    dst_obj["pos_world"][1],
                    dst_obj["pos_world"][2] + dst_obj["half_extents"][2] + 0.04,
                ]
            else:
                dst_xyz = list(args["target_xyz"])
            return self.execute_skill("place", {"xyz": dst_xyz})

        if name == "press":
            obj = self._tags.get(str(args["label"]))
            if obj is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            p = np.asarray(obj["pos_world"], dtype=np.float64)
            self._set_gripper(True, 8)
            self._move_cartesian(p + np.array([0.0, 0.0, 0.10]))
            self._move_cartesian(p + np.array([0.0, 0.0, 0.005]))
            self._move_cartesian(p + np.array([0.0, 0.0, 0.10]))
            return {"ok": True, "success": self.check_success()}

        raise ValueError(f"Unsupported LIBERO adapter skill: {name!r}")

    def check_success(self) -> bool:
        return bool(self._env.check_success())

    def close(self) -> None:
        self._env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Fulcrum Platform Adapter on LIBERO")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--task-id", type=int, default=0)
    args = parser.parse_args()
    adapter = LiberoAdapter(suite_name=args.suite, task_id=args.task_id)
    try:
        world = adapter.observe_world()
        print(f"[LIBERO] task={world['task']!r} | clusters={len(world['clusters'])} | table_z={world['table_z']}")
    finally:
        adapter.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
