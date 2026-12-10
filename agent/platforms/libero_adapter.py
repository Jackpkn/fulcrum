"""Platform Adapter (`Omega_libero` + `kappa_libero`) porting Fulcrum's strategy, native C11/NEON
RGB-D perception (`libfulcrum_memory.dylib`), and verified composite skills directly onto the
public LIBERO benchmark (LIBERO-Long / LIBERO-Spatial / LIBERO-Object / LIBERO-Goal on Panda).

Zero ground-truth object peeking: extracts 3D clusters purely from calibrated `agentview` metric
depth via Fulcrum's native Rust/C11 perception engine and projects Set-of-Mark badges `[1], [2]...`
for any multimodal VLM. Evaluates strictly with LIBERO's official `env.check_success()`.
"""

from __future__ import annotations

import argparse
import base64
import io
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from agent.platforms.base import (
    NativeRgbdPerception,
    PlatformAdapter,
    RgbdFrame,
    RobotProfile,
)
from agent.platforms.rgbd_geometry import (
    build_ee_rot,
    draw_som_overlay,
    linearize_opengl_depth,
    so3_rot_error,
    unproject_pixel_3d,
    wrap_angle_rad,
)
from agent.scene_predicates import enrich_world_state
from agent.video_recorder import StreamingMp4Recorder, compose_side_by_side


def _patch_robosuite_mujoco3_compat() -> None:
    """Bridge robosuite 1.4.1's MuJoCo 3.1 bindings to MuJoCo >= 3.17 without mutating site-packages."""
    import mujoco
    from robosuite.utils import binding_utils  # type: ignore[import-not-found]

    hinge, slide = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)
    free, ball = int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_BALL)

    def _qpos_addr(self: Any, name: str) -> Any:
        jid = self.joint_name2id(name)
        jt = int(self.jnt_type[jid])
        adr = self.jnt_qposadr[jid]
        if jt == free:
            return (adr, adr + 7)
        if jt == ball:
            return (adr, adr + 4)
        assert jt in (hinge, slide), f"unexpected joint type {jt} for {name}"
        return adr

    def _qvel_addr(self: Any, name: str) -> Any:
        jid = self.joint_name2id(name)
        jt = int(self.jnt_type[jid])
        adr = self.jnt_dofadr[jid]
        if jt == free:
            return (adr, adr + 6)
        if jt == ball:
            return (adr, adr + 3)
        assert jt in (hinge, slide), f"unexpected joint type {jt} for {name}"
        return adr

    binding_utils.MjModel.get_joint_qpos_addr = _qpos_addr
    binding_utils.MjModel.get_joint_qvel_addr = _qvel_addr
    if not hasattr(binding_utils.MjData, "qM"):
        binding_utils.MjData.qM = property(lambda self: self._data)
        orig_full_m = mujoco.mj_fullM

        def _compat_mj_fullM(m: Any, a2: Any, a3: Any) -> None:
            if isinstance(a2, np.ndarray) and isinstance(a3, mujoco.MjData):
                orig_full_m(m, a3, a2)
            else:
                orig_full_m(m, a2, a3)

        mujoco.mj_fullM = _compat_mj_fullM


class LiberoAdapter(PlatformAdapter):
    """LIBERO-Long / LIBERO-100 single-arm Franka Panda Platform Adapter (`Omega_libero`)."""

    def __init__(
        self,
        suite_name: str = "libero_10",
        task_id: int = 0,
        init_state_idx: int = 0,
        camera_size: int = 384,
        record_path: str | Path | None = None,
        live_preview_path: str | Path | None = "/tmp/fulcrum_libero_live.jpg",
        record_stride: int = 1,
    ) -> None:
        try:
            from libero.libero import benchmark, get_libero_path  # type: ignore[import-not-found]
            from libero.libero.envs import OffScreenRenderEnv  # type: ignore[import-not-found]
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "LIBERO is not installed in this Python environment. Install robosuite, bddl, "
                "torch, matplotlib, future, gym, and LIBERO cleanly first."
            ) from exc

        _patch_robosuite_mujoco3_compat()
        bench_dict = benchmark.get_benchmark_dict()
        self._suite = bench_dict[suite_name]()
        self._task = self._suite.get_task(task_id)
        init_path = f"{get_libero_path('init_states')}/{self._task.problem_folder}/{self._task.init_states_file}"
        self._init_states = torch.load(init_path, weights_only=False)
        self._init_idx = init_state_idx % max(1, len(self._init_states))
        bddl_path = f"{get_libero_path('bddl_files')}/{self._task.problem_folder}/{self._task.bddl_file}"

        self._cam_size = camera_size
        self._env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=camera_size,
            camera_widths=camera_size,
            camera_depths=True,
        )
        # Disable per-step throwaway OpenGL camera renders during 20 Hz control ticks (~2x faster!);
        # `capture_rgbd()` renders exact RGB + metric depth on demand via `sim.render(..., depth=True)`.
        for obs_name, obs in getattr(self._env.env, "_observables", {}).items():
            if "image" in obs_name or "depth" in obs_name:
                obs.set_active(False)
                obs.set_enabled(False)
        self._rgbd = NativeRgbdPerception()
        self._tags: dict[str, dict[str, Any]] = {}
        self._last_clusters: list[dict[str, Any]] = []
        self._last_obs: dict[str, Any] = {}
        self._last_ov_frame: RgbdFrame | None = None
        self._gripper_cmd = -1.0  # -1 = open, +1 = closed in robosuite OSC_POSE
        self._table_z = 0.42
        self._total_steps = 0
        self._home_ee = np.zeros(3, dtype=np.float64)
        self._home_yaw = 0.0
        self._held_rim_offset_xy = np.zeros(2, dtype=np.float64)
        self._active_skill = "init"
        self._record_stride = max(1, int(record_stride))
        self._live_preview_path = Path(live_preview_path) if live_preview_path else None
        # LIBERO steps at 20 Hz; matching fps = 20 / stride guarantees true 1.0x real-time playback.
        rec_fps = max(1, round(20 / self._record_stride))
        self._recorder: StreamingMp4Recorder | None = (
            StreamingMp4Recorder(record_path, fps=rec_fps, live_preview_path=self._live_preview_path)
            if record_path
            else None
        )
        self._grip_site_id = self._env.env.sim.model.site_name2id("gripper0_grip_site")
        self._profile = RobotProfile(
            name=f"libero_panda:{suite_name}:{self._task.name}",
            dof=7,
            table_z_m=0.42,
            arm_base_xyz=(-0.56, 0.0, 0.42),
            gripper_max_width_m=0.08,
            workspace_min_m=(-0.40, -0.46, 0.36),
            workspace_max_m=(0.40, 0.46, 1.20),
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

    @property
    def total_steps(self) -> int:
        return self._total_steps

    def reset(self) -> dict[str, Any]:
        self._env.reset()
        self._last_obs = self._env.set_init_state(self._init_states[self._init_idx])
        # Step 20 zero-action settling steps so every object comes to rest flat on the table.
        zero = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
        for _ in range(20):
            self._last_obs, _, _, _ = self._env.step(zero)
        self._gripper_cmd = -1.0
        self._total_steps = 0
        self._tags.clear()
        self._held_rim_offset_xy = np.zeros(2, dtype=np.float64)

        # Derive workspace crop directly from initial EE pose (zero hardcoded table height:
        # adapts automatically to living room 0.42m, study 0.74m, and kitchen 0.90m tables!).
        ee = self._ee_pos()
        self._home_ee = ee.copy()
        self._home_yaw = self._ee_yaw()
        self._profile = RobotProfile(
            name=self._profile.name,
            dof=7,
            table_z_m=float(ee[2] - 0.30),
            arm_base_xyz=(float(ee[0] - 0.52), float(ee[1]), float(ee[2] - 0.30)),
            gripper_max_width_m=0.08,
            workspace_min_m=(float(ee[0] - 0.32), float(ee[1] - 0.45), float(ee[2] - 0.36)),
            workspace_max_m=(float(ee[0] + 0.42), float(ee[1] + 0.45), float(ee[2] - 0.03)),
            cameras=("agentview", "robot0_eye_in_hand"),
            depth_source="robosuite_opengl_depth",
        )
        obs = self.observe_world()
        self._record_current_frame(force=True)
        return obs

    def _ee_pos(self) -> np.ndarray:
        return np.asarray(self._last_obs["robot0_eef_pos"], dtype=np.float64)

    def _ee_rot(self) -> np.ndarray:
        return np.asarray(self._env.env.sim.data.site_xmat[self._grip_site_id], dtype=np.float64).reshape(3, 3)

    def _ee_yaw(self) -> float:
        rot = self._ee_rot()
        return math.atan2(float(rot[1, 0]), float(rot[0, 0]))

    def _render_rgb_only(self, cam_name: str, size: int = 384) -> np.ndarray:
        raw = self._env.env.sim.render(width=size, height=size, camera_name=cam_name, depth=False)
        return np.flipud(np.asarray(raw, dtype=np.uint8)).copy()

    def _record_current_frame(self, *, force: bool = False, repeat: int = 1) -> None:
        if self._recorder is None and self._live_preview_path is None:
            return
        if not force and (self._total_steps % self._record_stride) != 0:
            return
        ov = self._render_rgb_only("agentview", self._cam_size)
        wr = self._render_rgb_only("robot0_eye_in_hand", self._cam_size)
        frame = compose_side_by_side(ov, wr)
        ok = self.check_success()
        title = f"LIBERO-Long | {self.task_language}"
        ee = self._ee_pos()
        sim_s = self._total_steps / 20.0
        sub = f"t={sim_s:5.1f}s (1x) | step={self._total_steps} | skill={self._active_skill} | ee=[{ee[0]:+.3f},{ee[1]:+.3f},{ee[2]:+.3f}]"
        badge = "PASS" if ok else "LIVE"
        badge_ok = True if ok else None
        if self._recorder is not None:
            for _ in range(max(1, repeat)):
                self._recorder.write_frame(frame, title=title, subtitle=sub, badge=badge, badge_ok=badge_ok)
        elif self._live_preview_path is not None:
            from agent.video_recorder import stamp_hud
            import os

            stamped = stamp_hud(frame, title=title, subtitle=sub, badge=badge, badge_ok=badge_ok)
            tmp = self._live_preview_path.with_suffix(".tmp.jpg")
            Image.fromarray(stamped).save(tmp, format="JPEG", quality=88)
            os.replace(tmp, self._live_preview_path)

    def _step_env(self, action: np.ndarray) -> None:
        self._last_obs, _, _, _ = self._env.step(action)
        self._total_steps += 1
        self._record_current_frame()

    def save_video(self) -> dict[str, Any]:
        if self._recorder is None:
            return {"recording": False}
        self._record_current_frame(force=True, repeat=12 if self.check_success() else 4)
        info = self._recorder.close()
        self._recorder = None
        return info

    def capture_rgbd(self, camera: str = "agentview", width: int = 384, height: int = 384) -> RgbdFrame:
        cam_name = "agentview" if camera in ("overhead_cam", "agentview") else "robot0_eye_in_hand"
        sim = self._env.env.sim
        w = int(width or self._cam_size)
        h = int(height or self._cam_size)
        rgb_raw, depth_raw = sim.render(width=w, height=h, camera_name=cam_name, depth=True)
        rgb = np.flipud(np.asarray(rgb_raw, dtype=np.uint8)).copy()
        raw_depth = np.flipud(np.asarray(depth_raw, dtype=np.float32))

        extent = float(sim.model.stat.extent)
        znear = float(sim.model.vis.map.znear) * extent
        zfar = float(sim.model.vis.map.zfar) * extent
        depth_m = linearize_opengl_depth(raw_depth, znear, zfar)

        cam_id = sim.model.camera_name2id(cam_name)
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
        self._last_ov_frame = frame
        table_z, clusters = self._rgbd.extract_clusters(
            frame,
            self._profile,
            stride_px=2,
            voxel_size_m=0.007,
        )
        self._table_z = table_z
        self._last_clusters = clusters

        # Re-lock tagged labels to nearest live depth cluster automatically.
        for label, meta in self._tags.items():
            best = min(
                clusters,
                key=lambda c: float(np.linalg.norm(np.asarray(c["centroid"]) - np.asarray(meta["pos_world"]))),
                default=None,
            )
            if best is not None and float(np.linalg.norm(np.asarray(best["centroid"]) - np.asarray(meta["pos_world"]))) < 0.10:
                meta["pos_world"] = list(best["centroid"])
                meta["half_extents"] = list(best["half_extents"])
                meta["quat_world"] = list(best["quat_world"])

        return enrich_world_state(
            {
                "task": self.task_language,
                "table_z": round(table_z, 4),
                "total_steps": self._total_steps,
                "telemetry": {
                    "ee_pos": [round(float(v), 4) for v in self._ee_pos()],
                    "ee_yaw_rad": round(self._ee_yaw(), 4),
                    "gripper_closed": self._gripper_cmd > 0.0,
                },
                "objects": [{"label": k, **v} for k, v in self._tags.items()],
                "clusters": clusters,
                "success": self.check_success(),
            }
        )

    def query_pixels_3d(self, points_uv: list[list[float]]) -> list[dict[str, Any]]:
        """Unproject arbitrary `agentview` pixels `(u, v)` into world 3D `[x, y, z]` via metric depth."""
        frame = self._last_ov_frame or self.capture_rgbd("agentview", self._cam_size, self._cam_size)
        out: list[dict[str, Any]] = []
        for pt in points_uv:
            res = unproject_pixel_3d(frame, float(pt[0]), float(pt[1]))
            out.append(res if res is not None else {"pixel_uv": [pt[0], pt[1]], "error": "invalid_depth"})
        return out

    def render_som_views_b64(self) -> tuple[str, str, list[dict[str, Any]]]:
        """Render clean offset Set-of-Mark `agentview` + `robot0_eye_in_hand` PNGs for any VLM."""
        ov = self.capture_rgbd("agentview", self._cam_size, self._cam_size)
        self._last_ov_frame = ov
        wr = self.capture_rgbd("robot0_eye_in_hand", self._cam_size, self._cam_size)
        img, projected = draw_som_overlay(ov, self._last_clusters, self._tags, draw_ruler=True)

        buf_ov = io.BytesIO()
        img.save(buf_ov, format="PNG")
        buf_wr = io.BytesIO()
        Image.fromarray(wr.rgb).save(buf_wr, format="PNG")
        return (
            base64.b64encode(buf_ov.getvalue()).decode("ascii"),
            base64.b64encode(buf_wr.getvalue()).decode("ascii"),
            projected,
        )

    def _move_cartesian(
        self,
        target_xyz: np.ndarray,
        *,
        target_yaw_rad: float | None = None,
        target_tilt_deg: float | None = None,
        target_tilt_dir_rad: float = 0.0,
        max_steps: int = 75,
        tol_m: float = 0.012,
        stop_on_stall: bool = False,
    ) -> bool:
        """Closed-loop OSC_POSE Cartesian + full SO(3) wrist-yaw & tilt transit with stall reflex."""
        ws_min = np.asarray(self._profile.workspace_min_m, dtype=np.float64) - np.array([0.10, 0.10, 0.06])
        ws_max = np.asarray(self._profile.workspace_max_m, dtype=np.float64) + np.array([0.12, 0.12, 0.40])
        if np.any(target_xyz < ws_min) or np.any(target_xyz > ws_max):
            return False

        r_des: np.ndarray | None = None
        if target_tilt_deg is not None:
            use_yaw = target_yaw_rad if target_yaw_rad is not None else self._ee_yaw()
            r_des = build_ee_rot(use_yaw, float(target_tilt_deg), float(target_tilt_dir_rad))

        prev_pos = self._ee_pos()
        stall_cnt = 0
        for _ in range(max_steps):
            cur = self._ee_pos()
            err = target_xyz - cur
            pos_err = float(np.linalg.norm(err))
            if r_des is not None:
                rot_vec = so3_rot_error(r_des, self._ee_rot())
                rot_err = float(np.linalg.norm(rot_vec))
                drot = np.clip(rot_vec * 2.2, -0.65, 0.65)
            elif target_yaw_rad is not None:
                yaw_err = wrap_angle_rad(target_yaw_rad - self._ee_yaw())
                rot_err = abs(yaw_err)
                drot = np.array([0.0, 0.0, float(np.clip(yaw_err * 2.4, -0.65, 0.65))], dtype=np.float64)
            else:
                rot_err = 0.0
                drot = np.zeros(3, dtype=np.float64)

            if pos_err <= tol_m and rot_err <= 0.12:
                return True
            if stop_on_stall and float(np.linalg.norm(cur - prev_pos)) < 0.0007 and rot_err <= 0.28:
                stall_cnt += 1
                if stall_cnt >= 6:
                    return True
            else:
                stall_cnt = 0
            prev_pos = cur
            delta = np.clip(err * 11.0, -0.95, 0.95)
            action = np.array([delta[0], delta[1], delta[2], drot[0], drot[1], drot[2], self._gripper_cmd], dtype=np.float64)
            self._step_env(action)
        return float(np.linalg.norm(target_xyz - self._ee_pos())) <= tol_m * 2.8

    def _set_gripper(self, closed: bool, settle_steps: int = 16) -> None:
        self._gripper_cmd = 1.0 if closed else -1.0
        action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self._gripper_cmd], dtype=np.float64)
        for _ in range(settle_steps):
            self._step_env(action)

    def _view_ray_xy(self, pt_xyz: np.ndarray) -> np.ndarray:
        """Unit horizontal vector from `agentview` camera toward `pt_xyz` (for single-view depth thickness compensation)."""
        sim = self._env.env.sim
        cid = sim.model.camera_name2id("agentview")
        cpos = np.asarray(sim.data.cam_xpos[cid], dtype=np.float64)
        d = pt_xyz[:2] - cpos[:2]
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-6 else np.array([-1.0, 0.0], dtype=np.float64)

    def _resolve_yaw(self, yaw_arg: Any, obj: dict[str, Any] | None = None) -> float | None:
        if yaw_arg is None:
            return None
        if isinstance(yaw_arg, str) and yaw_arg.lower() == "auto" and obj is not None:
            qw, _, _, qz = [float(v) for v in obj.get("quat_world", [1.0, 0.0, 0.0, 0.0])]
            major_yaw = 2.0 * math.atan2(qz, qw)
            # Align jaw opening along minor axis so parallel fingers straddle the narrow dimension.
            return wrap_angle_rad(major_yaw + 0.5 * math.pi)
        return float(yaw_arg)

    def _resolve_point(self, args: dict[str, Any], label_key: str = "label") -> tuple[np.ndarray, dict[str, Any] | None] | None:
        if args.get("start_xyz") is not None:
            return np.asarray(args["start_xyz"], dtype=np.float64).copy(), None
        lbl = args.get(label_key)
        if lbl is None:
            return None
        obj = self._tags.get(str(lbl))
        if obj is None:
            return None
        p = np.asarray(obj["pos_world"], dtype=np.float64).copy()
        if args.get("offset_xyz") is not None:
            p += np.asarray(args["offset_xyz"], dtype=np.float64)
        return p, obj

    def execute_skill(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self._active_skill = name
        if name == "tag_object":
            cid = int(args["cluster_id"])
            cl = next((c for c in self._last_clusters if c["cluster_id"] == cid), None)
            if cl is None:
                return {"ok": False, "fault": {"kind": "InvalidTarget"}}
            self._tags[str(args["label"])] = {
                "pos_world": list(cl["centroid"]),
                "half_extents": list(cl["half_extents"]),
                "quat_world": list(cl["quat_world"]),
                "is_container": bool(args.get("is_container", False)),
            }
            return {"ok": True, "tagged": args["label"], "pos_world": cl["centroid"]}

        if name == "pick":
            resolved = self._resolve_point(args, "label")
            if resolved is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            p, obj = resolved
            he = obj["half_extents"] if obj is not None else [0.03, 0.03, 0.03]
            hz = float(he[2])
            min_w = 2.0 * min(float(he[0]), float(he[1]))
            rim_req = str(args.get("grasp_mode", "")).lower() == "rim"
            use_rim = rim_req or (
                obj is not None
                and args.get("start_xyz") is None
                and bool(obj.get("is_container", False))
                and min_w > self._profile.gripper_max_width_m
            )
            if obj is not None and args.get("start_xyz") is None and not use_rim:
                # Opaque solid objects only expose their camera-facing surface; open bowls/containers
                # expose both front rim and back inner wall, so their depth centroid is already centered.
                ray = self._view_ray_xy(p)
                comp = float(args.get("depth_comp_m", min(0.015, 0.30 * min(float(he[0]), float(he[1])))))
                p[:2] += ray * comp
            self._held_rim_offset_xy = np.zeros(2, dtype=np.float64)
            yaw = self._resolve_yaw(args.get("yaw_rad"), obj)
            if use_rim:
                # Grasp the wall of a wide bowl/tray (`p_rim = center + 0.80*radius * u`)
                # and store lever-arm offset so `place` centers the object automatically.
                rim_dir_raw = args.get("rim_dir_xy")
                if rim_dir_raw is not None:
                    u = np.asarray(rim_dir_raw[:2], dtype=np.float64)
                else:
                    # Default to the left/robot-facing free side (`-y`).
                    u = np.array([0.0, -1.0], dtype=np.float64)
                un = float(np.linalg.norm(u))
                u = u / un if un > 1e-6 else np.array([0.0, -1.0], dtype=np.float64)
                rad = max(0.016, 0.88 * min(float(he[0]), float(he[1])))
                rim_shift = u * rad
                p[:2] += rim_shift
                self._held_rim_offset_xy = rim_shift.copy()
                if yaw is None:
                    # Panda parallel jaw opens along `[cos(yaw), sin(yaw)]` in world XY.
                    # Align jaw opening radially along `u` (one finger inside, one outside),
                    # choosing the 180-deg-equivalent angle closest to `self._home_yaw`.
                    raw_yaw = wrap_angle_rad(math.atan2(float(u[1]), float(u[0])))
                    alt_yaw = wrap_angle_rad(raw_yaw + math.pi)
                    d_raw = abs(wrap_angle_rad(raw_yaw - self._home_yaw))
                    d_alt = abs(wrap_angle_rad(alt_yaw - self._home_yaw))
                    yaw = raw_yaw if d_raw <= d_alt else alt_yaw
            tilt_deg = float(args["tilt_deg"]) if args.get("tilt_deg") is not None else None
            tilt_dir = float(args.get("tilt_dir_rad", 0.0))
            hover_z = max(p[2] + hz + 0.16, self._table_z + 0.24)
            grasp_z = (
                max(self._table_z + 0.018, p[2] + hz - 0.016 + float(args.get("grasp_z_offset", 0.0)))
                if use_rim
                else max(self._table_z + 0.014, p[2] + min(0.012, hz * 0.15) + float(args.get("grasp_z_offset", 0.0)))
            )
            self._set_gripper(False, 8)
            if not self._move_cartesian(
                np.array([p[0], p[1], hover_z]),
                target_yaw_rad=yaw,
                target_tilt_deg=tilt_deg,
                target_tilt_dir_rad=tilt_dir,
            ):
                return {"ok": False, "fault": {"kind": "UnreachablePose"}}
            if not self._move_cartesian(
                np.array([p[0], p[1], grasp_z]),
                target_yaw_rad=yaw,
                target_tilt_deg=tilt_deg,
                target_tilt_dir_rad=tilt_dir,
                stop_on_stall=True,
            ):
                return {"ok": False, "fault": {"kind": "UnreachablePose"}}
            self._set_gripper(True, 18)
            self._move_cartesian(
                np.array([p[0], p[1], hover_z + 0.06]),
                target_yaw_rad=yaw,
                target_tilt_deg=tilt_deg,
                target_tilt_dir_rad=tilt_dir,
            )
            self._record_current_frame(force=True)
            return {
                "ok": True,
                "grasp_mode": "rim" if use_rim else "center",
                "success": self.check_success(),
                "steps": self._total_steps,
            }

        if name == "place":
            dst = np.asarray(args["xyz"], dtype=np.float64).copy()
            # Compensate rim-grasp lever arm automatically so object center lands on `dst`.
            dst[:2] += self._held_rim_offset_xy
            yaw = self._resolve_yaw(args.get("yaw_rad"))
            tilt_deg = float(args["tilt_deg"]) if args.get("tilt_deg") is not None else None
            tilt_dir = float(args.get("tilt_dir_rad", 0.0))
            approach_dir = args.get("approach_dir")
            if approach_dir is not None:
                ad = np.asarray(approach_dir, dtype=np.float64)
                an = float(np.linalg.norm(ad))
                ad = ad / an if an > 1e-6 else np.array([0.0, 0.0, -1.0])
                retract_m = float(args.get("retract_m", 0.18))
                entry = dst - ad * retract_m
                high_entry = np.array([entry[0], entry[1], max(entry[2] + 0.14, self._table_z + 0.26)])
                if not self._move_cartesian(
                    high_entry, target_yaw_rad=yaw, target_tilt_deg=tilt_deg, target_tilt_dir_rad=tilt_dir
                ):
                    return {"ok": False, "fault": {"kind": "UnreachablePose"}}
                if not self._move_cartesian(
                    entry, target_yaw_rad=yaw, target_tilt_deg=tilt_deg, target_tilt_dir_rad=tilt_dir, stop_on_stall=True
                ):
                    return {"ok": False, "fault": {"kind": "UnreachablePose"}}
                self._move_cartesian(
                    dst,
                    target_yaw_rad=yaw,
                    target_tilt_deg=tilt_deg,
                    target_tilt_dir_rad=tilt_dir,
                    max_steps=90,
                    stop_on_stall=True,
                )
                self._set_gripper(False, 14)
                self._held_rim_offset_xy = np.zeros(2, dtype=np.float64)
                self._move_cartesian(
                    entry, target_yaw_rad=yaw, target_tilt_deg=tilt_deg, target_tilt_dir_rad=tilt_dir, max_steps=80
                )
                self._move_cartesian(high_entry, target_yaw_rad=self._home_yaw, target_tilt_deg=0.0)
                self._move_cartesian(self._home_ee, target_yaw_rad=self._home_yaw, target_tilt_deg=0.0)
            else:
                hover_z = max(dst[2] + 0.16, self._table_z + 0.28)
                if not self._move_cartesian(
                    np.array([dst[0], dst[1], hover_z]),
                    target_yaw_rad=yaw,
                    target_tilt_deg=tilt_deg,
                    target_tilt_dir_rad=tilt_dir,
                ):
                    return {"ok": False, "fault": {"kind": "UnreachablePose"}}
                self._move_cartesian(
                    np.array([dst[0], dst[1], max(self._table_z + 0.025, dst[2])]),
                    target_yaw_rad=yaw,
                    target_tilt_deg=tilt_deg,
                    target_tilt_dir_rad=tilt_dir,
                    stop_on_stall=True,
                )
                self._set_gripper(False, 14)
                self._held_rim_offset_xy = np.zeros(2, dtype=np.float64)
                self._move_cartesian(
                    np.array([dst[0], dst[1], hover_z]), target_yaw_rad=self._home_yaw, target_tilt_deg=0.0
                )
                self._move_cartesian(self._home_ee, target_yaw_rad=self._home_yaw, target_tilt_deg=0.0)
            self._record_current_frame(force=True)
            return {"ok": True, "success": self.check_success(), "steps": self._total_steps}

        if name in ("carry", "insert"):
            src_label = args.get("label") or args.get("source_label")
            dst_label = args.get("target_label") or args.get("receptacle_label")
            if src_label is not None and str(src_label) not in self._tags and args.get("start_xyz") is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            if dst_label and dst_label in self._tags:
                dst_obj = self._tags[str(dst_label)]
                dp = np.asarray(dst_obj["pos_world"], dtype=np.float64).copy()
                dhe = dst_obj["half_extents"]
                if dst_obj.get("is_container") or min(float(dhe[0]), float(dhe[1])) > 0.055:
                    ray = self._view_ray_xy(dp)
                    dp[:2] += ray * min(0.015, 0.18 * min(float(dhe[0]), float(dhe[1])))
                drop_z = float(dp[2]) + float(dhe[2]) + (0.045 if name == "insert" or dst_obj.get("is_container") else 0.030)
                dst_xyz = [float(dp[0]), float(dp[1]), drop_z]
            elif args.get("target_xyz") is not None:
                dst_xyz = [float(v) for v in args["target_xyz"]]
            else:
                return {"ok": False, "fault": {"kind": "InvalidTarget"}}

            pick_args: dict[str, Any] = {
                "yaw_rad": args.get("pick_yaw_rad", args.get("yaw_rad")),
                "grasp_z_offset": args.get("grasp_z_offset", 0.0),
            }
            for k in ("grasp_mode", "rim_dir_xy", "tilt_deg", "tilt_dir_rad", "start_xyz", "depth_comp_m"):
                if args.get(k) is not None:
                    pick_args[k] = args[k]
            if src_label is not None:
                pick_args["label"] = str(src_label)

            r_pick = self.execute_skill("pick", pick_args)
            if not r_pick.get("ok"):
                return r_pick
            place_args: dict[str, Any] = {
                "xyz": dst_xyz,
                "yaw_rad": args.get("place_yaw_rad", args.get("yaw_rad")),
            }
            for k in ("approach_dir", "retract_m", "tilt_deg", "tilt_dir_rad"):
                if args.get(k) is not None:
                    place_args[k] = args[k]
            res = self.execute_skill("place", place_args)
            if res.get("ok") and src_label is not None and str(src_label) in self._tags:
                self._tags[str(src_label)]["pos_world"] = [
                    float(dst_xyz[0]),
                    float(dst_xyz[1]),
                    float(self._tags[str(src_label)]["pos_world"][2]),
                ]
            return res

        if name == "push":
            resolved = self._resolve_point(args, "label")
            if resolved is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            p, obj = resolved
            t = np.asarray(args["target_xyz"], dtype=np.float64)
            d = t - p
            dn = float(np.linalg.norm(d))
            if dn < 0.005:
                return {"ok": True, "success": self.check_success(), "steps": self._total_steps}
            u = d / dn
            behind_m = float(args.get("behind_m", 0.06 if obj is not None else 0.04))
            z_lift = float(args.get("approach_lift_m", 0.14))
            behind = p - u * behind_m
            behind[2] = max(self._table_z + 0.015, behind[2])
            end = t.copy()
            end[2] = max(self._table_z + 0.015, end[2])
            yaw = self._resolve_yaw(args.get("yaw_rad"), obj)
            self._set_gripper(bool(args.get("gripper_closed", True)), 8)
            self._move_cartesian(np.array([behind[0], behind[1], behind[2] + z_lift]), target_yaw_rad=yaw)
            self._move_cartesian(behind, target_yaw_rad=yaw, stop_on_stall=True)
            self._move_cartesian(end, target_yaw_rad=yaw, max_steps=95, stop_on_stall=True)
            self._move_cartesian(np.array([end[0], end[1], end[2] + z_lift]), target_yaw_rad=self._home_yaw)
            self._move_cartesian(self._home_ee, target_yaw_rad=self._home_yaw)
            if obj is not None:
                obj["pos_world"] = [float(t[0]), float(t[1]), float(obj["pos_world"][2])]
            self._record_current_frame(force=True)
            return {"ok": True, "success": self.check_success(), "steps": self._total_steps}

        if name == "press":
            resolved = self._resolve_point(args, "label")
            if resolved is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            p, _ = resolved
            ax_raw = np.asarray(args.get("axis", [0.0, 0.0, -1.0]), dtype=np.float64)
            an = float(np.linalg.norm(ax_raw))
            ax = ax_raw / an if an > 1e-6 else np.array([0.0, 0.0, -1.0])
            depth_m = float(args.get("depth_m", 0.02))
            self._set_gripper(True, 8)
            self._move_cartesian(p - ax * 0.12)
            self._move_cartesian(p + ax * depth_m, stop_on_stall=True)
            self._move_cartesian(p - ax * 0.14)
            self._move_cartesian(self._home_ee, target_yaw_rad=self._home_yaw)
            self._record_current_frame(force=True)
            return {"ok": True, "success": self.check_success(), "steps": self._total_steps}

        if name == "twist":
            resolved = self._resolve_point(args, "label")
            if resolved is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            p, obj = resolved
            angle_rad = float(args.get("angle_rad", 1.57))
            start_yaw = self._resolve_yaw(args.get("yaw_rad"), obj)
            if start_yaw is None:
                start_yaw = self._ee_yaw()
            self._set_gripper(False, 8)
            self._move_cartesian(np.array([p[0], p[1], p[2] + 0.14]), target_yaw_rad=start_yaw)
            self._move_cartesian(p, target_yaw_rad=start_yaw, stop_on_stall=True)
            self._set_gripper(True, 16)
            # Rotate smoothly in increments so large angles (>90 deg) never wrap backward.
            n_seg = max(2, int(math.ceil(abs(angle_rad) / 0.6)))
            for k in range(1, n_seg + 1):
                seg_yaw = wrap_angle_rad(start_yaw + angle_rad * (k / n_seg))
                self._move_cartesian(p, target_yaw_rad=seg_yaw, max_steps=35)
            self._set_gripper(False, 10)
            self._move_cartesian(np.array([p[0], p[1], p[2] + 0.16]), target_yaw_rad=self._home_yaw)
            self._move_cartesian(self._home_ee, target_yaw_rad=self._home_yaw)
            self._record_current_frame(force=True)
            return {"ok": True, "success": self.check_success(), "steps": self._total_steps}

        if name == "pull_articulated":
            resolved = self._resolve_point(args, "handle_label")
            if resolved is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            p, obj = resolved
            ax_raw = np.asarray(args.get("pull_axis_hint", [-1.0, 0.0, 0.0]), dtype=np.float64)
            an = float(np.linalg.norm(ax_raw))
            ax = ax_raw / an if an > 1e-6 else np.array([-1.0, 0.0, 0.0])
            dist = float(args.get("distance_m", 0.14))
            yaw = self._resolve_yaw(args.get("yaw_rad"), obj)
            self._set_gripper(False, 8)
            if args.get("approach_dir") is not None:
                ad = np.asarray(args["approach_dir"], dtype=np.float64)
                ad = ad / max(float(np.linalg.norm(ad)), 1e-6)
                pre = p - ad * 0.12
                self._move_cartesian(np.array([pre[0], pre[1], max(pre[2] + 0.12, self._table_z + 0.24)]), target_yaw_rad=yaw)
                self._move_cartesian(pre, target_yaw_rad=yaw)
            else:
                self._move_cartesian(np.array([p[0], p[1], p[2] + 0.14]), target_yaw_rad=yaw)
            self._move_cartesian(p, target_yaw_rad=yaw, stop_on_stall=True)
            self._set_gripper(True, 18)
            self._move_cartesian(p + ax * dist, target_yaw_rad=yaw, max_steps=95, stop_on_stall=True)
            self._set_gripper(False, 12)
            self._move_cartesian(self._ee_pos() + np.array([0.0, 0.0, 0.14]), target_yaw_rad=self._home_yaw)
            self._move_cartesian(self._home_ee, target_yaw_rad=self._home_yaw)
            self._record_current_frame(force=True)
            return {"ok": True, "success": self.check_success(), "steps": self._total_steps}

        raise ValueError(f"Unsupported LIBERO adapter skill: {name!r}")

    def check_success(self) -> bool:
        return bool(self._env.check_success())

    def close(self) -> None:
        self.save_video()
        self._env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect Fulcrum Platform Adapter on LIBERO")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--save-som", default="/tmp/libero_som.png")
    args = parser.parse_args()
    adapter = LiberoAdapter(suite_name=args.suite, task_id=args.task_id)
    try:
        world = adapter.observe_world()
        ov_b64, _, proj = adapter.render_som_views_b64()
        if args.save_som:
            with open(args.save_som, "wb") as fh:
                fh.write(base64.b64decode(ov_b64))
        print(
            f"[LIBERO] task={world['task']!r} | table_z={world['table_z']} | "
            f"clusters={len(world['clusters'])} | som={args.save_som}"
        )
        for c in proj:
            print(f"  [{c['cluster_id']}] uv={c['pixel_uv']} c={c['centroid']} he={c['half_extents']}")
    finally:
        adapter.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
