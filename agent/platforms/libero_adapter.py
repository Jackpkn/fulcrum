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
import contextlib
import io
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

from agent.episodic_memory import EpisodicMemoryGraph
from agent.platforms.affordance_grasps import (
    compute_held_plate_hover_correction_xy,
    is_rolling_spheroid,
    select_curved_spine_grasp,
    select_plate_scoop_pose,
)
from agent.platforms.arm_collision import (
    check_swept_wrist_clearance,
    compute_visual_sig_py,
    extract_mujoco_arm_capsules,
)
from agent.platforms.base import (
    NativeRgbdPerception,
    PlatformAdapter,
    RgbdFrame,
    RobotProfile,
)
from agent.platforms.planner_bridge import (
    diagnose_nearest_blocker,
    find_clear_parking_xyz,
    plan_clear_transit_waypoints,
)
from agent.platforms.rgbd_geometry import (
    build_ee_rot,
    draw_som_overlay,
    linearize_opengl_depth,
    so3_rot_error,
    unproject_pixel_3d,
    wrap_angle_rad,
)
from agent.platforms.wrist_servo import (
    compute_wrist_servo_xy_correction,
    spiral_insertion_offsets,
)
from agent.scene_predicates import enrich_world_state
from agent.video_recorder import StreamingMp4Recorder, compose_side_by_side


def _bridge_gymnasium_for_libero() -> None:
    """Expose maintained `gymnasium` as `gym` before importing LIBERO's `venv.py`."""
    import gymnasium

    sys.modules.setdefault("gym", gymnasium)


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
        live_preview_path: str | Path | None = None,
        record_stride: int = 1,
        fuse_wrist_depth: bool = True,
        wrist_servo: bool = True,
    ) -> None:
        try:
            _bridge_gymnasium_for_libero()
            from libero.libero import benchmark, get_libero_path  # type: ignore[import-not-found]
            from libero.libero.envs import OffScreenRenderEnv  # type: ignore[import-not-found]
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "LIBERO is not installed in this Python environment. Install robosuite, bddl, "
                "torch, matplotlib, future, gymnasium, and LIBERO cleanly first."
            ) from exc

        _patch_robosuite_mujoco3_compat()
        bench_dict = benchmark.get_benchmark_dict()
        with contextlib.redirect_stdout(io.StringIO()):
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
        self._episodic = EpisodicMemoryGraph()
        self._fuse_wrist_depth = bool(fuse_wrist_depth)
        self._wrist_servo = bool(wrist_servo)
        self._tags: dict[str, dict[str, Any]] = {}
        self._last_clusters: list[dict[str, Any]] = []
        self._last_obs: dict[str, Any] = {}
        self._last_ov_frame: RgbdFrame | None = None
        self._gripper_cmd = -1.0  # -1 = open, +1 = closed in robosuite OSC_POSE
        self._table_z = float("nan")
        self._total_steps = 0
        self._env_done = False
        self._home_ee = np.zeros(3, dtype=np.float64)
        self._home_yaw = 0.0
        self._held_rim_offset_xy = np.zeros(2, dtype=np.float64)
        self._held_label: str | None = None
        self._held_plate_scoop: tuple[float, float, float, np.ndarray] | None = None
        self._held_rolling = False
        self._active_skill = "init"
        self._record_stride = max(1, int(record_stride))
        self._record_cam_size = min(256, int(camera_size))
        self._last_preview_write_t = 0.0
        self._live_preview_path = Path(live_preview_path) if live_preview_path else None
        # LIBERO steps at 20 Hz; matching fps = 20 / stride guarantees true 1.0x real-time playback.
        rec_fps = max(1, round(20 / self._record_stride))
        self._recorder: StreamingMp4Recorder | None = (
            StreamingMp4Recorder(record_path, fps=rec_fps, live_preview_path=self._live_preview_path)
            if record_path
            else None
        )
        self._grip_site_id = self._env.env.sim.model.site_name2id("gripper0_grip_site")
        if self._grip_site_id < 0:
            raise RuntimeError("Missing 'gripper0_grip_site' in LIBERO MuJoCo model")
        self._finger_qpos_adrs: list[int] = []
        self._profile: RobotProfile | None = None
        self.reset()

    @property
    def profile(self) -> RobotProfile:
        if self._profile is None:
            raise RuntimeError("LiberoAdapter profile not initialized; call reset() first.")
        return self._profile

    def _discover_robot_profile(self, suite_name: str) -> RobotProfile:
        """Read exact DOF, base pose, kinematic reach, cameras, and finger limits from `sim.model`."""
        import mujoco

        sim = self._env.env.sim
        m = sim.model
        d = sim.data

        dof = len(self._env.env.robots[0].robot_joints)
        if dof <= 0:
            raise RuntimeError("LIBERO robot reported invalid DOF <= 0")

        self._finger_qpos_adrs = []
        jaw_max = 0.0
        for jid in range(m.njnt):
            if int(m.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_SLIDE):
                jname = m.joint_id2name(jid) or ""
                if "finger" in jname.lower():
                    adr = int(m.jnt_qposadr[jid])
                    self._finger_qpos_adrs.append(adr)
                    jaw_max += abs(float(m.jnt_range[jid, 1] - m.jnt_range[jid, 0]))
        if not self._finger_qpos_adrs or jaw_max <= 1e-4:
            raise RuntimeError("Could not discover sliding gripper finger joints from LIBERO model")

        ee_body = int(m.site_bodyid[self._grip_site_id])
        chain: list[int] = []
        cur = ee_body
        while cur > 0:
            chain.append(cur)
            cur = int(m.body_parentid[cur])
        chain.reverse()
        if not chain:
            raise RuntimeError("Could not trace kinematic arm chain from gripper0_grip_site")

        base_pos = tuple(float(v) for v in d.xpos[chain[0]])
        start_i = 1 if len(chain) >= 3 else 0
        reach = sum(
            float(np.linalg.norm(d.xpos[chain[i + 1]] - d.xpos[chain[i]]))
            for i in range(start_i, len(chain) - 1)
        ) + float(np.linalg.norm(d.site_xpos[self._grip_site_id] - d.xpos[chain[-1]]))
        if reach <= 0.10:
            raise RuntimeError(f"Invalid kinematic reach {reach:.4f}m discovered from LIBERO model")

        cams = tuple(
            cname
            for cname in ("agentview", "robot0_eye_in_hand")
            if m.camera_name2id(cname) >= 0
        )
        if len(cams) < 2:
            raise RuntimeError(f"Expected agentview and robot0_eye_in_hand cameras, found {cams}")

        ee = self._ee_pos()
        return RobotProfile(
            name=f"libero_panda:{suite_name}:{self._task.name}",
            dof=dof,
            table_z_m=float(base_pos[2]),
            arm_base_xyz=base_pos,
            gripper_max_width_m=jaw_max,
            workspace_min_m=(
                float(base_pos[0] + 0.18 * reach),
                float(base_pos[1] - 0.52 * reach),
                float(base_pos[2] - 0.12),
            ),
            workspace_max_m=(
                float(base_pos[0] + 1.05 * reach),
                float(base_pos[1] + 0.52 * reach),
                float(ee[2] - 0.02),
            ),
            cameras=cams,
            depth_source="robosuite_opengl_depth",
        )

    def _jaw_width_m(self) -> float:
        qpos = self._env.env.sim.data.qpos
        return float(sum(abs(float(qpos[adr])) for adr in self._finger_qpos_adrs))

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
        self._env_done = False
        self._tags.clear()
        self._episodic.reset()
        self._held_rim_offset_xy = np.zeros(2, dtype=np.float64)
        self._held_label = None
        self._held_plate_scoop = None
        self._held_rolling = False

        self._home_ee = self._ee_pos().copy()
        self._home_yaw = self._ee_yaw()
        suite_name = str(getattr(self._suite, "name", "libero"))
        self._profile = self._discover_robot_profile(suite_name)
        obs = self.observe_world()
        # Refine `table_z_m` in profile to the live depth-measured table plane (zero hardcoded height).
        self._profile = RobotProfile(
            name=self._profile.name,
            dof=self._profile.dof,
            table_z_m=self._table_z,
            arm_base_xyz=self._profile.arm_base_xyz,
            gripper_max_width_m=self._profile.gripper_max_width_m,
            workspace_min_m=self._profile.workspace_min_m,
            workspace_max_m=self._profile.workspace_max_m,
            cameras=self._profile.cameras,
            depth_source=self._profile.depth_source,
        )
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
        if self._recorder is None and self._live_preview_path is not None and not force:
            import time as _time

            now = _time.monotonic()
            if (now - self._last_preview_write_t) < 0.16:
                return
            self._last_preview_write_t = now
        rsize = self._record_cam_size
        ov = self._render_rgb_only("agentview", rsize)
        wr = self._render_rgb_only("robot0_eye_in_hand", rsize)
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
            Image.fromarray(stamped).save(tmp, format="JPEG", quality=85)
            os.replace(tmp, self._live_preview_path)

    def _step_env(self, action: np.ndarray) -> bool:
        if self._env_done or bool(getattr(self._env.env, "done", False)):
            self._env_done = True
            return False
        self._last_obs, _, done, _ = self._env.step(action)
        self._total_steps += 1
        self._env_done = bool(done) or bool(getattr(self._env.env, "done", False))
        self._record_current_frame()
        return not self._env_done

    def save_video(self) -> dict[str, Any]:
        if self._recorder is None:
            return {"recording": False}
        self._record_current_frame(force=True, repeat=12 if self.check_success() else 4)
        info = self._recorder.close()
        self._recorder = None
        return info

    def capture_rgbd(self, camera: str = "agentview", width: int = 384, height: int = 384) -> RgbdFrame:
        cam_aliases = {
            "overhead_cam": "agentview",
            "agentview": "agentview",
            "wrist_cam": "robot0_eye_in_hand",
            "robot0_eye_in_hand": "robot0_eye_in_hand",
        }
        if camera not in cam_aliases:
            raise ValueError(f"Unknown LIBERO camera {camera!r}; supported: {sorted(cam_aliases)}")
        cam_name = cam_aliases[camera]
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

    @property
    def episodic_memory(self) -> EpisodicMemoryGraph:
        return self._episodic

    def _capture_masked_wrist_rgbd(self) -> RgbdFrame:
        """Capture `robot0_eye_in_hand` RGB-D and strip near-field finger/bracket self-occlusion
        dynamically using the live kinematic lens-to-fingertip distance from `sim.data`.
        """
        wr = self.capture_rgbd("robot0_eye_in_hand", self._cam_size, self._cam_size)
        grip_pos = np.asarray(self._env.env.sim.data.site_xpos[self._grip_site_id], dtype=np.float64)
        cam_pos = np.asarray(wr.cam_pos, dtype=np.float64)
        finger_reach_from_lens = float(np.linalg.norm(grip_pos - cam_pos)) + 0.028
        cleaned = wr.depth_m.copy()
        cleaned[cleaned < finger_reach_from_lens] = 0.0
        wr.depth_m = cleaned
        return wr

    def observe_world(self) -> dict[str, Any]:
        frame = self.capture_rgbd("agentview", self._cam_size, self._cam_size)
        self._last_ov_frame = frame
        table_z, clusters = self._rgbd.extract_clusters(
            frame,
            self._profile,  # type: ignore[arg-type]
            stride_px=2,
            voxel_size_m=0.007,
        )
        # Complementary multi-view fusion: discover objects visible in `wrist_cam` that are
        # occluded in `agentview` (e.g. behind tall boxes or inside open drawers) without
        # distorting unobstructed `agentview` OBB centroids with oblique wrist-frustum clipping.
        if self._fuse_wrist_depth and self._profile is not None and "robot0_eye_in_hand" in self._profile.cameras:
            wr_frame = self._capture_masked_wrist_rgbd()
            cur_caps, _, _ = extract_mujoco_arm_capsules(self._env.env.sim, self._grip_site_id)
            _, wr_clusters = self._rgbd.extract_multiview_clusters(
                [wr_frame],
                self._profile,
                cur_arm_caps=cur_caps,
                stride_px=4,
                voxel_size_m=0.007,
                robot_pad_m=0.022,
            )
            next_id = len(clusters) + 1
            for wc in wr_clusters:
                if int(wc.get("point_count", 0)) < 24:
                    continue
                wxy = wc["centroid"]
                already_seen = any(
                    math.hypot(float(oc["centroid"][0]) - float(wxy[0]), float(oc["centroid"][1]) - float(wxy[1]))
                    < max(0.065, float(oc["half_extents"][0]) + float(oc["half_extents"][1]))
                    for oc in clusters
                )
                if not already_seen:
                    wc_copy = dict(wc)
                    wc_copy["cluster_id"] = next_id
                    wc_copy["source_camera"] = "wrist_cam"
                    clusters.append(wc_copy)
                    next_id += 1
        self._table_z = table_z
        self._last_clusters = clusters

        # Pass 1: Local re-lock (< 10cm) + Pass 2: Global 3D topple-invariant RGB+shape re-ID.
        cl_sigs = [
            compute_visual_sig_py(c["centroid"], c["half_extents"], c.get("mean_rgb"), c.get("rgb_std"))
            for c in clusters
        ]
        used_cl = [False] * len(clusters)
        matched_labels: set[str] = set()
        unmatched_labels: list[str] = []
        for label, meta in self._tags.items():
            ref_pos = np.asarray(meta["pos_world"], dtype=np.float64)
            ref_sig = np.asarray(
                meta.get("visual_sig")
                or compute_visual_sig_py(meta["pos_world"], meta["half_extents"], meta.get("mean_rgb"), meta.get("rgb_std")),
                dtype=np.float32,
            )
            best_i = -1
            best_score = 1e9
            for i, c in enumerate(clusters):
                if used_cl[i]:
                    continue
                d = float(np.linalg.norm(np.asarray(c["centroid"]) - ref_pos))
                if d >= 0.10:
                    continue
                sig_err = float(np.linalg.norm(ref_sig - cl_sigs[i]))
                if sig_err > 0.065:
                    continue
                sc = d + 0.8 * sig_err
                if sc < best_score:
                    best_score = sc
                    best_i = i
            if best_i >= 0:
                used_cl[best_i] = True
                matched_labels.add(label)
                best = clusters[best_i]
                meta["pos_world"] = list(best["centroid"])
                meta["half_extents"] = list(best["half_extents"])
                meta["quat_world"] = list(best["quat_world"])
                for opt_k in (
                    "mean_rgb",
                    "rgb_std",
                    "is_hollow_open",
                    "is_thin_plate",
                    "plate_lip",
                    "curved_spine",
                    "handle_grasp",
                    "deformable_ridge",
                ):
                    if best.get(opt_k) is not None:
                        meta[opt_k] = best[opt_k]
            else:
                unmatched_labels.append(label)

        # Pass 2: Workspace-wide RGB+shape global re-ID with strict ambiguity refusal.
        for label in unmatched_labels:
            meta = self._tags[label]
            ref_sig = np.asarray(
                meta.get("visual_sig")
                or compute_visual_sig_py(meta["pos_world"], meta["half_extents"], meta.get("mean_rgb"), meta.get("rgb_std")),
                dtype=np.float32,
            )
            best_i, best_err, second_err = -1, 1e9, 1e9
            for i, c in enumerate(clusters):
                if used_cl[i]:
                    continue
                err = float(np.linalg.norm(ref_sig - cl_sigs[i]))
                if err < best_err:
                    second_err = best_err
                    best_err = err
                    best_i = i
                elif err < second_err:
                    second_err = err
            if best_i >= 0 and best_err <= 0.036:
                if second_err < 1e8 and second_err < max(best_err * 1.35, best_err + 0.008):
                    continue  # Ambiguous identical clones -> refuse silent swap!
                used_cl[best_i] = True
                matched_labels.add(label)
                best = clusters[best_i]
                meta["pos_world"] = list(best["centroid"])
                meta["half_extents"] = list(best["half_extents"])
                meta["quat_world"] = list(best["quat_world"])
                for opt_k in (
                    "mean_rgb",
                    "rgb_std",
                    "is_hollow_open",
                    "is_thin_plate",
                    "plate_lip",
                    "curved_spine",
                    "handle_grasp",
                    "deformable_ridge",
                ):
                    if best.get(opt_k) is not None:
                        meta[opt_k] = best[opt_k]

        jaw_w = self._jaw_width_m()
        objects_out = []
        for k, v in self._tags.items():
            entry = {"label": k, **v}
            if k == self._held_label and jaw_w > 0.002:
                entry["visibility"] = "HeldByGripper"
                matched_labels.add(k)
            elif k not in matched_labels:
                entry["visibility"] = "Occluded"
            else:
                entry["visibility"] = "Visible"
            objects_out.append(entry)

        enriched = enrich_world_state(
            {
                "task": self.task_language,
                "table_z": round(table_z, 4),
                "total_steps": self._total_steps,
                "telemetry": {
                    "ee_pos": [round(float(v), 4) for v in self._ee_pos()],
                    "ee_yaw_rad": round(self._ee_yaw(), 4),
                    "jaw_width_m": round(jaw_w, 4),
                    "gripper_closed": self._gripper_cmd > 0.0,
                },
                "objects": objects_out,
                "clusters": clusters,
                "success": self.check_success(),
            }
        )
        enriched["episodic_memory"] = self._episodic.update(enriched, visible_labels=matched_labels)
        return enriched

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
        allow_contact_stall: bool = False,
        min_steps_before_stall: int = 0,
        max_step_speed: float | None = None,
    ) -> tuple[bool, bool]:
        """Closed-loop OSC_POSE Cartesian + full SO(3) wrist-yaw & tilt transit.

        Returns `(reached, stalled)`. Free-space transits (`allow_contact_stall=False`) abort
        immediately on unexpected contact stall instead of grinding into obstacles.
        """
        prof = self.profile
        ws_min = np.asarray(prof.workspace_min_m, dtype=np.float64) - np.array([0.10, 0.10, 0.06])
        ws_max = np.asarray(prof.workspace_max_m, dtype=np.float64) + np.array([0.12, 0.12, 0.40])
        if np.any(target_xyz < ws_min) or np.any(target_xyz > ws_max):
            return False, False

        r_des: np.ndarray | None = None
        if target_tilt_deg is not None:
            use_yaw = target_yaw_rad if target_yaw_rad is not None else self._ee_yaw()
            r_des = build_ee_rot(use_yaw, float(target_tilt_deg), float(target_tilt_dir_rad))

        eff_steps = max(max_steps, 145) if r_des is not None else max_steps
        prev_pos = self._ee_pos()
        prev_rot = self._ee_rot()
        stall_cnt = 0
        for step_idx in range(eff_steps):
            if self._env_done:
                return False, False
            cur = self._ee_pos()
            cur_rot = self._ee_rot()
            err = target_xyz - cur
            pos_err = float(np.linalg.norm(err))
            if r_des is not None:
                rot_vec = so3_rot_error(r_des, cur_rot)
                rot_err = float(np.linalg.norm(rot_vec))
                drot = np.clip(rot_vec * 2.5, -0.75, 0.75)
            elif target_yaw_rad is not None:
                yaw_err = wrap_angle_rad(target_yaw_rad - self._ee_yaw())
                rot_err = abs(yaw_err)
                drot = np.array([0.0, 0.0, float(np.clip(yaw_err * 2.4, -0.65, 0.65))], dtype=np.float64)
            else:
                rot_err = 0.0
                drot = np.zeros(3, dtype=np.float64)

            if pos_err <= tol_m and rot_err <= 0.12:
                return True, False
            rot_step = float(np.linalg.norm(so3_rot_error(cur_rot, prev_rot)))
            if (
                step_idx >= min_steps_before_stall
                and pos_err > tol_m
                and float(np.linalg.norm(cur - prev_pos)) < 0.0007
                and rot_step < 0.010
            ):
                stall_cnt += 1
                if stall_cnt >= (6 if allow_contact_stall else 10):
                    return False, True
            else:
                stall_cnt = 0
            prev_pos = cur
            prev_rot = cur_rot
            if max_step_speed is not None or self._held_plate_scoop is not None:
                spd = float(max_step_speed) if max_step_speed is not None else 0.38
                raw_d = err * 8.0
                n_d = float(np.linalg.norm(raw_d))
                delta = (raw_d * (spd / n_d)) if n_d > spd else raw_d
            else:
                delta = np.clip(err * 11.0, -0.95, 0.95)
            action = np.array([delta[0], delta[1], delta[2], drot[0], drot[1], drot[2], self._gripper_cmd], dtype=np.float64)
            if not self._step_env(action):
                return False, False
        final_err = float(np.linalg.norm(target_xyz - self._ee_pos()))
        return final_err <= tol_m * 1.5, False

    def _set_gripper(self, closed: bool, settle_steps: int = 16) -> None:
        self._gripper_cmd = 1.0 if closed else -1.0
        action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self._gripper_cmd], dtype=np.float64)
        for _ in range(settle_steps):
            if not self._step_env(action):
                break

    @staticmethod
    def _unit_vec(raw: Any, dim: int) -> np.ndarray | None:
        v = np.asarray(raw, dtype=np.float64).reshape(-1)
        if v.size < dim or not np.all(np.isfinite(v[:dim])):
            return None
        v = v[:dim]
        n = float(np.linalg.norm(v))
        return (v / n) if n > 1e-6 else None

    def _view_ray_xy(self, pt_xyz: np.ndarray) -> np.ndarray | None:
        """Unit horizontal vector from `agentview` camera toward `pt_xyz`."""
        sim = self._env.env.sim
        cid = sim.model.camera_name2id("agentview")
        cpos = np.asarray(sim.data.cam_xpos[cid], dtype=np.float64)
        return self._unit_vec(pt_xyz[:2] - cpos[:2], 2)

    def _select_clear_rim_dir(self, center_xy: np.ndarray, radius_m: float) -> np.ndarray:
        """Choose the most obstacle-free radial rim direction from live depth clusters (zero fixed side)."""
        best_u = np.array([0.0, -1.0], dtype=np.float64)
        best_score = -1e9
        for k in range(8):
            ang = -0.5 * math.pi + k * (0.25 * math.pi)
            u = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
            rim_pt = center_xy + u * radius_m
            min_clear = 1.0
            for cl in self._last_clusters:
                cxy = np.asarray(cl["centroid"][:2], dtype=np.float64)
                if float(np.linalg.norm(cxy - center_xy)) < max(radius_m * 0.65, 0.03):
                    continue
                che = max(float(cl["half_extents"][0]), float(cl["half_extents"][1]))
                clear = float(np.linalg.norm(rim_pt - cxy)) - che
                if clear < min_clear:
                    min_clear = clear
            # Prefer clearance first; break ties by minimal wrist rotation from home yaw.
            raw_yaw = wrap_angle_rad(ang)
            alt_yaw = wrap_angle_rad(ang + math.pi)
            yaw_cost = min(abs(wrap_angle_rad(raw_yaw - self._home_yaw)), abs(wrap_angle_rad(alt_yaw - self._home_yaw)))
            score = min(min_clear, 0.20) - 0.015 * yaw_cost
            if score > best_score:
                best_score = score
                best_u = u
        return best_u

    def _resolve_yaw(self, yaw_arg: Any, obj: dict[str, Any] | None = None) -> float | None:
        if yaw_arg is None:
            return None
        if isinstance(yaw_arg, str) and yaw_arg.lower() == "auto" and obj is not None:
            qw, _, _, qz = [float(v) for v in obj.get("quat_world", [1.0, 0.0, 0.0, 0.0])]
            major_yaw = 2.0 * math.atan2(qz, qw)
            he = obj.get("half_extents", [0.02, 0.02, 0.02])
            if float(he[1]) > float(he[0]) + 1e-4:
                major_yaw += 0.5 * math.pi
            raw_yaw = wrap_angle_rad(major_yaw + 0.5 * math.pi)
            alt_yaw = wrap_angle_rad(raw_yaw + math.pi)
            return raw_yaw if abs(wrap_angle_rad(raw_yaw - self._home_yaw)) <= abs(wrap_angle_rad(alt_yaw - self._home_yaw)) else alt_yaw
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

    def check_swept_clearance(
        self,
        ee_end: np.ndarray,
        *,
        ee_start: np.ndarray | None = None,
        exclude_labels: list[str] | None = None,
        n_samples: int = 5,
    ) -> tuple[float, str]:
        """Run C11/NEON swept-volume wrist/hand/finger collision check against live depth."""
        frame = self._last_ov_frame
        if frame is None:
            frame = self.capture_rgbd("agentview", self._cam_size, self._cam_size)
            self._last_ov_frame = frame
        excl: list[list[float]] = []
        for lbl in exclude_labels or []:
            meta = self._tags.get(lbl)
            if meta is not None:
                c = meta["pos_world"]
                he = meta["half_extents"]
                excl.append([float(c[0]), float(c[1]), float(c[2]), float(he[0]) + 0.015, float(he[1]) + 0.015, float(he[2]) + 0.015])
        return check_swept_wrist_clearance(
            self._rgbd,
            frame,
            self.profile,
            table_z=self._table_z,
            sim=self._env.env.sim,
            grip_site_id=self._grip_site_id,
            ee_start=ee_start if ee_start is not None else self._ee_pos(),
            ee_end=ee_end,
            exclude_aabbs=excl,
            n_samples=n_samples,
        )

    def _plan_transit_waypoints(
        self,
        xy: tuple[float, float],
        base_hover_z: float,
        *,
        exclude_labels: list[str] | None = None,
        min_clearance_m: float = 0.006,
    ) -> tuple[list[np.ndarray] | None, float, str]:
        """Plan collision-free vertical-lift or C11/NEON lateral-detour transit waypoints."""
        prof = self.profile

        def _seg_fn(s_xyz: np.ndarray, e_xyz: np.ndarray, excl: list[str] | None) -> tuple[float, str]:
            return self.check_swept_clearance(e_xyz, ee_start=s_xyz, exclude_labels=excl)

        return plan_clear_transit_waypoints(
            self._ee_pos(),
            xy,
            base_hover_z,
            self._table_z,
            prof.arm_base_xyz,
            prof.workspace_min_m,
            prof.workspace_max_m,
            _seg_fn,
            exclude_labels=exclude_labels,
            min_clearance_m=min_clearance_m,
        )

    def execute_skill(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self._env_done and name != "tag_object":
            return {"ok": False, "fault": {"kind": "HorizonExceeded"}, "steps": self._total_steps}
        self._active_skill = name
        if name == "tag_object":
            label = str(args.get("label", "")).strip()
            if not label:
                return {"ok": False, "fault": {"kind": "InvalidTarget"}}
            cl: dict[str, Any] | None = None
            if args.get("box_uv") is not None:
                box = [int(round(float(v))) for v in args["box_uv"]]
                frame = self._last_ov_frame or self.capture_rgbd("agentview", self._cam_size, self._cam_size)
                h, w = frame.depth_m.shape[:2]
                if len(box) != 4:
                    return {"ok": False, "fault": {"kind": "InvalidTarget"}}
                u0, v0 = max(0, min(w - 1, box[0])), max(0, min(h - 1, box[1]))
                u1, v1 = max(0, min(w, box[2])), max(0, min(h, box[3]))
                if u1 <= u0 + 2 or v1 <= v0 + 2:
                    return {"ok": False, "fault": {"kind": "InvalidTarget"}}
                mask = np.zeros((h, w), dtype=np.uint8)
                mask[v0:v1, u0:u1] = 1
                _, sub_clusters = self._rgbd.extract_clusters(
                    frame, self._profile, mask_u8=mask, stride_px=1, voxel_size_m=0.007
                )
                if not sub_clusters:
                    return {"ok": False, "fault": {"kind": "InvalidTarget"}}
                cl = max(sub_clusters, key=lambda item: int(item["point_count"]))
            elif args.get("cluster_id") is not None:
                cid = int(args["cluster_id"])
                cl = next((c for c in self._last_clusters if c["cluster_id"] == cid), None)
            if cl is None:
                return {"ok": False, "fault": {"kind": "InvalidTarget"}}
            rgb = cl.get("mean_rgb")
            rgb_std = cl.get("rgb_std")
            sig = compute_visual_sig_py(cl["centroid"], cl["half_extents"], rgb, rgb_std)
            tag_entry: dict[str, Any] = {
                "pos_world": list(cl["centroid"]),
                "half_extents": list(cl["half_extents"]),
                "quat_world": list(cl["quat_world"]),
                "mean_rgb": list(rgb) if rgb is not None else None,
                "rgb_std": rgb_std,
                "visual_sig": sig.tolist(),
                "is_container": bool(args.get("is_container", False)),
                "is_hollow_open": bool(cl.get("is_hollow_open", False)),
            }
            for opt_k in ("handle_grasp", "deformable_ridge", "curved_spine", "plate_lip"):
                if cl.get(opt_k) is not None:
                    tag_entry[opt_k] = cl[opt_k]
            if cl.get("is_thin_plate"):
                tag_entry["is_thin_plate"] = True
            self._tags[label] = tag_entry
            self._episodic.update(
                {
                    "total_steps": self._total_steps,
                    "objects": [{"label": label, **tag_entry, "visibility": "Visible"}],
                    "containment": [],
                },
                visible_labels={label},
            )
            return {
                "ok": True,
                "tagged": label,
                "pos_world": cl["centroid"],
                "mean_rgb": rgb,
                "is_hollow_open": tag_entry["is_hollow_open"],
            }

        if name == "pick":
            req_lbl = str(args["label"]) if args.get("label") is not None else None
            if req_lbl is not None and req_lbl in self._tags and self._tags[req_lbl].get("visibility") == "Occluded":
                perm = self._episodic.resolve_permanence_position(req_lbl, self._tags)
                if perm is not None:
                    return {
                        "ok": False,
                        "fault": {
                            "kind": "BlockedByClosedContainer",
                            "container": perm["container"],
                            "anchor_xyz": perm["anchor_xyz"],
                        },
                    }
            resolved = self._resolve_point(args, "label")
            if resolved is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            p, obj = resolved
            if obj is not None:
                he = [float(v) for v in obj["half_extents"]]
            elif args.get("half_extents") is not None:
                he = [float(v) for v in args["half_extents"][:3]]
            else:
                hz_est = max(0.005, float(p[2] - self._table_z))
                he = [0.0, 0.0, hz_est]
            hz = float(he[2])
            min_w = 2.0 * min(float(he[0]), float(he[1]))
            gmode = str(args.get("grasp_mode", "")).lower()
            rim_req = gmode == "rim"
            handle_req = gmode == "handle"
            plate_scoop_req = gmode in ("plate_scoop", "scoop") or (
                not rim_req
                and not handle_req
                and obj is not None
                and args.get("start_xyz") is None
                and bool(obj.get("is_thin_plate", False))
                and min_w > self.profile.gripper_max_width_m
            )
            ridge_used = False
            spine_used = False
            use_rim = not plate_scoop_req and (
                rim_req
                or (
                    not handle_req
                    and obj is not None
                    and args.get("start_xyz") is None
                    and (bool(obj.get("is_container", False)) or bool(obj.get("is_hollow_open", False)))
                    and min_w > self.profile.gripper_max_width_m
                )
            )
            self._held_rim_offset_xy = np.zeros(2, dtype=np.float64)
            self._held_label = None
            self._held_plate_scoop = None
            self._held_rolling = len(he) >= 3 and min(he[0], he[1]) > 0.015 and is_rolling_spheroid(he)
            yaw = self._resolve_yaw(args.get("yaw_rad"), obj)

            if plate_scoop_req:
                scoop = select_plate_scoop_pose(
                    p,
                    he,
                    self._table_z,
                    obj.get("plate_lip") if obj is not None else None,
                    self._last_clusters,
                    self.profile.arm_base_xyz,
                    self._home_yaw,
                )
                self._set_gripper(False, 8)
                excl = [req_lbl] if req_lbl is not None else []
                hover_z = max(float(scoop.lift_xyz[2]), self._table_z + 0.24)
                waypoints, min_d, worst_link = self._plan_transit_waypoints(
                    (float(scoop.pre_scoop_xyz[0]), float(scoop.pre_scoop_xyz[1])),
                    hover_z,
                    exclude_labels=excl,
                )
                if waypoints is None:
                    return {
                        "ok": False,
                        "fault": {"kind": "SweptCollision", "link": worst_link, "clearance_m": round(min_d, 4)},
                    }
                for wp in waypoints:
                    reached, stalled = self._move_cartesian(
                        wp,
                        target_yaw_rad=scoop.yaw_rad,
                        target_tilt_deg=0.0,
                    )
                    if not reached:
                        return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}
                tilt_staging = np.array(
                    [scoop.pre_scoop_xyz[0], scoop.pre_scoop_xyz[1], max(float(scoop.pre_scoop_xyz[2]) + 0.08, self._table_z + 0.12)],
                    dtype=np.float64,
                )
                self._move_cartesian(
                    tilt_staging,
                    target_yaw_rad=scoop.yaw_rad,
                    target_tilt_deg=scoop.tilt_deg,
                    target_tilt_dir_rad=scoop.tilt_dir_rad,
                    tol_m=0.014,
                    allow_contact_stall=True,
                    min_steps_before_stall=45,
                )
                self._move_cartesian(
                    scoop.pre_scoop_xyz,
                    target_yaw_rad=scoop.yaw_rad,
                    target_tilt_deg=scoop.tilt_deg,
                    target_tilt_dir_rad=scoop.tilt_dir_rad,
                    max_steps=110,
                    tol_m=0.004,
                    allow_contact_stall=True,
                    min_steps_before_stall=120,
                    max_step_speed=0.45,
                )
                self._move_cartesian(
                    scoop.grasp_xyz,
                    target_yaw_rad=scoop.yaw_rad,
                    target_tilt_deg=scoop.tilt_deg,
                    target_tilt_dir_rad=scoop.tilt_dir_rad,
                    max_steps=135,
                    tol_m=0.003,
                    allow_contact_stall=True,
                    min_steps_before_stall=140,
                    max_step_speed=0.42,
                )
                self._set_gripper(True, 26)
                # Hold the natural bevel grasp tilt (`~22 deg`) throughout lift & transit so the parallel
                # finger pads stay flush against the outer ceramic flange + foot-ring shoulder across any yaw!
                carry_tilt_deg = scoop.tilt_deg
                outward_xy = -np.array([math.cos(scoop.tilt_dir_rad), math.sin(scoop.tilt_dir_rad)], dtype=np.float64)
                self._held_plate_scoop = (scoop.yaw_rad, carry_tilt_deg, scoop.tilt_dir_rad, outward_xy)
                self._move_cartesian(
                    scoop.lift_xyz,
                    target_yaw_rad=scoop.yaw_rad,
                    target_tilt_deg=carry_tilt_deg,
                    target_tilt_dir_rad=scoop.tilt_dir_rad,
                    max_steps=95,
                    tol_m=0.025,
                    allow_contact_stall=True,
                    min_steps_before_stall=60,
                    max_step_speed=0.38,
                )
                jaw_w = self._jaw_width_m()
                if jaw_w <= 0.0018:
                    self._held_plate_scoop = None
                    self._set_gripper(False, 8)
                    self._move_cartesian(self._home_ee, target_yaw_rad=self._home_yaw, target_tilt_deg=0.0, allow_contact_stall=True)
                    return {
                        "ok": False,
                        "fault": {"kind": "GripperEmpty", "jaw_width_m": round(jaw_w, 4)},
                        "grasp_mode": "plate_scoop",
                        "steps": self._total_steps,
                    }
                self._held_rim_offset_xy = scoop.rim_offset_xy.copy()
                self._held_label = req_lbl
                if req_lbl is not None:
                    orig_p = obj["pos_world"] if obj is not None else [float(p[0]), float(p[1]), float(p[2])]
                    self._episodic.note_pickup(req_lbl, orig_p, self._total_steps)
                self._record_current_frame(force=True)
                return {
                    "ok": True,
                    "grasp_mode": "plate_scoop",
                    "jaw_width_m": round(jaw_w, 4),
                    "steps": self._total_steps,
                }

            if handle_req and obj is not None and obj.get("handle_grasp"):
                hg = obj["handle_grasp"]
                h_xyz = np.asarray(hg["xyz"], dtype=np.float64)
                self._held_rim_offset_xy = (h_xyz[:2] - p[:2]).copy()
                p = h_xyz
                if yaw is None:
                    yaw = float(hg["yaw_rad"])
            elif not use_rim and obj is not None and obj.get("curved_spine") and gmode in ("", "spine", "curved_spine"):
                s_xyz, s_yaw = select_curved_spine_grasp(obj["curved_spine"], self._table_z, self._home_yaw)
                self._held_rim_offset_xy = (s_xyz[:2] - p[:2]).copy()
                p = s_xyz
                spine_used = True
                if args.get("yaw_rad") in (None, "auto"):
                    yaw = s_yaw
            elif not use_rim and obj is not None and obj.get("deformable_ridge") and gmode in ("", "ridge"):
                rg = obj["deformable_ridge"]
                r_xyz = np.asarray(rg["xyz"], dtype=np.float64)
                self._held_rim_offset_xy = (r_xyz[:2] - p[:2]).copy()
                p = r_xyz
                ridge_used = True
                if yaw is None:
                    yaw = float(rg["yaw_rad"])
            elif obj is not None and args.get("start_xyz") is None and not use_rim:
                # Opaque solid objects only expose their camera-facing surface; open bowls/containers
                # expose both front rim and back inner wall, so their depth centroid is already centered.
                ray = self._view_ray_xy(p)
                if ray is not None and not bool(obj.get("is_hollow_open", False)):
                    comp = float(args.get("depth_comp_m", min(0.015, 0.30 * min(float(he[0]), float(he[1])))))
                    p[:2] += ray * comp

            if use_rim:
                rad = max(0.016, 0.78 * min(float(he[0]), float(he[1])))
                if rad <= 0.016 and min(he[0], he[1]) <= 0.0:
                    return {"ok": False, "fault": {"kind": "InvalidTarget"}}
                rim_dir_raw = args.get("rim_dir_xy")
                if rim_dir_raw is not None:
                    u = self._unit_vec(rim_dir_raw, 2)
                    if u is None:
                        return {"ok": False, "fault": {"kind": "InvalidTarget"}}
                else:
                    u = self._select_clear_rim_dir(p[:2], rad)
                rim_shift = u * rad
                p[:2] += rim_shift
                self._held_rim_offset_xy = rim_shift.copy()
                if yaw is None:
                    # Panda parallel jaw opens along `[cos(yaw), sin(yaw)]` in world XY.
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
                else max(
                    self._table_z + 0.008,
                    p[2]
                    + (-0.004 if spine_used else (0.0 if ridge_used else min(0.012, hz * 0.15)))
                    + float(args.get("grasp_z_offset", 0.0)),
                )
            )
            self._set_gripper(False, 8)
            excl = [req_lbl] if req_lbl is not None else []
            waypoints, min_d, worst_link = self._plan_transit_waypoints((float(p[0]), float(p[1])), hover_z, exclude_labels=excl)
            if waypoints is None:
                blocker = diagnose_nearest_blocker((float(p[0]), float(p[1])), req_lbl, self._tags, self._last_clusters)
                if blocker and bool(args.get("allow_auto_clear", False)) and blocker.get("blocker_label") and not args.get("_clearing"):
                    bl_lbl = str(blocker["blocker_label"])
                    bl_meta = self._tags[bl_lbl]
                    park_xyz = find_clear_parking_xyz(
                        bl_meta["pos_world"],
                        bl_meta["half_extents"],
                        [(float(p[0]), float(p[1]))],
                        self._last_clusters,
                        self._table_z,
                        self.profile.workspace_min_m,
                        self.profile.workspace_max_m,
                    )
                    if park_xyz is not None:
                        clr = self.execute_skill("carry", {"label": bl_lbl, "target_xyz": park_xyz, "_clearing": True})
                        if clr.get("ok"):
                            self.observe_world()
                            return self.execute_skill("pick", {**args, "_clearing": True})
                return {
                    "ok": False,
                    "fault": {
                        "kind": "BlockedBy" if blocker else "SweptCollision",
                        "link": worst_link,
                        "clearance_m": round(min_d, 4),
                        "blocker": blocker,
                    },
                }

            for wp in waypoints:
                hover_z = float(wp[2])
                reached, stalled = self._move_cartesian(
                    wp,
                    target_yaw_rad=yaw,
                    target_tilt_deg=tilt_deg,
                    target_tilt_dir_rad=tilt_dir,
                )
                if not reached:
                    return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}

            servo_info: dict[str, Any] = {"applied": False}
            if (
                bool(args.get("wrist_servo", self._wrist_servo))
                and not use_rim
                and not handle_req
                and not spine_used
                and not ridge_used
                and tilt_deg is None
            ):
                wr_f = self._capture_masked_wrist_rgbd()
                cur_caps, _, _ = extract_mujoco_arm_capsules(self._env.env.sim, self._grip_site_id)
                corr_xy, servo_info = compute_wrist_servo_xy_correction(
                    self._rgbd,
                    wr_f,
                    self.profile,
                    expected_xyz=p,
                    cur_arm_caps=cur_caps,
                    use_rim=use_rim,
                )
                if servo_info.get("applied"):
                    p[:2] += corr_xy
                    self._move_cartesian(
                        np.array([p[0], p[1], hover_z]),
                        target_yaw_rad=yaw,
                        max_steps=30,
                        allow_contact_stall=True,
                    )

            reached_d, stalled_d = self._move_cartesian(
                np.array([p[0], p[1], grasp_z]),
                target_yaw_rad=yaw,
                target_tilt_deg=tilt_deg,
                target_tilt_dir_rad=tilt_dir,
                allow_contact_stall=True,
            )
            if not (reached_d or stalled_d):
                return {"ok": False, "fault": {"kind": "UnreachablePose"}}
            self._set_gripper(True, 18)
            self._move_cartesian(
                np.array([p[0], p[1], hover_z + 0.06]),
                target_yaw_rad=yaw,
                target_tilt_deg=tilt_deg,
                target_tilt_dir_rad=tilt_dir,
                allow_contact_stall=True,
            )
            jaw_w = self._jaw_width_m()
            reported_mode = (
                "handle"
                if handle_req
                else ("curved_spine" if spine_used else ("ridge" if ridge_used else ("rim" if use_rim else "center")))
            )
            if jaw_w <= 0.0018:
                self._set_gripper(False, 8)
                self._held_rim_offset_xy = np.zeros(2, dtype=np.float64)
                self._held_label = None
                self._record_current_frame(force=True)
                return {
                    "ok": False,
                    "fault": {"kind": "GripperEmpty", "jaw_width_m": round(jaw_w, 4)},
                    "grasp_mode": reported_mode,
                    "steps": self._total_steps,
                }
            self._held_label = req_lbl
            if req_lbl is not None:
                orig_p = obj["pos_world"] if obj is not None else [float(p[0]), float(p[1]), float(p[2])]
                self._episodic.note_pickup(req_lbl, orig_p, self._total_steps)
            self._record_current_frame(force=True)
            return {
                "ok": True,
                "grasp_mode": reported_mode,
                "jaw_width_m": round(jaw_w, 4),
                "wrist_servo": servo_info,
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
            scoop_hold = self._held_plate_scoop
            if scoop_hold is not None and tilt_deg is None:
                yaw = scoop_hold[0]
                tilt_deg = scoop_hold[1]
                tilt_dir = scoop_hold[2]
            approach_dir = args.get("approach_dir")
            if approach_dir is not None:
                ad = self._unit_vec(approach_dir, 3)
                if ad is None:
                    return {"ok": False, "fault": {"kind": "InvalidTarget"}}
                retract_m = float(args.get("retract_m", 0.18))
                entry = dst - ad * retract_m
                high_entry = np.array([entry[0], entry[1], max(entry[2] + 0.14, self._table_z + 0.26)])
                reached, stalled = self._move_cartesian(
                    high_entry, target_yaw_rad=yaw, target_tilt_deg=tilt_deg, target_tilt_dir_rad=tilt_dir
                )
                if not reached:
                    return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}
                reached_e, stalled_e = self._move_cartesian(
                    entry, target_yaw_rad=yaw, target_tilt_deg=tilt_deg, target_tilt_dir_rad=tilt_dir, allow_contact_stall=True
                )
                if not (reached_e or stalled_e):
                    return {"ok": False, "fault": {"kind": "UnreachablePose"}}
                self._move_cartesian(
                    dst,
                    target_yaw_rad=yaw,
                    target_tilt_deg=tilt_deg,
                    target_tilt_dir_rad=tilt_dir,
                    max_steps=90,
                    allow_contact_stall=True,
                )
                ee_rel = self._ee_pos()
                release_xyz = [
                    float(ee_rel[0] - self._held_rim_offset_xy[0]),
                    float(ee_rel[1] - self._held_rim_offset_xy[1]),
                    float(ee_rel[2]),
                ]
                self._set_gripper(False, 14)
                self._held_rim_offset_xy = np.zeros(2, dtype=np.float64)
                self._held_label = None
                self._move_cartesian(
                    entry, target_yaw_rad=yaw, target_tilt_deg=tilt_deg, target_tilt_dir_rad=tilt_dir, max_steps=80, allow_contact_stall=True
                )
                self._move_cartesian(high_entry, target_yaw_rad=self._home_yaw, target_tilt_deg=0.0, allow_contact_stall=True)
                self._move_cartesian(self._home_ee, target_yaw_rad=self._home_yaw, target_tilt_deg=0.0, allow_contact_stall=True)
            else:
                hover_z = max(
                    dst[2] + (0.14 if scoop_hold is not None else 0.16),
                    self._table_z + (0.19 if scoop_hold is not None else 0.28),
                )
                # Refresh overhead RGB-D frame before place transit so swept-clearance checks never
                # collide with the pre-pick ghost of the object currently held in the gripper!
                self._last_ov_frame = self.capture_rgbd("agentview", self._cam_size, self._cam_size)
                excl_p = [self._held_label] if self._held_label else []
                if scoop_hold is not None:
                    # High cradle carry at `table_z + 0.19 m` clears tabletop dishes/fruit directly;
                    # transit straight from `lift_xyz` to destination hover without stationary vibration.
                    waypoints: list[np.ndarray] | None = [
                        np.array([dst[0], dst[1], hover_z], dtype=np.float64),
                    ]
                    min_d, worst_link = 0.05, "none"
                else:
                    waypoints, min_d, worst_link = self._plan_transit_waypoints(
                        (float(dst[0]), float(dst[1])), hover_z, exclude_labels=excl_p
                    )
                if waypoints is None:
                    return {
                        "ok": False,
                        "fault": {"kind": "SweptCollision", "link": worst_link, "clearance_m": round(min_d, 4)},
                    }
                for wp in waypoints:
                    hover_z = float(wp[2])
                    reached, stalled = self._move_cartesian(
                        wp,
                        target_yaw_rad=yaw,
                        target_tilt_deg=tilt_deg,
                        target_tilt_dir_rad=tilt_dir,
                        max_steps=145 if scoop_hold is not None else 75,
                        tol_m=0.024 if scoop_hold is not None else 0.012,
                        allow_contact_stall=scoop_hold is not None,
                        min_steps_before_stall=110 if scoop_hold is not None else 0,
                        max_step_speed=0.35 if scoop_hold is not None else None,
                    )
                    if not reached and not (scoop_hold is not None and stalled):
                        return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}
                if scoop_hold is not None:
                    # Closed-loop RGB-D hover centering: measure the live held plate's 3D centroid
                    # directly above the base plate (with arm capsules stripped) and correct swing.
                    ov_hover = self.capture_rgbd("agentview", self._cam_size, self._cam_size)
                    self._last_ov_frame = ov_hover
                    cur_caps, _, _ = extract_mujoco_arm_capsules(self._env.env.sim, self._grip_site_id)
                    _, hover_clusters = self._rgbd.extract_multiview_clusters(
                        [ov_hover],
                        self.profile,
                        cur_arm_caps=cur_caps,
                        stride_px=2,
                        voxel_size_m=0.007,
                        robot_pad_m=0.024,
                    )
                    target_center_xy = dst[:2] - self._held_rim_offset_xy
                    corr_xy = compute_held_plate_hover_correction_xy(
                        hover_clusters,
                        self._ee_pos(),
                        target_center_xy,
                        self._table_z,
                    )
                    if float(np.linalg.norm(corr_xy)) >= 0.004:
                        dst[:2] += corr_xy
                        self._move_cartesian(
                            np.array([dst[0], dst[1], hover_z], dtype=np.float64),
                            target_yaw_rad=yaw,
                            target_tilt_deg=tilt_deg,
                            target_tilt_dir_rad=tilt_dir,
                            max_steps=50,
                            tol_m=0.018,
                            allow_contact_stall=True,
                            min_steps_before_stall=35,
                            max_step_speed=0.25,
                        )
                target_z = max(self._table_z + (0.038 if scoop_hold is not None else 0.025), float(dst[2]))
                place_down_tilt = float(tilt_deg) if (scoop_hold is not None and tilt_deg is not None) else tilt_deg
                reached_pl, stalled_pl = self._move_cartesian(
                    np.array([dst[0], dst[1], target_z]),
                    target_yaw_rad=yaw,
                    target_tilt_deg=place_down_tilt,
                    target_tilt_dir_rad=tilt_dir,
                    max_steps=115 if scoop_hold is not None else 115,
                    tol_m=0.012,
                    allow_contact_stall=True,
                    min_steps_before_stall=75 if scoop_hold is not None else 0,
                    max_step_speed=0.28 if scoop_hold is not None else None,
                )
                if stalled_pl and not reached_pl and bool(args.get("spiral_search", False)):
                    cur_z = float(self._ee_pos()[2])
                    if cur_z > target_z + 0.015:
                        for off_xy in spiral_insertion_offsets():
                            r_sp, _ = self._move_cartesian(
                                np.array([dst[0] + off_xy[0], dst[1] + off_xy[1], target_z]),
                                target_yaw_rad=yaw,
                                max_steps=22,
                                allow_contact_stall=True,
                            )
                            if r_sp or float(self._ee_pos()[2]) <= target_z + 0.012:
                                break
                if self._held_rolling:
                    # Damp lateral swing before releasing rolling spheroids (`017_orange`, lemon) into a dish well.
                    self._set_gripper(True, 6)
                ee_rel = self._ee_pos()
                release_xyz = [
                    float(ee_rel[0] - self._held_rim_offset_xy[0]),
                    float(ee_rel[1] - self._held_rim_offset_xy[1]),
                    float(ee_rel[2]),
                ]
                retract_xy = (float(dst[0]), float(dst[1]))
                self._set_gripper(False, 18 if (self._held_rolling or scoop_hold is not None) else 14)
                if scoop_hold is not None:
                    out_xy = scoop_hold[3]
                    clear_pt = np.array(
                        [ee_rel[0] + out_xy[0] * 0.032, ee_rel[1] + out_xy[1] * 0.032, ee_rel[2] + 0.038],
                        dtype=np.float64,
                    )
                    retract_xy = (float(ee_rel[0] + out_xy[0] * 0.050), float(ee_rel[1] + out_xy[1] * 0.050))
                    self._move_cartesian(
                        clear_pt,
                        target_yaw_rad=yaw,
                        target_tilt_deg=place_down_tilt,
                        target_tilt_dir_rad=tilt_dir,
                        max_steps=65,
                        allow_contact_stall=True,
                        max_step_speed=0.36,
                    )
                self._held_rim_offset_xy = np.zeros(2, dtype=np.float64)
                self._held_label = None
                self._held_plate_scoop = None
                self._held_rolling = False
                self._move_cartesian(
                    np.array([retract_xy[0], retract_xy[1], hover_z]),
                    target_yaw_rad=self._home_yaw,
                    target_tilt_deg=0.0,
                    allow_contact_stall=True,
                )
                self._move_cartesian(self._home_ee, target_yaw_rad=self._home_yaw, target_tilt_deg=0.0, allow_contact_stall=True)
            self._record_current_frame(force=True)
            return {
                "ok": True,
                "release_xyz": [round(v, 4) for v in release_xyz],
                "success": self.check_success(),
                "steps": self._total_steps,
            }

        if name == "stack":
            return self.execute_skill(
                "carry",
                {
                    **args,
                    "label": args.get("top_label") or args.get("label"),
                    "target_label": args.get("base_label") or args.get("target_label"),
                },
            )

        if name in ("carry", "insert"):
            src_label = args.get("label") or args.get("source_label")
            dst_label = args.get("target_label") or args.get("receptacle_label")
            if src_label is not None and str(src_label) not in self._tags and args.get("start_xyz") is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            src_obj = self._tags.get(str(src_label)) if src_label is not None else None
            src_he = list(src_obj["half_extents"]) if src_obj is not None else [0.02, 0.02, 0.02]
            src_is_plate = bool(src_obj.get("is_thin_plate")) if src_obj is not None else False
            src_is_rolling = is_rolling_spheroid(src_he) if src_obj is not None else False
            if dst_label and dst_label in self._tags:
                dst_obj = self._tags[str(dst_label)]
                dp = np.asarray(dst_obj["pos_world"], dtype=np.float64).copy()
                dhe = dst_obj["half_extents"]
                if float(dhe[2]) >= 0.035 and (dst_obj.get("is_container") or min(float(dhe[0]), float(dhe[1])) > 0.055):
                    ray = self._view_ray_xy(dp)
                    if ray is not None:
                        dp[:2] += ray * min(0.015, 0.18 * min(float(dhe[0]), float(dhe[1])))
                if src_is_plate:
                    # Nest upper plate concentrically into lower plate's concave foot-ring well.
                    drop_z = max(self._table_z + 0.038, float(dp[2]) + 0.025)
                elif src_is_rolling:
                    # Zero-drop compliant touchdown inside dish well so rolling spheroids don't bounce off.
                    drop_z = float(dp[2]) + float(src_he[2]) + 0.006
                else:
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
            for k in (
                "grasp_mode",
                "rim_dir_xy",
                "tilt_deg",
                "tilt_dir_rad",
                "start_xyz",
                "depth_comp_m",
                "half_extents",
                "allow_auto_clear",
                "wrist_servo",
            ):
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
                "spiral_search": bool(args.get("spiral_search", name == "insert")),
            }
            for k in ("approach_dir", "retract_m", "tilt_deg", "tilt_dir_rad"):
                if args.get(k) is not None:
                    place_args[k] = args[k]
            res = self.execute_skill("place", place_args)
            if res.get("ok") and src_label is not None and str(src_label) in self._tags:
                rel = res["release_xyz"]
                self._tags[str(src_label)]["pos_world"] = [
                    float(rel[0]),
                    float(rel[1]),
                    float(self._tags[str(src_label)]["pos_world"][2]),
                ]
                # Re-lock against real live RGB-D depth immediately after verified placement.
                self.observe_world()
            return res

        if name == "push":
            resolved = self._resolve_point(args, "label")
            if resolved is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            p, obj = resolved
            t = np.asarray(args["target_xyz"], dtype=np.float64)
            u = self._unit_vec(t - p, 3)
            if u is None:
                return {"ok": False, "fault": {"kind": "InvalidTarget"}}
            behind_m = float(args.get("behind_m", 0.06 if obj is not None else 0.04))
            z_lift = float(args.get("approach_lift_m", 0.14))
            behind = p - u * behind_m
            behind[2] = max(self._table_z + 0.015, behind[2])
            end = t.copy()
            end[2] = max(self._table_z + 0.015, end[2])
            yaw = self._resolve_yaw(args.get("yaw_rad"), obj)
            self._set_gripper(bool(args.get("gripper_closed", True)), 8)
            reached, stalled = self._move_cartesian(
                np.array([behind[0], behind[1], behind[2] + z_lift]), target_yaw_rad=yaw
            )
            if not reached:
                return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}
            self._move_cartesian(behind, target_yaw_rad=yaw, allow_contact_stall=True)
            self._move_cartesian(end, target_yaw_rad=yaw, max_steps=95, allow_contact_stall=True)
            self._move_cartesian(np.array([end[0], end[1], end[2] + z_lift]), target_yaw_rad=self._home_yaw, allow_contact_stall=True)
            self._move_cartesian(self._home_ee, target_yaw_rad=self._home_yaw, allow_contact_stall=True)
            if obj is not None:
                # Re-measure actual moved object pose from live depth (zero blind teleport!).
                self.observe_world()
            self._record_current_frame(force=True)
            return {"ok": True, "success": self.check_success(), "steps": self._total_steps}

        if name == "press":
            resolved = self._resolve_point(args, "label")
            if resolved is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            p, _ = resolved
            ax = self._unit_vec(args.get("axis", [0.0, 0.0, -1.0]), 3)
            if ax is None:
                return {"ok": False, "fault": {"kind": "InvalidTarget"}}
            depth_m = float(args.get("depth_m", 0.02))
            self._set_gripper(True, 8)
            reached, stalled = self._move_cartesian(p - ax * 0.12)
            if not reached:
                return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}
            self._move_cartesian(p + ax * depth_m, allow_contact_stall=True)
            self._move_cartesian(p - ax * 0.14, allow_contact_stall=True)
            self._move_cartesian(self._home_ee, target_yaw_rad=self._home_yaw, allow_contact_stall=True)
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
            reached, stalled = self._move_cartesian(np.array([p[0], p[1], p[2] + 0.14]), target_yaw_rad=start_yaw)
            if not reached:
                return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}
            self._move_cartesian(p, target_yaw_rad=start_yaw, allow_contact_stall=True)
            self._set_gripper(True, 16)
            # Rotate smoothly in increments so large angles (>90 deg) never wrap backward.
            n_seg = max(2, int(math.ceil(abs(angle_rad) / 0.6)))
            for k in range(1, n_seg + 1):
                seg_yaw = wrap_angle_rad(start_yaw + angle_rad * (k / n_seg))
                self._move_cartesian(p, target_yaw_rad=seg_yaw, max_steps=35, allow_contact_stall=True)
            self._set_gripper(False, 10)
            self._move_cartesian(np.array([p[0], p[1], p[2] + 0.16]), target_yaw_rad=self._home_yaw, allow_contact_stall=True)
            self._move_cartesian(self._home_ee, target_yaw_rad=self._home_yaw, allow_contact_stall=True)
            self._record_current_frame(force=True)
            return {"ok": True, "success": self.check_success(), "steps": self._total_steps}

        if name == "pull_articulated":
            resolved = self._resolve_point(args, "handle_label")
            if resolved is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            p, obj = resolved
            if args.get("pull_axis_hint") is None:
                return {"ok": False, "fault": {"kind": "InvalidTarget"}}
            ax = self._unit_vec(args["pull_axis_hint"], 3)
            if ax is None:
                return {"ok": False, "fault": {"kind": "InvalidTarget"}}
            dist = float(args.get("distance_m", 0.14))
            yaw = self._resolve_yaw(args.get("yaw_rad"), obj)
            self._set_gripper(False, 8)
            if args.get("approach_dir") is not None:
                ad = self._unit_vec(args["approach_dir"], 3)
                if ad is None:
                    return {"ok": False, "fault": {"kind": "InvalidTarget"}}
                pre = p - ad * 0.12
                reached, stalled = self._move_cartesian(
                    np.array([pre[0], pre[1], max(pre[2] + 0.12, self._table_z + 0.24)]), target_yaw_rad=yaw
                )
                if not reached:
                    return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}
                self._move_cartesian(pre, target_yaw_rad=yaw, allow_contact_stall=True)
            else:
                reached, stalled = self._move_cartesian(np.array([p[0], p[1], p[2] + 0.14]), target_yaw_rad=yaw)
                if not reached:
                    return {"ok": False, "fault": {"kind": "SweptCollision" if stalled else "UnreachablePose"}}
            self._move_cartesian(p, target_yaw_rad=yaw, allow_contact_stall=True)
            self._set_gripper(True, 18)
            self._move_cartesian(p + ax * dist, target_yaw_rad=yaw, max_steps=95, allow_contact_stall=True)
            self._set_gripper(False, 12)
            self._move_cartesian(self._ee_pos() + np.array([0.0, 0.0, 0.14]), target_yaw_rad=self._home_yaw, allow_contact_stall=True)
            self._move_cartesian(self._home_ee, target_yaw_rad=self._home_yaw, allow_contact_stall=True)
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
