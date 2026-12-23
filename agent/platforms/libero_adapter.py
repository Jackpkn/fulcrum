"""Platform Adapter (`Omega_libero`) running Fulcrum's C11/NEON RGB-D perception and verified skills on LIBERO."""

from __future__ import annotations

from agent.telemetry.control import command_sent

import argparse
import base64
import contextlib
import io
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image

from agent.episodic_memory import EpisodicMemoryGraph
from agent.platforms.arm_collision import check_swept_wrist_clearance
from agent.platforms.base import NativeRgbdPerception, PlatformAdapter, RgbdFrame, RobotProfile
from agent.platforms.contact_auditor import PerStepContactAuditor
from agent.platforms.env_perturbation import apply_env_perturbation, capture_render_base, parse_perturbation
from agent.platforms.fk_swept_guard import FkSweptClearanceGuard, slerp_rot
from agent.platforms.libero_contact_skills import (
    execute_press,
    execute_pull_articulated,
    execute_push,
    execute_twist,
    execute_unscrew,
)
from agent.platforms.libero_pick_skill import execute_pick, execute_tag_object
from agent.platforms.libero_place_skill import execute_carry_or_insert, execute_place
from agent.platforms.planner_bridge import plan_clear_transit_waypoints
from agent.platforms.rgbd_geometry import (
    build_ee_rot,
    draw_som_overlay,
    so3_rot_error,
    unproject_pixel_3d,
    wrap_angle_rad,
)
from agent.platforms.robosuite_compat import (
    bridge_gymnasium_for_libero,
    capture_masked_wrist_rgbd,
    capture_mujoco_rgbd,
    disable_offscreen_camera_observables,
    discover_mujoco_robot_profile,
    discover_scene_object_root_bodies,
    fingertip_reach_m,
    patch_robosuite_mujoco3_compat,
)
from agent.platforms.scene_change import Unmoved
from agent.platforms.tag_tracker import reconcile_tracked_tags
from agent.platforms.trajectory_profiler import (
    QuinticSlerpProfiler,
    build_blended_arc_points,
    payload_duration_scale,
)
from agent.scene_predicates import enrich_world_state
from agent.video_recorder import StreamingMp4Recorder, compose_side_by_side, stamp_hud

_bridge_gymnasium_for_libero = bridge_gymnasium_for_libero
_patch_robosuite_mujoco3_compat = patch_robosuite_mujoco3_compat


JOINT_LIMIT_MARGIN_RAD = 0.01  # a joint this close to its stop counts as pinned
REPOSTURE_DQ_PER_STEP = 0.05  # rad per control step (1 rad/s at 20 Hz) while recovering posture


class LiberoAdapter(PlatformAdapter):
    """LIBERO-Long / LIBERO-100 single-arm Franka Panda Platform Adapter (`Omega_libero`)."""

    success_at_any_step = False  # LIBERO's own rule; subclasses may skip this class's `__init__`

    VIDEO_TAG = "LIBERO-Long"  # suite name stamped on recorded frames
    # Index of the arm the skills drive (robosuite names: `robot{i}_`, `gripper{i}_`). Two-arm scenes
    # keep the idle arm(s) on a fixed hold via `_full_action`; `select_arm` swaps per-arm state in.
    _robot_index: int = 0
    _arm_slots: dict[int, dict[str, Any]] | None = None
    _holds: dict[int, dict[str, Any]] | None = None
    HOLD_GAIN_PER_M: float = 10.5  # OSC delta per metre of pose error (matches the reposture controller)
    HOLD_MAX_DPOS: float = 0.92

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
        perturb: str | None = None,
    ) -> None:
        try:
            bridge_gymnasium_for_libero()
            from libero.libero import benchmark, get_libero_path  # type: ignore[import-not-found]
            from libero.libero.envs import OffScreenRenderEnv  # type: ignore[import-not-found]
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "LIBERO is not installed in this Python environment. Install robosuite, bddl, "
                "torch, matplotlib, future, gymnasium, and LIBERO cleanly first."
            ) from exc

        patch_robosuite_mujoco3_compat()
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
        disable_offscreen_camera_observables(self._env.env)
        self._rgbd = NativeRgbdPerception()
        self._episodic = EpisodicMemoryGraph()
        self._fuse_wrist_depth = bool(fuse_wrist_depth)
        self._wrist_servo = bool(wrist_servo)
        self._tags: dict[str, dict[str, Any]] = {}
        self._tag_boxes: dict[str, tuple[int, int, int, int]] = {}  # pixel box each tag was built from
        self._last_clusters: list[dict[str, Any]] = []
        self._last_obs: dict[str, Any] = {}
        self._last_ov_frame: RgbdFrame | None = None
        self._unmoved = Unmoved()
        self._gripper_cmd = -1.0
        self._table_z = float("nan")
        self._total_steps = 0
        self._env_done = False
        self._home_ee = np.zeros(3, dtype=np.float64)
        self._home_yaw = 0.0
        self._held_rim_offset_xy = np.zeros(2, dtype=np.float64)
        self._held_label: str | None = None
        self._held_plate_scoop: tuple[float, float, float, np.ndarray] | None = None
        self._held_rolling = False
        self._held_payload_mass_kg = 0.0
        self._held_half_extents: list[float] | None = None
        self._held_initial_jaw_w = 0.0
        self._held_bottom_below_ee: float | None = None
        self._mid_transit_slip = False
        self._active_support_labels: set[str] = set()
        self._held_audit_phys_target: str | None = None
        self._fk_guard: FkSweptClearanceGuard | None = None
        self._contact_auditor: PerStepContactAuditor | None = None
        self._active_skill = "init"
        self._record_stride = max(1, int(record_stride))
        self._record_cam_size = min(256, int(camera_size))
        self._last_preview_write_t = 0.0
        self._live_preview_path = Path(live_preview_path) if live_preview_path else None
        rec_fps = max(1, round(20 / self._record_stride))
        self._recorder: StreamingMp4Recorder | None = (
            StreamingMp4Recorder(record_path, fps=rec_fps, live_preview_path=self._live_preview_path)
            if record_path
            else None
        )
        self._saved_video: dict[str, Any] | None = None
        self._grip_site_id = self._env.env.sim.model.site_name2id(self._grip_site_name(0))
        if self._grip_site_id < 0:
            raise RuntimeError("Missing 'gripper0_grip_site' in LIBERO MuJoCo model")
        self._finger_qpos_adrs: list[int] = []
        self._profile: RobotProfile | None = None
        # Env-side robustness perturbation (None = standard LIBERO init). Applied in reset() only.
        self._perturb = parse_perturbation(perturb)
        self._perturb_info: dict[str, Any] = {}
        self._render_base = capture_render_base(self._env.env.sim) if self._perturb is not None else None
        self.reset()

    @property
    def profile(self) -> RobotProfile:
        if self._profile is None:
            raise RuntimeError("LiberoAdapter profile not initialized; call reset() first.")
        return self._profile

    @property
    def task_language(self) -> str:
        return str(self._task.language)

    @property
    def total_steps(self) -> int:
        return self._total_steps

    @property
    def contact_auditor(self) -> PerStepContactAuditor | None:
        """Per-step whole-arm contact auditor, or `None` when no auditor is attached to the sim."""
        return self._contact_auditor

    @property
    def episodic_memory(self) -> EpisodicMemoryGraph:
        return self._episodic

    def _discover_robot_profile(self, suite_name: str) -> RobotProfile:
        prof, adrs = discover_mujoco_robot_profile(
            self._env.env.sim,
            self._env.env.robots,
            self._grip_site_id,
            f"libero_panda:{suite_name}:{self._task.name}",
            self._ee_pos(),
            **self._profile_kwargs(),
        )
        self._finger_qpos_adrs = adrs
        return prof

    @staticmethod
    def _grip_site_name(idx: int) -> str:
        return f"gripper{idx}_grip_site"

    def _wrist_cam(self) -> str:
        return f"robot{self._robot_index}_eye_in_hand"

    def _profile_kwargs(self) -> dict[str, Any]:
        """Per-arm discovery arguments: single-arm scenes keep the unfiltered search (unchanged)."""
        if len(self._env.env.robots) == 1:
            return {}
        return {"robot_index": self._robot_index, "finger_prefix": f"gripper{self._robot_index}_"}

    def _robot(self) -> Any:
        return self._env.env.robots[self._robot_index]

    def _arm_site_pose(self, idx: int, site_id: int) -> tuple[np.ndarray, np.ndarray]:
        sim = self._env.env.sim
        pos = np.asarray(sim.data.site_xpos[site_id], dtype=np.float64).copy()
        rot = np.asarray(sim.data.site_xmat[site_id], dtype=np.float64).reshape(3, 3).copy()
        return pos, rot

    def _init_arm_slots(self, indices: list[int]) -> None:
        """Two-arm scenes: record each arm's grip site, fingers, and hold pose at its home (reset) pose."""
        self._arm_slots = {}
        self._holds = {}
        self._kp_base = {}
        for idx in indices:
            site = int(self._env.env.sim.model.site_name2id(self._grip_site_name(idx)))
            if site < 0:
                raise RuntimeError(f"Missing '{self._grip_site_name(idx)}' in the two-arm MuJoCo model")
            pos, rot = self._arm_site_pose(idx, site)
            self._holds[idx] = {"pos": pos, "rot": rot, "grip": -1.0}
            self._arm_slots[idx] = {"grip_site_id": site, "finger_qpos_adrs": [], "fk_guard": None, "contact_auditor": None, "gripper_cmd": -1.0}

    def _save_arm_state(self) -> dict[str, Any]:
        return {
            "grip_site_id": self._grip_site_id,
            "finger_qpos_adrs": self._finger_qpos_adrs,
            "fk_guard": self._fk_guard,
            "contact_auditor": self._contact_auditor,
            "gripper_cmd": self._gripper_cmd,
        }

    def select_arm(self, idx: int) -> None:
        """Make arm `idx` the one the skills drive. The arm it leaves holds where it stands (pose and gripper)."""
        if idx == self._robot_index:
            return
        if self._arm_slots is None or idx not in self._arm_slots:
            raise ValueError(f"arm {idx} is not part of this scene")
        prev = self._robot_index
        self._arm_slots[prev] = self._save_arm_state()
        if not self._holds[prev].get("pinned"):
            pos, rot = self._arm_site_pose(prev, self._grip_site_id)
            self.set_hold(prev, pos, rot, self._gripper_cmd)
        slot = self._arm_slots[idx]
        self._robot_index = idx
        for k in self._holds:
            self._apply_arm_kp(k, None if k == idx else self._holds[k].get("kp"))
        self._grip_site_id = int(slot["grip_site_id"])
        self._finger_qpos_adrs = list(slot["finger_qpos_adrs"])
        self._fk_guard = slot["fk_guard"]
        self._contact_auditor = slot["contact_auditor"]
        self._gripper_cmd = float(slot["gripper_cmd"])

    def set_driven_stiffness(self, kp: float | None) -> None:
        """Stiffen (or restore, with `None`) the task-space gain of the arm the skills drive, critically damped."""
        self._apply_arm_kp(self._robot_index, kp)

    def _apply_arm_kp(self, idx: int, kp: float | None) -> None:
        """Set arm `idx`'s task-space stiffness (critically damped); `None` restores its controller's base gains."""
        ctrl = self._env.env.robots[idx].controller
        base = self._kp_base.setdefault(idx, (np.array(ctrl.kp, dtype=np.float64), np.array(ctrl.kd, dtype=np.float64)))
        if kp is None:
            ctrl.kp, ctrl.kd = base[0].copy(), base[1].copy()
            return
        scale = float(kp) / float(base[0][0])
        ctrl.kp = np.full_like(base[0], float(kp))
        ctrl.kd = base[1] * math.sqrt(scale)

    def set_hold(self, idx: int, pos: np.ndarray, rot: np.ndarray, grip: float, *, pin: bool = False, kp: float | None = None) -> None:
        """Fix an idle arm's target pose: every step it is driven back to this pose (P-hold).

        A `pin`ned hold (e.g. a grasp pose) is kept when the arm is later released; an unpinned hold is
        refreshed to wherever the arm stands when it stops being driven.
        """
        if self._holds is None or idx not in self._holds:
            raise ValueError(f"arm {idx} has no hold slot")
        self._holds[idx] = {
            "pos": np.asarray(pos, dtype=np.float64).copy(),
            "rot": np.asarray(rot, dtype=np.float64).copy(),
            "grip": float(grip),
            "pinned": bool(pin),
            "kp": kp,
        }

    def _full_action(self, action: np.ndarray) -> np.ndarray:
        """Expand the driven arm's 7-dim command to the env's action. Single-arm envs pass through unchanged."""
        n_arms = len(self._env.env.robots)
        if n_arms == 1:
            return action
        per = 7
        full = np.zeros(per * n_arms, dtype=np.float64)
        full[per * self._robot_index : per * self._robot_index + per] = action
        for idx, hold in (self._holds or {}).items():
            if idx == self._robot_index:
                continue
            site = int(self._arm_slots[idx]["grip_site_id"])
            pos, rot = self._arm_site_pose(idx, site)
            full[per * idx : per * idx + per] = np.array([*self._hold_command(hold["pos"], hold["rot"], pos, rot), hold["grip"]])
        return full

    def _hold_command(self, target_pos: np.ndarray, target_rot: np.ndarray, pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        """OSC delta command (6) driving a hand back to a fixed pose: the P-hold idle arms use."""
        raw = (np.asarray(target_pos) - pos) * self.HOLD_GAIN_PER_M
        n = float(np.linalg.norm(raw))
        dpos = raw * (self.HOLD_MAX_DPOS / n) if n > self.HOLD_MAX_DPOS else raw
        drot = np.clip(so3_rot_error(target_rot, rot) * 2.6, -0.72, 0.72)
        return np.array([*dpos, *drot], dtype=np.float64)

    def _clear_held_state(self) -> None:
        self._held_rim_offset_xy = np.zeros(2, dtype=np.float64)
        self._held_label = None
        self._held_plate_scoop = None
        self._held_rolling = False
        self._held_payload_mass_kg = 0.0
        self._held_half_extents = None
        self._held_initial_jaw_w = 0.0
        self._held_bottom_below_ee = None
        self._mid_transit_slip = False

    def _jaw_width_m(self) -> float:
        qpos = self._env.env.sim.data.qpos
        return float(sum(abs(float(qpos[adr])) for adr in self._finger_qpos_adrs))

    def reset(self) -> dict[str, Any]:
        self._env.reset()
        self._last_obs = self._env.set_init_state(self._init_states[self._init_idx])
        if self._perturb is not None:
            self._perturb_info = self._apply_perturbation()
        zero = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
        for _ in range(20):
            self._last_obs, _, _, _ = self._env.step(zero)
        self._gripper_cmd = -1.0
        self._total_steps = 0
        self._env_done = False
        self.success_at_any_step = False
        self._tags.clear()
        self._episodic.reset()
        self._clear_held_state()
        self._active_support_labels = set()
        self._held_audit_phys_target = None
        self._fk_guard = FkSweptClearanceGuard(self._env.env.sim, self._grip_site_id)
        obj_roots = discover_scene_object_root_bodies(self._env.env.sim, self._grip_site_id)
        self._contact_auditor = PerStepContactAuditor(self._env.env.sim, self._grip_site_id, obj_roots)
        self._contact_auditor.reset()
        self._contact_auditor.snapshot_baseline_contacts()

        self._home_ee = self._ee_pos().copy()
        self._home_yaw = self._ee_yaw()
        suite_name = str(getattr(self._suite, "name", "libero"))
        self._profile = self._discover_robot_profile(suite_name)
        obs = self.observe_world()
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

    def _apply_perturbation(self) -> dict[str, Any]:
        robot = self._env.env.robots[0]
        sim = self._env.env.sim
        return apply_env_perturbation(
            sim,
            self._perturb,  # type: ignore[arg-type]
            base=self._render_base,  # type: ignore[arg-type]
            object_roots=discover_scene_object_root_bodies(sim, self._grip_site_id),
            robot_joint_names=list(robot.robot_joints),
            robot_qpos_idx=[int(i) for i in robot._ref_joint_pos_indexes],
            init_state_idx=self._init_idx,
        )

    def _ee_pos(self) -> np.ndarray:
        return np.asarray(self._last_obs[f"robot{self._robot_index}_eef_pos"], dtype=np.float64)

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
            now = time.monotonic()
            if (now - self._last_preview_write_t) < 0.16:
                return
            self._last_preview_write_t = now
        rsize = self._record_cam_size
        ov = self._render_rgb_only("agentview", rsize)
        wr = self._render_rgb_only(self._wrist_cam(), rsize)
        frame = compose_side_by_side(ov, wr)
        ok = self.check_success()
        suite_tag = "YCB-Real-16k" if getattr(self._suite, "name", "") == "ycb_real_16k" else self.VIDEO_TAG
        title = f"{suite_tag} | {self.task_language}"
        ee = self._ee_pos()
        sim_s = self._total_steps / 20.0
        sub = f"t={sim_s:5.1f}s (1x) | step={self._total_steps} | skill={self._active_skill} | ee=[{ee[0]:+.3f},{ee[1]:+.3f},{ee[2]:+.3f}]"
        badge = "PASS" if ok else "LIVE"
        badge_ok = True if ok else None
        if self._recorder is not None:
            for _ in range(max(1, repeat)):
                self._recorder.write_frame(frame, title=title, subtitle=sub, badge=badge, badge_ok=badge_ok)
        elif self._live_preview_path is not None:
            stamped = stamp_hud(frame, title=title, subtitle=sub, badge=badge, badge_ok=badge_ok)
            tmp = self._live_preview_path.with_suffix(".tmp.jpg")
            Image.fromarray(stamped).save(tmp, format="JPEG", quality=85)
            os.replace(tmp, self._live_preview_path)

    def _is_mid_transit_slip(self) -> bool:
        if self._gripper_cmd <= 0.0 or self._held_label is None or self._held_initial_jaw_w <= 0.0:
            return False
        init_w = float(self._held_initial_jaw_w)
        thresh = max(0.0012, 0.22 * init_w) if init_w > 0.008 else min(0.0005, 0.28 * init_w)
        return self._jaw_width_m() < thresh

    def _get_fk_guard(self) -> FkSweptClearanceGuard:
        if self._fk_guard is None:
            self._fk_guard = FkSweptClearanceGuard(self._env.env.sim, self._grip_site_id)
        return self._fk_guard

    def _all_arm_capsules(self, *, include_fingers: bool = False) -> np.ndarray:
        """Live collision capsules of every arm in the scene (the driven one first): the robot's own geometry,
        to remove from depth before measuring objects that another arm may be touching."""
        caps = [self._get_fk_guard().live_capsules(include_fingers=include_fingers)[0]]
        for idx, slot in (self._arm_slots or {}).items():
            if idx == self._robot_index:
                continue
            if slot.get("fk_guard") is None:
                slot["fk_guard"] = FkSweptClearanceGuard(self._env.env.sim, int(slot["grip_site_id"]))
            caps.append(slot["fk_guard"].live_capsules(include_fingers=include_fingers)[0])
        return np.concatenate(caps, axis=0)

    def _resolve_audit_label(self, tag_label: str | None, fallback_xyz: Any = None) -> str | None:
        if self._contact_auditor is None or (tag_label is None and fallback_xyz is None):
            return tag_label
        xyz = fallback_xyz
        if xyz is None and tag_label is not None and tag_label in self._tags:
            xyz = self._tags[tag_label].get("pos_world")
        return self._contact_auditor.resolve_physical_object(tag_label, xyz)

    def _set_audit_context(
        self,
        *,
        active_target: str | None,
        active_supports: set[str] | None = None,
        phase: str = "transit",
        target_xyz: Any = None,
    ) -> None:
        if self._contact_auditor is None:
            return
        if active_target is None and target_xyz is None:
            phys_target = None
            if phase == "idle":
                self._held_audit_phys_target = None
        elif phase in ("carry", "touchdown", "retract") and self._held_audit_phys_target:
            phys_target = self._held_audit_phys_target
        else:
            phys_target = self._resolve_audit_label(active_target, target_xyz)
            if phase in ("approach", "scoop_slide", "grasp_close") and phys_target is not None:
                self._held_audit_phys_target = phys_target
        phys_supports: set[str] | None = None
        if active_supports is not None:
            phys_supports = {r for s in active_supports if (r := self._resolve_audit_label(s)) is not None}
        self._contact_auditor.set_context(active_target=phys_target, active_supports=phys_supports, phase=phase)

    def _step_env(self, action: np.ndarray) -> bool:
        if self._env_done or bool(getattr(self._env.env, "done", False)):
            self._env_done = True
            return False
        if getattr(self, "_motion_session", None) is not None:
            action = self._motion_session.before_step(action)
        command_sent()
        self._last_obs, _, goal_holds, _ = self._env.step(self._full_action(action))
        # Scoring only: LIBERO's own evaluation ends an episode at the first step where the goal holds.
        self.success_at_any_step = self.success_at_any_step or bool(goal_holds)
        self._total_steps += 1
        if self._contact_auditor is not None:
            self._contact_auditor.audit_step(self._total_steps)
        # bddl_base_domain.step() overwrites `done` with `_check_success()`, NOT horizon.
        # Only terminate mid-skill on robosuite's true horizon flag `env.done` so gripper
        # release and full retract-to-home always complete cleanly on video.
        self._env_done = bool(getattr(self._env.env, "done", False))
        self._record_current_frame()
        return not self._env_done

    def save_video(self) -> dict[str, Any]:
        if self._recorder is None:
            saved = getattr(self, "_saved_video", None)
            return dict(saved) if saved is not None else {"recording": False}
        self._record_current_frame(force=True, repeat=12 if self.check_success() else 4)
        info = self._recorder.close()
        self._recorder = None
        if info.get("exists"):
            self._saved_video = dict(info)
        return info

    def capture_rgbd(self, camera: str = "agentview", width: int = 384, height: int = 384) -> RgbdFrame:
        return capture_mujoco_rgbd(self._env.env.sim, camera, width, height, self._cam_size)

    def _capture_masked_wrist_rgbd(self) -> RgbdFrame:
        return capture_masked_wrist_rgbd(self._env.env.sim, self._grip_site_id, self._cam_size, self._wrist_cam())

    def observe_world(self) -> dict[str, Any]:
        frame = self.capture_rgbd("agentview", self._cam_size, self._cam_size)
        self._last_ov_frame = frame
        table_z, clusters = self._rgbd.extract_clusters(
            frame,
            self._profile,  # type: ignore[arg-type]
            stride_px=2,
            voxel_size_m=0.007,
        )
        if self._fuse_wrist_depth and self._profile is not None and self._wrist_cam() in self._profile.cameras:
            wr_frame = self._capture_masked_wrist_rgbd()
            cur_caps, _, _ = self._get_fk_guard().live_capsules()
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

        jaw_w = self._jaw_width_m()
        objects_out, matched_labels = reconcile_tracked_tags(
            self._tags,
            clusters,
            held_label=self._held_label,
            jaw_width_m=jaw_w,
            frame=frame,
        )
        still = self._unmoved.update(self._tags, frame, self._all_arm_capsules(include_fingers=True), table_z)
        for label, meta in self._tags.items():
            meta["unmoved"] = label in still
            if label in still:
                meta["pos_world"] = still[label]
        objects_out = [
            {**o, "unmoved": True, "pos_world": still[o["label"]]} if o["label"] in still else o for o in objects_out
        ]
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
        frame = self._last_ov_frame or self.capture_rgbd("agentview", self._cam_size, self._cam_size)
        out: list[dict[str, Any]] = []
        for pt in points_uv:
            res = unproject_pixel_3d(frame, float(pt[0]), float(pt[1]))
            out.append(res if res is not None else {"pixel_uv": [pt[0], pt[1]], "error": "invalid_depth"})
        return out

    def render_som_views_b64(self) -> tuple[str, str, list[dict[str, Any]]]:
        ov = self.capture_rgbd("agentview", self._cam_size, self._cam_size)
        self._last_ov_frame = ov
        wr = self.capture_rgbd(self._wrist_cam(), self._cam_size, self._cam_size)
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
        check_mid_transit_slip: bool = False,
    ) -> tuple[bool, bool]:
        """Cartesian move; if it ends short with a joint pinned at its limit, recover the posture once and retry.

        A stall with a joint at its limit is a posture trap, not a contact: the hand cannot close the last few
        centimetres without the elbow moving, so it is recovered before a stall is reported as a collision.
        """
        kw = {
            "target_yaw_rad": target_yaw_rad, "target_tilt_deg": target_tilt_deg,
            "target_tilt_dir_rad": target_tilt_dir_rad, "max_steps": max_steps, "tol_m": tol_m,
            "allow_contact_stall": allow_contact_stall, "min_steps_before_stall": min_steps_before_stall,
            "max_step_speed": max_step_speed, "check_mid_transit_slip": check_mid_transit_slip,
        }  # fmt: skip
        reached, stalled = self._track_cartesian(target_xyz, **kw)
        if reached or self._env_done or not self._arm_at_joint_limit():
            return reached, stalled
        if not self._reposture(target_xyz, target_yaw_rad, target_tilt_deg, target_tilt_dir_rad):
            return reached, stalled
        return self._track_cartesian(target_xyz, **kw)

    def _arm_at_joint_limit(self) -> bool:
        sim = self._env.env.sim
        robot = self._robot()
        q = sim.data.qpos[robot._ref_joint_pos_indexes]
        lim = np.array([sim.model.jnt_range[sim.model.joint_name2id(j)] for j in robot.robot_joints])
        return bool(np.any(np.minimum(q - lim[:, 0], lim[:, 1] - q) < JOINT_LIMIT_MARGIN_RAD))

    def _fingertip_reach_m(self) -> float:
        """Fingertip reach past the grip point (robot model), measured once."""
        cached = getattr(self, "_fingertip_reach_cache", None)
        if cached is None:
            if self._grip_site_id < 0:
                return 0.0
            cached = fingertip_reach_m(self._env.env.sim, self._grip_site_id)
            self._fingertip_reach_cache = cached
        return cached

    def _arm_controller(self) -> Any:
        """The arm's OSC controller (robosuite 1.4 keeps one per robot; RoboCasa overrides for 1.5's per-part ones)."""
        return self._robot().controller

    def _reposture(
        self, target_xyz: np.ndarray, yaw: float | None, tilt_deg: float | None, tilt_dir: float
    ) -> bool:
        """Leave a joint-limit trap: follow (Rust-planned) joint-space path into the IK solution for the
        target seeded from the nominal posture, tracking each sample's FK pose with the controller's
        null-space posture target moved along the same path."""
        guard = self._get_fk_guard()
        controller = self._arm_controller()
        nominal = np.array(controller.initial_joint, dtype=np.float64)
        q_now, _ = guard._live_q()
        use_yaw = yaw if yaw is not None else self._ee_yaw()
        rot = build_ee_rot(use_yaw, float(tilt_deg or 0.0), float(tilt_dir))
        path = guard.mirror.reposture_path(q_now, nominal, np.asarray(target_xyz, dtype=np.float64), rot, REPOSTURE_DQ_PER_STEP)
        if not path:
            return False
        try:
            for q_k, p_k, r_k in path:
                controller.initial_joint = q_k
                raw_d = (p_k - self._ee_pos()) * 10.5
                n_d = float(np.linalg.norm(raw_d))
                delta = raw_d * (0.92 / n_d) if n_d > 0.92 else raw_d
                drot = np.clip(so3_rot_error(r_k, self._ee_rot()) * 2.6, -0.72, 0.72)
                if not self._step_env(np.array([*delta, *drot, self._gripper_cmd], dtype=np.float64)):
                    return False
        finally:
            controller.initial_joint = nominal
        return not self._arm_at_joint_limit()

    def _track_cartesian(
        self,
        target_xyz: np.ndarray,
        *,
        target_yaw_rad: float | None,
        target_tilt_deg: float | None,
        target_tilt_dir_rad: float,
        max_steps: int,
        tol_m: float,
        allow_contact_stall: bool,
        min_steps_before_stall: int,
        max_step_speed: float | None,
        check_mid_transit_slip: bool,
    ) -> tuple[bool, bool]:
        prof = self.profile
        ws_min = np.asarray(prof.workspace_min_m, dtype=np.float64) - np.array([0.10, 0.10, 0.06])
        ws_max = np.asarray(prof.workspace_max_m, dtype=np.float64) + np.array([0.12, 0.12, 0.40])
        if np.any(target_xyz < ws_min) or np.any(target_xyz > ws_max):
            return False, False

        start_rot = self._ee_rot()
        r_des: np.ndarray | None = None
        if target_tilt_deg is not None:
            use_yaw = target_yaw_rad if target_yaw_rad is not None else self._ee_yaw()
            r_des = build_ee_rot(use_yaw, float(target_tilt_deg), float(target_tilt_dir_rad))

        pscale = payload_duration_scale(self._held_payload_mass_kg)
        ramp_steps = max(4, int(round(5.0 * pscale)))
        rot_slerp_steps = max(8, int(round(14.0 * pscale)))
        slow = min(pscale, 1.25)  # the speed caps below divide by this; the step budget must grow with it
        budget = int(round(max_steps * slow))
        eff_steps = max(budget, int(round(145 * slow))) if r_des is not None else budget

        prev_pos = self._ee_pos()
        prev_rot = start_rot
        stall_cnt = 0
        for step_idx in range(eff_steps):
            if self._env_done:
                return False, False
            if check_mid_transit_slip and step_idx >= 3 and self._is_mid_transit_slip():
                self._mid_transit_slip = True
                return False, False

            cur = self._ee_pos()
            cur_rot = self._ee_rot()
            err = target_xyz - cur
            pos_err = float(np.linalg.norm(err))
            if r_des is not None:
                r_ref = slerp_rot(start_rot, r_des, min(1.0, (step_idx + 1) / float(rot_slerp_steps)))
                rot_vec_ref = so3_rot_error(r_ref, cur_rot)
                rot_err = float(np.linalg.norm(so3_rot_error(r_des, cur_rot)))
                drot = np.clip(rot_vec_ref * 2.6, -0.72, 0.72)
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
                step_idx >= max(min_steps_before_stall, ramp_steps + 2)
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

            tau_ramp = min(1.0, (step_idx + 1) / float(ramp_steps))
            s_ramp = 0.25 + 0.75 * (10.0 * (tau_ramp**3) - 15.0 * (tau_ramp**4) + 6.0 * (tau_ramp**5))
            if max_step_speed is not None or self._held_plate_scoop is not None:
                base_spd = float(max_step_speed) if max_step_speed is not None else (0.38 / min(pscale, 1.22))
                spd = base_spd * s_ramp
                raw_d = err * 8.0
                n_d = float(np.linalg.norm(raw_d))
                delta = (raw_d * (spd / n_d)) if n_d > spd else raw_d
            else:
                cap = (0.92 / slow) * s_ramp
                raw_d = err * 10.5
                n_d = float(np.linalg.norm(raw_d))
                delta = (raw_d * (cap / n_d)) if n_d > cap else raw_d
            action = np.array([delta[0], delta[1], delta[2], drot[0], drot[1], drot[2], self._gripper_cmd], dtype=np.float64)
            if not self._step_env(action):
                return False, False
        final_err = float(np.linalg.norm(target_xyz - self._ee_pos()))
        return final_err <= tol_m * 1.5, False

    def _move_blended_waypoints(
        self,
        waypoints: list[np.ndarray],
        *,
        target_yaw_rad: float | None = None,
        target_tilt_deg: float | None = None,
        target_tilt_dir_rad: float = 0.0,
        exclude_labels: list[str] | None = None,
        payload_local: list[tuple[np.ndarray, np.ndarray, float]] | None = None,
        tol_m: float = 0.014,
        check_mid_transit_slip: bool = False,
    ) -> tuple[bool, bool]:
        if not waypoints:
            return True, False
        cur_p = self._ee_pos()
        cur_r = self._ee_rot()
        use_yaw = target_yaw_rad if target_yaw_rad is not None else self._ee_yaw()
        end_r = build_ee_rot(use_yaw, float(target_tilt_deg or 0.0), float(target_tilt_dir_rad))

        if len(waypoints) >= 2 and self._last_ov_frame is not None:
            arc_pts = build_blended_arc_points([cur_p, *waypoints], blend_radius_m=0.042)
            fk_arc = self._get_fk_guard().check_so3_trajectory(
                self._rgbd,
                self._last_ov_frame,
                self.profile,
                table_z=self._table_z,
                waypoints_pos=arc_pts,
                rot_start=cur_r,
                rot_end=end_r,
                tags=self._tags,
                clusters=self._last_clusters,
                exclude_labels=exclude_labels,
                payload_local=payload_local,
                n_samples=8,
                min_clearance_m=0.008,
            )
            if fk_arc.get("ok"):
                profiler = QuinticSlerpProfiler(
                    arc_pts,
                    cur_r,
                    end_r,
                    nominal_speed_m_s=0.38 if self._held_plate_scoop is not None else 0.52,
                    payload_mass_kg=self._held_payload_mass_kg,
                )
                for step_idx in range(profiler.horizon_steps):
                    if self._env_done:
                        return False, False
                    if check_mid_transit_slip and step_idx >= 3 and self._is_mid_transit_slip():
                        self._mid_transit_slip = True
                        return False, False
                    p_ref, v_ref, r_ref = profiler.sample(step_idx)
                    cur = self._ee_pos()
                    crot = self._ee_rot()
                    raw_d = (p_ref - cur) * 8.5 + v_ref * 0.65
                    n_d = float(np.linalg.norm(raw_d))
                    cap = 0.42 if self._held_plate_scoop is not None else 0.88
                    delta = (raw_d * (cap / n_d)) if n_d > cap else raw_d
                    drot = np.clip(so3_rot_error(r_ref, crot) * 2.6, -0.72, 0.72)
                    if not self._step_env(
                        np.array([delta[0], delta[1], delta[2], drot[0], drot[1], drot[2], self._gripper_cmd], dtype=np.float64)
                    ):
                        return False, False
                return self._move_cartesian(
                    waypoints[-1],
                    target_yaw_rad=target_yaw_rad,
                    target_tilt_deg=target_tilt_deg,
                    target_tilt_dir_rad=target_tilt_dir_rad,
                    max_steps=45,
                    tol_m=tol_m,
                    allow_contact_stall=self._held_plate_scoop is not None,
                    check_mid_transit_slip=check_mid_transit_slip,
                )

        for wp in waypoints:
            reached, stalled = self._move_cartesian(
                wp,
                target_yaw_rad=target_yaw_rad,
                target_tilt_deg=target_tilt_deg,
                target_tilt_dir_rad=target_tilt_dir_rad,
                max_steps=145 if self._held_plate_scoop is not None else 75,
                tol_m=tol_m,
                allow_contact_stall=self._held_plate_scoop is not None,
                min_steps_before_stall=105 if self._held_plate_scoop is not None else 0,
                max_step_speed=0.35 if self._held_plate_scoop is not None else None,
                check_mid_transit_slip=check_mid_transit_slip,
            )
            if not reached and not (self._held_plate_scoop is not None and stalled):
                return False, stalled
        return True, False

    def _set_gripper(self, closed: bool, settle_steps: int = 16) -> None:
        self._gripper_cmd = 1.0 if closed else -1.0
        if self._arm_slots is None:
            action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self._gripper_cmd], dtype=np.float64)
            for _ in range(settle_steps):
                if not self._step_env(action):
                    break
            return
        # Two-arm scenes: a zero OSC delta re-targets the current pose every step (no stiffness, only damping),
        # and the other arm loads this hand through the object they both touch, so the hand would drift while
        # the jaws move. Hold the pose the grip started from instead.
        site = self._grip_site_id
        pos0, rot0 = self._arm_site_pose(self._robot_index, site)
        for _ in range(settle_steps):
            pos, rot = self._arm_site_pose(self._robot_index, site)
            cmd = self._hold_command(pos0, rot0, pos, rot)
            if not self._step_env(np.array([*cmd, self._gripper_cmd], dtype=np.float64)):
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
        sim = self._env.env.sim
        cid = sim.model.camera_name2id("agentview")
        cpos = np.asarray(sim.data.cam_xpos[cid], dtype=np.float64)
        return self._unit_vec(pt_xyz[:2] - cpos[:2], 2)

    def _camera_axes_xy(self, camera: str = "agentview") -> tuple[np.ndarray, np.ndarray]:
        """Return horizontal `(right_u, front_u)` unit vectors in world XY derived live from `cam_xmat`."""
        sim = self._env.env.sim
        cid = sim.model.camera_name2id(camera)
        if cid < 0:
            raise RuntimeError(f"Camera {camera!r} not found in MuJoCo model")
        cmat = np.asarray(sim.data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
        right_u = self._unit_vec(cmat[:2, 0], 2)
        front_u = self._unit_vec(cmat[:2, 2], 2)
        if right_u is None or front_u is None:
            raise RuntimeError(f"Degenerate horizontal axes for camera {camera!r}")
        return right_u, front_u

    def _select_clear_rim_dir(self, center_xy: np.ndarray, radius_m: float) -> np.ndarray:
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
            raw_yaw = wrap_angle_rad(ang)
            alt_yaw = wrap_angle_rad(ang + math.pi)
            yaw_cost = min(abs(wrap_angle_rad(raw_yaw - self._home_yaw)), abs(wrap_angle_rad(alt_yaw - self._home_yaw)))
            score = min(min_clear, 0.20) - 0.015 * yaw_cost
            if score > best_score:
                best_score = score
                best_u = u
        return best_u

    def _select_neighbor_clear_yaw(self, center_xy: np.ndarray) -> float | None:
        nearest_u: np.ndarray | None = None
        nearest_gap = 0.14
        for cl in self._last_clusters:
            cxy = np.asarray(cl["centroid"][:2], dtype=np.float64)
            vec = center_xy[:2] - cxy
            dist = float(np.linalg.norm(vec))
            if dist < 0.035:
                continue
            r_cl = max(float(cl["half_extents"][0]), float(cl["half_extents"][1]))
            gap = dist - r_cl
            if gap < nearest_gap:
                nearest_gap = gap
                nearest_u = vec / dist
        if nearest_u is None:
            return None
        tang_yaw = wrap_angle_rad(math.atan2(float(nearest_u[1]), float(nearest_u[0])) + 0.5 * math.pi)
        alt_yaw = wrap_angle_rad(tang_yaw + math.pi)
        return tang_yaw if abs(wrap_angle_rad(tang_yaw - self._home_yaw)) <= abs(wrap_angle_rad(alt_yaw - self._home_yaw)) else alt_yaw

    def _resolve_yaw(self, yaw_arg: Any, obj: dict[str, Any] | None = None) -> float | None:
        if yaw_arg is None:
            return None
        if isinstance(yaw_arg, str) and yaw_arg.lower() == "auto":
            if obj is None and self._held_label is not None:
                obj = self._tags.get(self._held_label)
            if obj is None:
                return self._ee_yaw()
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
            guard=self._get_fk_guard(),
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
            result = execute_tag_object(self, args)
            if args.get("box_uv") is not None and result.get("ok"):
                self._tag_boxes[str(args.get("label", ""))] = tuple(int(round(float(v))) for v in args["box_uv"])
            return result
        if name == "pick":
            return execute_pick(self, args)
        if name == "place":
            return execute_place(self, args)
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
            return execute_carry_or_insert(self, name, args)
        if name == "push":
            return execute_push(self, args)
        if name == "press":
            return execute_press(self, args)
        if name == "twist":
            return execute_twist(self, args)
        if name == "pull_articulated":
            return execute_pull_articulated(self, args)
        if name == "unscrew":
            return execute_unscrew(self, args)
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
