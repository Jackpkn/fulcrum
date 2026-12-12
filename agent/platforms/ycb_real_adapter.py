"""Real-World Scanned YCB (`google_16k`) Physical Manipulation Adapter (`YcbRealAdapter`).

Runs Fulcrum's pure RGB-D C11/NEON perception (`libfulcrum_memory.dylib`), `mj_kinematics` `SO(3)`
swept-volume clearance guard, minimum-jerk SLERP trajectory profiler, and per-step whitelisted
`sim.data.contact` auditor on official Yale-CMU-Berkeley 3D laser-scanned meshes:
  - `011_banana` (curved non-convex C-arc whose OBB centroid lies 32.4 mm in empty air)
  - `017_orange` (organic rolling spheroid requiring centered grasp + zero-drop dish touchdown)
  - `029_plate` x2 (26.0 cm thin-lip concave dinner plates requiring oblique `SO(3)` bevel-scoop
    pinching and concentric foot-ring nesting)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from agent.episodic_memory import EpisodicMemoryGraph
from agent.platforms.base import NativeRgbdPerception, RgbdFrame, RobotProfile
from agent.platforms.contact_auditor import PerStepContactAuditor
from agent.platforms.fk_swept_guard import FkSweptClearanceGuard
from agent.platforms.libero_adapter import LiberoAdapter
from agent.platforms.robosuite_compat import (
    bridge_gymnasium_for_libero,
    disable_offscreen_camera_observables,
    patch_robosuite_mujoco3_compat,
)
from agent.platforms.ycb_assets import PreparedYcbAsset, ensure_ycb_asset, write_robosuite_ycb_xml
from agent.video_recorder import StreamingMp4Recorder

YcbTaskName = str

TASK_DESCRIPTIONS: dict[str, str] = {
    "plate_stack": "Stack the second ceramic plate concentrically onto the base plate.",
    "banana_to_plate": "Pick up the curved banana and place it onto the plate.",
    "orange_to_plate": "Pick up the rolling orange and place it inside the plate without rolling off.",
    "stack_plates_and_pack_fruit": (
        "Stack the second plate concentrically onto the base plate, then put both the curved banana "
        "and the rolling orange onto the stacked plates with zero unintended contacts."
    ),
}


@dataclass(frozen=True)
class _SpawnSlot:
    name: str
    ycb_id: str
    anchor_xy_rad: tuple[float, float, float] | None  # None: uniform random spawn, radius from the scan


@dataclass(frozen=True)
class YcbSceneTask:
    """Data-driven real-object task: which scans to spawn and which `item` must rest on which `support`."""

    language: str
    objects: tuple[tuple[str, str], ...]  # (instance name, ycb_id)
    goals: tuple[tuple[str, str], ...]  # (item, support)


SCENE_TASKS: dict[str, YcbSceneTask] = {
    "fruit_to_bowl": YcbSceneTask(
        "Put the apple, the lemon and the banana into the bowl.",
        (("bowl", "024_bowl"), ("apple", "013_apple"), ("lemon", "014_lemon"), ("banana", "011_banana")),
        (("apple", "bowl"), ("lemon", "bowl"), ("banana", "bowl")),
    ),
    "fruit_to_plate": YcbSceneTask(
        "Put the pear, the peach and the plum onto the plate.",
        (("plate", "029_plate"), ("pear", "016_pear"), ("peach", "015_peach"), ("plum", "018_plum")),
        (("pear", "plate"), ("peach", "plate"), ("plum", "plate")),
    ),
    "cans_to_plate": YcbSceneTask(
        "Put the tomato soup can and the potted meat can onto the plate.",
        (("plate", "029_plate"), ("soup_can", "005_tomato_soup_can"), ("meat_can", "010_potted_meat_can")),
        (("soup_can", "plate"), ("meat_can", "plate")),
    ),
    "mug_to_plate": YcbSceneTask(
        "Put the mug onto the plate.",
        (("plate", "029_plate"), ("mug", "025_mug")),
        (("mug", "plate"),),
    ),
    "sort_fruit_and_can": YcbSceneTask(
        "Put the orange and the apple into the bowl and the soup can onto the plate.",
        (
            ("bowl", "024_bowl"),
            ("plate", "029_plate"),
            ("orange", "017_orange"),
            ("apple", "013_apple"),
            ("soup_can", "005_tomato_soup_can"),
        ),
        (("orange", "bowl"), ("apple", "bowl"), ("soup_can", "plate")),
    ),
}
ALL_YCB_TASKS: tuple[str, ...] = tuple(TASK_DESCRIPTIONS) + tuple(SCENE_TASKS)


TASK_SLOTS: tuple[_SpawnSlot, ...] = (
    _SpawnSlot("plate_1", "029_plate", (-0.07, 0.18, 0.135)),
    _SpawnSlot("plate_2", "029_plate", (-0.07, -0.18, 0.135)),
    _SpawnSlot("banana", "011_banana", (-0.25, 0.0, 0.082)),
    _SpawnSlot("orange", "017_orange", (0.085, 0.0, 0.042)),
)


class _EnvShim:
    """Thin shim matching LIBERO's `OffScreenRenderEnv` (`self.env` + `step` + `close`) for `LiberoAdapter`."""

    def __init__(self, rs_env: Any) -> None:
        self.env = rs_env

    def reset(self) -> dict[str, Any]:
        return self.env.reset()

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        return self.env.step(action)

    def close(self) -> None:
        self.env.close()


class _TaskMeta:
    def __init__(self, name: str, language: str) -> None:
        self.name = name
        self.language = language


class _SuiteMeta:
    name = "ycb_real_16k"


def _slots_for_task(task_name: YcbTaskName) -> list[_SpawnSlot]:
    if task_name in SCENE_TASKS:
        return [_SpawnSlot(name, yid, None) for name, yid in SCENE_TASKS[task_name].objects]
    needed = {"plate_1"}
    if task_name in ("plate_stack", "stack_plates_and_pack_fruit"):
        needed.add("plate_2")
    if task_name in ("banana_to_plate", "stack_plates_and_pack_fruit"):
        needed.add("banana")
    if task_name in ("orange_to_plate", "stack_plates_and_pack_fruit"):
        needed.add("orange")
    return [s for s in TASK_SLOTS if s.name in needed]


def _build_robosuite_ycb_env(
    slots: list[_SpawnSlot],
    assets: dict[str, PreparedYcbAsset],
    camera_size: int,
    horizon: int,
) -> tuple[Any, dict[str, Any]]:
    bridge_gymnasium_for_libero()
    patch_robosuite_mujoco3_compat()
    from robosuite.controllers import load_controller_config  # type: ignore[import-not-found]
    from robosuite.environments.manipulation.single_arm_env import SingleArmEnv  # type: ignore[import-not-found]
    from robosuite.models.arenas import TableArena  # type: ignore[import-not-found]
    from robosuite.models.objects import MujocoXMLObject  # type: ignore[import-not-found]
    from robosuite.models.tasks import ManipulationTask  # type: ignore[import-not-found]

    xml_paths = {yid: write_robosuite_ycb_xml(asset) for yid, asset in assets.items()}
    created_objs: dict[str, Any] = {}

    class _YcbTableEnv(SingleArmEnv):
        def _load_model(self) -> None:
            super()._load_model()
            xpos = self.robots[0].robot_model.base_xpos_offset["table"](0.82)
            self.robots[0].robot_model.set_base_xpos(xpos)
            arena = TableArena(
                table_full_size=(0.82, 0.94, 0.05),
                table_friction=(1.0, 0.006, 0.0002),
                table_offset=(0.0, 0.0, 0.80),
            )
            mj_objs = []
            created_objs.clear()
            for sl in slots:
                obj = MujocoXMLObject(
                    fname=str(xml_paths[sl.ycb_id]),
                    name=sl.name,
                    joints=[{"type": "free", "damping": "0.0005"}],
                    obj_type="all",
                    duplicate_collision_geoms=False,
                )
                created_objs[sl.name] = obj
                mj_objs.append(obj)
            self.model = ManipulationTask(
                mujoco_arena=arena,
                mujoco_robots=[r.robot_model for r in self.robots],
                mujoco_objects=mj_objs,
            )

        def reward(self, action: Any = None) -> float:
            _ = action
            return 0.0

    ctrl = load_controller_config(default_controller="OSC_POSE")
    rs_env = _YcbTableEnv(
        robots="Panda",
        controller_configs=ctrl,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_heights=camera_size,
        camera_widths=camera_size,
        camera_depths=True,
        control_freq=20,
        horizon=horizon,
        ignore_done=True,
    )
    return rs_env, created_objs


class YcbRealAdapter(LiberoAdapter):
    """Pure RGB-D `PlatformAdapter` over real laser-scanned YCB objects."""

    def __init__(
        self,
        task_name: YcbTaskName = "stack_plates_and_pack_fruit",
        seed: int = 0,
        *,
        camera_size: int = 256,
        record_video_path: str | Path | None = None,
        record_stride: int = 1,
        live_preview_path: str | Path | None = None,
        fuse_wrist_depth: bool = True,
        wrist_servo: bool = True,
        strict_zero_contact_grade: bool = True,
        horizon: int = 2200,
    ) -> None:
        if task_name not in ALL_YCB_TASKS:
            raise ValueError(f"Unknown YcbTaskName {task_name!r}; valid: {sorted(ALL_YCB_TASKS)}")
        self._ycb_task_name: YcbTaskName = task_name
        self._seed = int(seed)
        self._strict_zero_contact_grade = bool(strict_zero_contact_grade)
        self._cam_size = int(camera_size)
        self._suite = _SuiteMeta()
        scene = SCENE_TASKS.get(task_name)
        self._task = _TaskMeta(task_name, scene.language if scene else TASK_DESCRIPTIONS[task_name])

        self._slots = _slots_for_task(task_name)
        self._assets = {sl.ycb_id: ensure_ycb_asset(sl.ycb_id) for sl in self._slots}

        rs_env, self._mj_objs = _build_robosuite_ycb_env(self._slots, self._assets, self._cam_size, horizon)
        self._env = _EnvShim(rs_env)
        disable_offscreen_camera_observables(self._env.env)

        self._rgbd = NativeRgbdPerception()
        self._episodic = EpisodicMemoryGraph()
        self._fuse_wrist_depth = bool(fuse_wrist_depth)
        self._wrist_servo = bool(wrist_servo)
        self._tags: dict[str, dict[str, Any]] = {}
        self._last_clusters: list[dict[str, Any]] = []
        self._last_obs: dict[str, Any] = {}
        self._last_ov_frame: RgbdFrame | None = None
        self._gripper_cmd = -1.0
        self._table_z = float("nan")
        self._total_steps = 0
        self._env_done = False
        self._home_ee = np.zeros(3, dtype=np.float64)
        self._home_yaw = 0.0
        self._clear_held_state()
        self._active_support_labels: set[str] = set()
        self._held_audit_phys_target: str | None = None
        self._active_skill = "init"

        self._record_stride = max(1, int(record_stride))
        self._record_cam_size = min(320, int(camera_size))
        self._last_preview_write_t = 0.0
        self._live_preview_path = Path(live_preview_path) if live_preview_path else None
        rec_fps = max(1, round(20 / self._record_stride))
        self._recorder: StreamingMp4Recorder | None = (
            StreamingMp4Recorder(record_video_path, fps=rec_fps, live_preview_path=self._live_preview_path)
            if record_video_path
            else None
        )

        self._grip_site_id = -1
        self._finger_qpos_adrs: list[int] = []
        self._profile: RobotProfile | None = None
        self._fk_guard: FkSweptClearanceGuard | None = None
        self._contact_auditor: PerStepContactAuditor | None = None
        self.reset()

    def _sample_layout(self, rng: np.random.Generator) -> dict[str, tuple[float, float, float]]:
        placed: list[tuple[float, float, float]] = []
        out: dict[str, tuple[float, float, float]] = {}
        # Random-spawn scenes place the largest objects first so free table area is not fragmented;
        # anchored legacy scenes keep their original order (and therefore their seeded layouts).
        random_spawn = any(q.anchor_xy_rad is None for q in self._slots)
        order = sorted(self._slots, key=lambda q: -self._spawn_radius(q)) if random_spawn else self._slots
        for sl in order:
            rad = self._spawn_radius(sl)
            chosen: tuple[float, float, float] | None = None
            for attempt in range(200):
                if sl.anchor_xy_rad is None:
                    x = float(rng.uniform(-0.27 + rad, 0.11 - rad * 0.5))
                    y = float(rng.uniform(-0.24 + rad, 0.24 - rad))
                else:
                    ax, ay, _ = sl.anchor_xy_rad
                    jitter = 0.014 if attempt < 40 else 0.032
                    x = float(np.clip(ax + rng.uniform(-jitter, jitter), -0.27, 0.11))
                    y = float(np.clip(ay + rng.uniform(-jitter, jitter), -0.22, 0.22))
                yaw = float(rng.uniform(-math.pi, math.pi))
                if all(math.hypot(x - px, y - py) >= (rad + pr + 0.018) for px, py, pr in placed):
                    chosen = (x, y, yaw)
                    break
            if chosen is None:
                raise RuntimeError(f"Failed to sample collision-free tabletop layout for {sl.name}")
            placed.append((chosen[0], chosen[1], rad))
            out[sl.name] = chosen
        return out

    def _spawn_radius(self, sl: _SpawnSlot) -> float:
        """Anchor radius for legacy slots; otherwise the radius measured from the scan's vertices."""
        if sl.anchor_xy_rad is not None:
            return float(sl.anchor_xy_rad[2])
        return self._assets[sl.ycb_id].footprint_radius_m

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self._seed = int(seed)
        self._last_obs = self._env.reset()
        sim = self._env.env.sim
        self._grip_site_id = int(sim.model.site_name2id("gripper0_grip_site"))
        if self._grip_site_id < 0:
            raise RuntimeError("Missing 'gripper0_grip_site' in YCB Panda MuJoCo model")
        disable_offscreen_camera_observables(self._env.env)

        placements = self._sample_layout(np.random.default_rng(self._seed))
        table_surface_z = 0.80
        for sl in self._slots:
            asset = self._assets[sl.ycb_id]
            jname = self._mj_objs[sl.name].joints[0]
            qadr = sim.model.get_joint_qpos_addr(jname)
            vadr = sim.model.get_joint_qvel_addr(jname)
            gx, gy, yaw = placements[sl.name]
            lmid = 0.5 * (np.asarray(asset.aabb_min, dtype=np.float64) + np.asarray(asset.aabb_max, dtype=np.float64))
            c_yaw, s_yaw = math.cos(yaw), math.sin(yaw)
            raw_x = gx - (c_yaw * float(lmid[0]) - s_yaw * float(lmid[1]))
            raw_y = gy - (s_yaw * float(lmid[0]) + c_yaw * float(lmid[1]))
            z_spawn = table_surface_z - float(asset.aabb_min[2]) + 0.003
            qw, qz = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
            sim.data.qpos[qadr[0] : qadr[1]] = np.array([raw_x, raw_y, z_spawn, qw, 0.0, 0.0, qz], dtype=np.float64)
            sim.data.qvel[vadr[0] : vadr[1]] = 0.0
        sim.forward()

        self._contact_auditor = None
        zero = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
        for _ in range(28):
            self._last_obs, _, _, _ = self._env.step(zero)

        self._gripper_cmd = -1.0
        self._total_steps = 0
        self._env_done = False
        self._tags.clear()
        self._episodic.reset()
        self._clear_held_state()
        self._active_support_labels = set()
        self._held_audit_phys_target = None

        self._home_ee = self._ee_pos().copy()
        self._home_yaw = self._ee_yaw()
        self._profile = self._discover_robot_profile("ycb_real_16k")
        self._fk_guard = FkSweptClearanceGuard(sim, self._grip_site_id)
        obj_roots = {sl.name: self._mj_objs[sl.name].root_body for sl in self._slots}
        self._contact_auditor = PerStepContactAuditor(sim, self._grip_site_id, obj_roots)
        self._contact_auditor.reset()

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

    def _body_state(self, item_name: str) -> tuple[np.ndarray, np.ndarray, float]:
        """Used strictly for benchmark grading (`check_success`), NEVER by perception or skills."""
        sim = self._env.env.sim
        obj = self._mj_objs[item_name]
        bid = sim.model.body_name2id(obj.root_body)
        raw_pos = np.asarray(sim.data.body_xpos[bid], dtype=np.float64)
        rot = np.asarray(sim.data.body_xmat[bid], dtype=np.float64).reshape(3, 3).copy()
        ycb_id = next(sl.ycb_id for sl in self._slots if sl.name == item_name)
        asset = self._assets[ycb_id]
        local_mid = 0.5 * (np.asarray(asset.aabb_min, dtype=np.float64) + np.asarray(asset.aabb_max, dtype=np.float64))
        local_mid[2] = 0.0
        pos = raw_pos + rot @ local_mid
        vadr = sim.model.get_joint_qvel_addr(obj.joints[0])
        lin_speed = float(np.linalg.norm(sim.data.qvel[vadr[0] : vadr[0] + 3]))
        return pos, rot, lin_speed

    def _in_contact(self, a: str, b: str) -> bool:
        """True when any collision geom of object `a` touches any geom of object `b` (MuJoCo contacts)."""
        sim = self._env.env.sim
        m = sim.model
        ra = m.body_rootid[m.body_name2id(self._mj_objs[a].root_body)]
        rb = m.body_rootid[m.body_name2id(self._mj_objs[b].root_body)]
        for c in sim.data.contact[: sim.data.ncon]:
            r1 = m.body_rootid[m.geom_bodyid[c.geom1]]
            r2 = m.body_rootid[m.geom_bodyid[c.geom2]]
            if {r1, r2} == {ra, rb}:
                return True
        return False

    def _grade_scene_goals(self, scene: YcbSceneTask) -> dict[str, Any]:
        """Item rests on support: touching it, at rest, and its centre above the support's centre.

        No per-object size thresholds: contact comes from the simulator, rest from velocity.
        """
        ee_clear = self._jaw_width_m() > 0.030 and not self._held_label
        unintended = self._contact_auditor.summary_dicts() if self._contact_auditor is not None else []
        goals: dict[str, Any] = {}
        all_ok = bool(ee_clear) and (not self._strict_zero_contact_grade or not unintended)
        for item, support in scene.goals:
            pi, _, vi = self._body_state(item)
            ps, _, _ = self._body_state(support)
            touching = self._in_contact(item, support)
            ok = touching and vi < 0.03 and float(pi[2]) > float(ps[2])
            goals[f"{item}_on_{support}"] = {"ok": ok, "touching": touching, "speed_mm_s": round(vi * 1000.0, 1)}
            all_ok = all_ok and ok
        return {
            "ee_clear": ee_clear,
            "unintended_contact_count": len(unintended),
            "unintended_contacts": unintended,
            "goals": goals,
            "success": all_ok,
        }

    def grade_physics(self) -> dict[str, Any]:
        """Objective 3D physical benchmark grader (concentric nesting, fruit containment, 0 collisions)."""
        scene = SCENE_TASKS.get(self._ycb_task_name)
        if scene is not None:
            return self._grade_scene_goals(scene)
        active_names = {sl.name for sl in self._slots}
        p1, r1, v1 = self._body_state("plate_1")
        ee_clear = float(self._ee_pos()[2]) > 0.90 and self._jaw_width_m() > 0.030
        unintended_list = self._contact_auditor.summary_dicts() if self._contact_auditor is not None else []
        unintended_cnt = len(unintended_list)

        metrics: dict[str, Any] = {
            "ee_clear": ee_clear,
            "plate_1_xyz": [round(float(v), 4) for v in p1],
            "unintended_contact_count": unintended_cnt,
            "unintended_contacts": unintended_list,
        }
        top_plate_pos = p1
        all_ok = bool(ee_clear)
        if self._strict_zero_contact_grade:
            all_ok = all_ok and (unintended_cnt == 0)

        if "plate_2" in active_names:
            p2, r2, v2 = self._body_state("plate_2")
            xy_err = float(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            dz_raw = float(p2[2] - p1[2])
            dz_abs = abs(dz_raw)
            upright = float(r1[2, 2]) >= 0.94 and float(r2[2, 2]) >= 0.94
            nested = xy_err <= 0.048 and (0.004 <= dz_abs <= 0.024) and upright and max(v1, v2) < 0.03
            metrics["plate_stack"] = {
                "nested": nested,
                "xy_err_mm": round(xy_err * 1000.0, 1),
                "nest_dz_mm": round(dz_abs * 1000.0, 1),
                "upright": upright,
            }
            if nested:
                top_plate_pos = p2 if dz_raw >= 0.0 else p1
            all_ok = all_ok and nested

        if "banana" in active_names:
            pb, _, vb = self._body_state("banana")
            b_xy = float(math.hypot(pb[0] - top_plate_pos[0], pb[1] - top_plate_pos[1]))
            b_dz = float(pb[2] - top_plate_pos[2])
            b_ok = b_xy <= 0.128 and b_dz >= 0.002 and vb < 0.03
            metrics["banana_on_plate"] = {
                "ok": b_ok,
                "xy_dist_mm": round(b_xy * 1000.0, 1),
                "dz_mm": round(b_dz * 1000.0, 1),
            }
            all_ok = all_ok and b_ok

        if "orange" in active_names:
            po, _, vo = self._body_state("orange")
            o_xy = float(math.hypot(po[0] - top_plate_pos[0], po[1] - top_plate_pos[1]))
            o_dz = float(po[2] - top_plate_pos[2])
            o_ok = o_xy <= 0.120 and o_dz >= 0.003 and vo < 0.025
            metrics["orange_on_plate"] = {
                "ok": o_ok,
                "xy_dist_mm": round(o_xy * 1000.0, 1),
                "dz_mm": round(o_dz * 1000.0, 1),
                "speed_mm_s": round(vo * 1000.0, 1),
            }
            all_ok = all_ok and o_ok

        metrics["success"] = all_ok
        return metrics

    def check_success(self) -> bool:
        return bool(self.grade_physics().get("success", False))
