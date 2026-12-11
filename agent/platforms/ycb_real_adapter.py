"""Real-World Scanned YCB (`google_16k`) Physical Manipulation Adapter (`YcbRealAdapter`).

Runs Fulcrum's pure RGB-D C11/NEON perception (`libfulcrum_memory.dylib`) and `SO(3)` operational-
space control on real Yale-CMU-Berkeley 3D laser-scanned physical grocery & tableware meshes:
  - `011_banana` (curved non-convex C-arc whose OBB centroid lies 32.4 mm in empty air)
  - `017_orange` (organic rolling spheroid requiring centered grasp + zero-drop dish touchdown)
  - `029_plate` x2 (26.0 cm thin-lip concave dinner plates requiring oblique `SO(3)` bevel-scoop
    pinching and concentric foot-ring nesting)

Zero ground-truth peeking during perception or execution: all object poses, medial-spine curves,
and plate-lip scoop angles are discovered live from `agentview` + `robot0_eye_in_hand` RGB-D depth.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np

from agent.episodic_memory import EpisodicMemoryGraph
from agent.platforms.base import NativeRgbdPerception, RgbdFrame, RobotProfile
from agent.platforms.libero_adapter import (
    LiberoAdapter,
    _bridge_gymnasium_for_libero,
    _patch_robosuite_mujoco3_compat,
)
from agent.platforms.ycb_assets import (
    PreparedYcbAsset,
    ensure_ycb_asset,
    write_robosuite_ycb_xml,
)
from agent.video_recorder import StreamingMp4Recorder

YcbTaskName = Literal[
    "plate_stack",
    "banana_to_plate",
    "orange_to_plate",
    "stack_plates_and_pack_fruit",
]

TASK_DESCRIPTIONS: dict[str, str] = {
    "plate_stack": "Stack the second ceramic plate concentrically onto the base plate.",
    "banana_to_plate": "Pick up the curved banana and place it onto the plate.",
    "orange_to_plate": "Pick up the rolling orange and place it inside the plate without rolling off.",
    "stack_plates_and_pack_fruit": (
        "Stack the second plate concentrically onto the base plate, then put both the curved banana "
        "and the rolling orange onto the stacked plates."
    ),
}


@dataclass(frozen=True)
class _SpawnItem:
    name: str
    ycb_id: str
    radius_m: float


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


def _build_robosuite_ycb_env(
    items: list[_SpawnItem],
    assets: dict[str, PreparedYcbAsset],
    camera_size: int,
    horizon: int,
) -> tuple[Any, dict[str, Any]]:
    _bridge_gymnasium_for_libero()
    _patch_robosuite_mujoco3_compat()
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
            for it in items:
                obj = MujocoXMLObject(
                    fname=str(xml_paths[it.ycb_id]),
                    name=it.name,
                    joints=[{"type": "free", "damping": "0.0005"}],
                    obj_type="all",
                    duplicate_collision_geoms=False,
                )
                created_objs[it.name] = obj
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
    """Pure RGB-D `PlatformAdapter` over real laser-scanned YCB objects (`banana`, `orange`, `plate` x2)."""

    def __init__(
        self,
        task_name: YcbTaskName = "stack_plates_and_pack_fruit",
        seed: int = 0,
        camera_size: int = 256,
        record_video_path: str | Path | None = None,
        record_stride: int = 1,
        live_preview_path: str | Path | None = None,
        fuse_wrist_depth: bool = True,
        wrist_servo: bool = True,
        horizon: int = 1600,
    ) -> None:
        if task_name not in TASK_DESCRIPTIONS:
            raise ValueError(f"Unknown YcbTaskName {task_name!r}; valid: {sorted(TASK_DESCRIPTIONS)}")
        self._ycb_task_name: YcbTaskName = task_name
        self._seed = int(seed)
        self._cam_size = int(camera_size)
        self._suite = _SuiteMeta()
        self._task = _TaskMeta(task_name, TASK_DESCRIPTIONS[task_name])

        items: list[_SpawnItem] = [
            _SpawnItem("plate_1", "029_plate", 0.135),
        ]
        if task_name in ("plate_stack", "stack_plates_and_pack_fruit"):
            items.append(_SpawnItem("plate_2", "029_plate", 0.135))
        if task_name in ("banana_to_plate", "stack_plates_and_pack_fruit"):
            items.append(_SpawnItem("banana", "011_banana", 0.082))
        if task_name in ("orange_to_plate", "stack_plates_and_pack_fruit"):
            items.append(_SpawnItem("orange", "017_orange", 0.042))
        self._spawn_items = items
        self._assets = {it.ycb_id: ensure_ycb_asset(it.ycb_id) for it in items}

        rs_env, self._mj_objs = _build_robosuite_ycb_env(items, self._assets, self._cam_size, horizon)
        self._env = _EnvShim(rs_env)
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
        self._gripper_cmd = -1.0
        self._table_z = float("nan")
        self._total_steps = 0
        self._env_done = False
        self._home_ee = np.zeros(3, dtype=np.float64)
        self._home_yaw = 0.0
        self._held_rim_offset_xy = np.zeros(2, dtype=np.float64)
        self._held_label: str | None = None
        self._held_plate_scoop = None
        self._held_rolling = False
        self._active_skill = "init"
        self._record_stride = max(1, int(record_stride))
        self._record_cam_size = min(320, int(camera_size))
        self._last_preview_write_t = 0.0
        self._live_preview_path = Path(live_preview_path) if live_preview_path else None
        rec_fps = max(1, round(20 / self._record_stride))
        self._recorder: StreamingMp4Recorder | None = (
            StreamingMp4Recorder(record_video_path, fps=rec_fps) if record_video_path else None
        )

        self._grip_site_id = -1
        self._finger_qpos_adrs: list[int] = []
        self._profile: RobotProfile | None = None
        self.reset()

    def _sample_non_overlapping_layout(self, rng: np.random.Generator) -> list[tuple[float, float, float]]:
        """Sample collision-free tabletop `(x, y, yaw_rad)` poses inside Panda's reachable workspace."""
        placed: list[tuple[float, float, float, float]] = []
        out: list[tuple[float, float, float]] = []
        # Base plate near upper-center/right, second plate & fruit distributed with >= 4.5 cm margin.
        anchors = {
            "plate_1": (-0.07, 0.18),
            "plate_2": (-0.07, -0.18),
            "banana": (-0.25, 0.0),
            "orange": (0.085, 0.0),
        }
        for it in self._spawn_items:
            ax, ay = anchors.get(it.name, (0.0, 0.0))
            chosen: tuple[float, float, float] | None = None
            for attempt in range(80):
                jitter = 0.014 if attempt < 40 else 0.032
                x = float(np.clip(ax + rng.uniform(-jitter, jitter), -0.27, 0.11))
                y = float(np.clip(ay + rng.uniform(-jitter, jitter), -0.22, 0.22))
                yaw = float(rng.uniform(-math.pi, math.pi))
                if all(math.hypot(x - px, y - py) >= (it.radius_m + pr + 0.018) for px, py, _, pr in placed):
                    chosen = (x, y, yaw)
                    break
            if chosen is None:
                raise RuntimeError(f"Failed to sample collision-free tabletop layout for {it.name}")
            placed.append((chosen[0], chosen[1], chosen[2], it.radius_m))
            out.append(chosen)
        return out

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self._seed = int(seed)
        self._last_obs = self._env.reset()
        sim = self._env.env.sim
        self._grip_site_id = int(sim.model.site_name2id("gripper0_grip_site"))
        if self._grip_site_id < 0:
            raise RuntimeError("Missing 'gripper0_grip_site' in YCB Panda MuJoCo model")
        for obs_name, obs in getattr(self._env.env, "_observables", {}).items():
            if "image" in obs_name or "depth" in obs_name:
                obs.set_active(False)
                obs.set_enabled(False)
        rng = np.random.default_rng(self._seed)
        poses = self._sample_non_overlapping_layout(rng)

        table_surface_z = 0.80
        for it, (x, y, yaw) in zip(self._spawn_items, poses):
            asset = self._assets[it.ycb_id]
            z_spawn = table_surface_z - float(asset.aabb_min[2]) + 0.003
            jname = self._mj_objs[it.name].joints[0]
            qadr = sim.model.get_joint_qpos_addr(jname)
            qw, qz = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
            sim.data.qpos[qadr[0] : qadr[1]] = np.array([x, y, z_spawn, qw, 0.0, 0.0, qz], dtype=np.float64)
            vadr = sim.model.get_joint_qvel_addr(jname)
            sim.data.qvel[vadr[0] : vadr[1]] = 0.0
        sim.forward()

        zero = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
        for _ in range(28):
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
        self._profile = self._discover_robot_profile("ycb_real_16k")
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
        """Used strictly for benchmark grading (`check_success`), NEVER by perception or skills.

        Returns the world-frame geometric AABB center (`xpos + xmat @ local_aabb_mid`) so grading
        is invariant to YCB turntable scan-origin offsets (`029_plate` raw OBJ origin is -11.6 mm X).
        """
        sim = self._env.env.sim
        obj = self._mj_objs[item_name]
        bid = sim.model.body_name2id(obj.root_body)
        raw_pos = np.asarray(sim.data.body_xpos[bid], dtype=np.float64)
        rot = np.asarray(sim.data.body_xmat[bid], dtype=np.float64).reshape(3, 3).copy()
        ycb_id = next(it.ycb_id for it in self._spawn_items if it.name == item_name)
        asset = self._assets[ycb_id]
        local_mid = 0.5 * (np.asarray(asset.aabb_min, dtype=np.float64) + np.asarray(asset.aabb_max, dtype=np.float64))
        local_mid[2] = 0.0
        pos = raw_pos + rot @ local_mid
        vadr = sim.model.get_joint_qvel_addr(obj.joints[0])
        lin_speed = float(np.linalg.norm(sim.data.qvel[vadr[0] : vadr[0] + 3]))
        return pos, rot, lin_speed

    def grade_physics(self) -> dict[str, Any]:
        """Objective 3D physical benchmark grader (concentric nesting, fruit containment, zero rolling)."""
        p1, r1, _ = self._body_state("plate_1")
        ee_clear = float(self._ee_pos()[2]) > 0.90 and self._jaw_width_m() > 0.030
        metrics: dict[str, Any] = {"ee_clear": ee_clear, "plate_1_xyz": [round(float(v), 4) for v in p1]}
        top_plate_pos = p1

        all_ok = bool(ee_clear)
        if "plate_2" in self._mj_objs:
            p2, r2, v2 = self._body_state("plate_2")
            xy_err = float(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            dz = float(p2[2] - p1[2])
            upright = float(r1[2, 2]) >= 0.94 and float(r2[2, 2]) >= 0.94
            nested = xy_err <= 0.045 and (0.004 <= dz <= 0.022) and upright and v2 < 0.03
            metrics["plate_stack"] = {
                "nested": nested,
                "xy_err_mm": round(xy_err * 1000.0, 1),
                "nest_dz_mm": round(dz * 1000.0, 1),
                "upright": upright,
            }
            if nested:
                top_plate_pos = p2
            all_ok = all_ok and nested

        if "banana" in self._mj_objs:
            pb, _, vb = self._body_state("banana")
            b_xy = float(math.hypot(pb[0] - top_plate_pos[0], pb[1] - top_plate_pos[1]))
            b_dz = float(pb[2] - top_plate_pos[2])
            b_ok = b_xy <= 0.125 and b_dz >= 0.002 and vb < 0.03
            metrics["banana_on_plate"] = {
                "ok": b_ok,
                "xy_dist_mm": round(b_xy * 1000.0, 1),
                "dz_mm": round(b_dz * 1000.0, 1),
            }
            all_ok = all_ok and b_ok

        if "orange" in self._mj_objs:
            po, _, vo = self._body_state("orange")
            o_xy = float(math.hypot(po[0] - top_plate_pos[0], po[1] - top_plate_pos[1]))
            o_dz = float(po[2] - top_plate_pos[2])
            o_ok = o_xy <= 0.118 and o_dz >= 0.003 and vo < 0.025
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
