"""RoboCasa kitchens (robosuite 1.5, run from `.venv-robocasa`) on Fulcrum's LIBERO adapter.

RoboCasa's PandaOmron is a Panda arm on a mobile base placed anywhere in a kitchen, at any heading. The
harness and skills assume an arm on a fixed base facing +x, so everything they see is expressed in the
robot frame: the arm root's pose at reset, yaw only (heights stay world heights, y = 0 is the robot's
centreline). The conversion happens once, at the sim boundary (`_FramedSim`): positions/orientations read
from `sim.data` and the Rust arm mirror (which takes the frame from `sim.frame`) are robot-frame; joint
state, contacts, rendering and the model pass through. Physics runs on robosuite's own, untouched sim.

The base and torso are held still; the arm's OSC takes base-frame deltas, so commands map directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from agent.episodic_memory import EpisodicMemoryGraph
from agent.platforms.base import NativeRgbdPerception, RgbdFrame, RobotProfile
from agent.platforms.contact_auditor import PerStepContactAuditor
from agent.platforms.fk_swept_guard import FkSweptClearanceGuard
from agent.platforms.libero_adapter import LiberoAdapter
from agent.platforms.scene_change import Unmoved
from agent.platforms.robosuite_compat import (
    disable_offscreen_camera_observables,
    discover_mujoco_robot_profile,
    discover_scene_object_root_bodies,
)
from agent.video_recorder import StreamingMp4Recorder

# Logical camera names used across the harness -> RoboCasa cameras on the robot.
ROBOCASA_CAMERAS = {"agentview": "robot0_agentview_center", "robot0_eye_in_hand": "robot0_eye_in_hand"}
GRIP_SITE = "gripper0_right_grip_site"
SETTLE_STEPS = 20  # same settle as LIBERO's reset
EVAL_SPLIT = "target"  # RoboCasa365's held-out evaluation scenes (layouts/styles 1-10), where its baselines are scored


def _yaw_frame(xpos: np.ndarray, xmat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World <- robot frame: the body's heading about vertical, origin under it at world z = 0."""
    fwd = np.asarray(xmat, dtype=np.float64).reshape(3, 3)[:, 0]
    yaw = float(np.arctan2(fwd[1], fwd[0]))
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return rot, np.array([float(xpos[0]), float(xpos[1]), 0.0])


class _AliasedModel:
    def __init__(self, model: Any) -> None:
        self._m = model

    def camera_name2id(self, name: str) -> int:
        return self._m.camera_name2id(ROBOCASA_CAMERAS.get(name, name))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._m, name)


class _FramedData:
    """`sim.data` with world poses re-expressed in the robot frame (positions (N,3), rotations (N,9))."""

    _POS = frozenset({"xpos", "xipos", "site_xpos", "cam_xpos", "geom_xpos"})
    _MAT = frozenset({"xmat", "ximat", "site_xmat", "cam_xmat", "geom_xmat"})

    def __init__(self, data: Any, frame: tuple[np.ndarray, np.ndarray]) -> None:
        self._d = data
        self._frame = frame

    def __getattr__(self, name: str) -> Any:
        raw = getattr(self._d, name)
        rot, origin = self._frame
        if name in self._POS:
            return (np.asarray(raw, dtype=np.float64) - origin) @ rot
        if name in self._MAT:
            mats = np.asarray(raw, dtype=np.float64).reshape(-1, 3, 3)
            return np.einsum("ji,njk->nik", rot, mats).reshape(np.shape(raw))
        return raw


class _FramedSim:
    """The robosuite sim seen from the robot frame; resolves the env's current sim (resets rebuild it)."""

    def __init__(self, rs_env: Any) -> None:
        self._env = rs_env
        self.frame = (np.eye(3), np.zeros(3))

    @property
    def model(self) -> _AliasedModel:
        return _AliasedModel(self._env.sim.model)

    @property
    def data(self) -> _FramedData:
        return _FramedData(self._env.sim.data, self.frame)

    def render(self, width: int | None = None, height: int | None = None, **kw: Any) -> Any:
        if kw.get("camera_name") is not None:
            kw["camera_name"] = ROBOCASA_CAMERAS.get(kw["camera_name"], kw["camera_name"])
        return self._env.sim.render(width, height, **kw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._env.sim, name)


class _EnvView:
    """The robosuite env as `LiberoAdapter` reads it (`self._env.env`): its `sim` is the framed view."""

    def __init__(self, rs_env: Any, framed: _FramedSim) -> None:
        self._rs = rs_env
        self.sim = framed

    def __getattr__(self, name: str) -> Any:
        return getattr(self._rs, name)


class _RoboCasaShim:
    """`OffScreenRenderEnv`-shaped wrapper: 7-d arm commands in, PandaOmron's composite action out."""

    def __init__(self, rs_env: Any) -> None:
        self._rs = rs_env
        self._framed = _FramedSim(rs_env)
        self.env = _EnvView(rs_env, self._framed)

    def reset(self) -> dict[str, Any]:
        obs = self._rs.reset()
        sim, robot = self._rs.sim, self._rs.robots[0]
        root = sim.model.body_parentid[sim.model.jnt_bodyid[sim.model.joint_name2id(robot.robot_joints[0])]]
        self._framed.frame = _yaw_frame(sim.data.xpos[root], sim.data.xmat[root])
        return obs

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        a = np.asarray(action, dtype=np.float64)
        robot = self._rs.robots[0]
        # Deltas are robot-frame; OSC wants the base's current frame (equal unless the base drifted in yaw).
        sim = self._rs.sim
        root = sim.model.body_parentid[sim.model.jnt_bodyid[sim.model.joint_name2id(robot.robot_joints[0])]]
        base_rot, _ = _yaw_frame(sim.data.xpos[root], sim.data.xmat[root])
        to_base = base_rot.T @ self._framed.frame[0]
        full = np.zeros(self._rs.action_dim)
        split = robot._action_split_indexes
        full[split["right"][0] : split["right"][0] + 3] = to_base @ a[:3]
        full[split["right"][0] + 3 : split["right"][1]] = to_base @ a[3:6]
        full[split["right_gripper"][0]] = a[6]
        full[-1] = -1.0  # arm mode: base velocity 0 and torso delta 0 hold the platform still
        return self._rs.step(full)

    def set_init_state(self, _state: Any) -> dict[str, Any]:
        return self._rs._get_observations(force_update=True)

    def check_success(self) -> bool:
        return bool(self._rs._check_success())

    def close(self) -> None:
        self._rs.close()


class _Meta:
    def __init__(self, name: str) -> None:
        self.name = name


class RoboCasaAdapter(LiberoAdapter):
    """A RoboCasa kitchen task (e.g. `OpenMicrowave`, `PnPCounterToMicrowave`) driven by the Fulcrum harness."""

    VIDEO_TAG = "RoboCasa365"

    def __init__(
        self,
        task_name: str,
        seed: int = 0,
        *,
        camera_size: int = 256,
        record_video_path: str | Path | None = None,
        record_stride: int = 1,
        live_preview_path: str | Path | None = None,
        fuse_wrist_depth: bool = True,
        wrist_servo: bool = True,
    ) -> None:
        try:
            from robocasa.utils.env_utils import create_env  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("RoboCasa is not installed here; run from .venv-robocasa (robosuite 1.5)") from exc
        rs_env = create_env(
            task_name,
            robots="PandaOmron",
            camera_names=list(ROBOCASA_CAMERAS.values()),
            camera_widths=camera_size,
            camera_heights=camera_size,
            camera_depths=True,
            seed=seed,
            split=EVAL_SPLIT,
        )
        self._suite = _Meta("robocasa")
        self._task = _Meta(task_name)
        self._init_states = [None]
        self._init_idx = 0
        self._cam_size = int(camera_size)
        self._env = _RoboCasaShim(rs_env)
        self._rgbd = NativeRgbdPerception()
        self._episodic = EpisodicMemoryGraph()
        self._fuse_wrist_depth = bool(fuse_wrist_depth)
        self._wrist_servo = bool(wrist_servo)
        self._tags: dict[str, dict[str, Any]] = {}
        self._tag_boxes: dict[str, tuple[int, int, int, int]] = {}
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
        self._clear_held_state()
        self._mid_transit_slip = False
        self._active_support_labels: set[str] = set()
        self._held_audit_phys_target: str | None = None
        self._active_skill = "init"
        self._record_stride = max(1, int(record_stride))
        self._record_cam_size = min(256, int(camera_size))
        self._last_preview_write_t = 0.0
        self._live_preview_path = Path(live_preview_path) if live_preview_path else None
        self._recorder: StreamingMp4Recorder | None = (
            StreamingMp4Recorder(
                record_video_path, fps=max(1, round(20 / self._record_stride)), live_preview_path=self._live_preview_path
            )
            if record_video_path
            else None
        )
        self._grip_site_id = -1
        self._finger_qpos_adrs: list[int] = []
        self._profile: RobotProfile | None = None
        self._fk_guard: FkSweptClearanceGuard | None = None
        self._contact_auditor: PerStepContactAuditor | None = None
        self.reset()

    def _arm_controller(self) -> Any:
        """robosuite 1.5 keeps one controller per body part; the arm's is keyed by its arm name."""
        robot = self._env.env.robots[0]
        return robot.part_controllers[robot.arms[0]]

    @property
    def task_language(self) -> str:
        return str(self._env._rs.get_ep_meta().get("lang", self._task.name))

    def _ee_pos(self) -> np.ndarray:
        return np.asarray(self._env.env.sim.data.site_xpos[self._grip_site_id], dtype=np.float64)

    def _discover_robot_profile(self, suite_name: str) -> RobotProfile:
        # Kitchens put targets on wall cabinets above the start pose: the ceiling is what the arm can reach.
        prof, adrs = discover_mujoco_robot_profile(
            self._env.env.sim,
            self._env.env.robots,
            self._grip_site_id,
            f"{suite_name}_panda_omron:{self._task.name}",
            self._ee_pos(),
            reach_ceiling=True,
        )
        self._finger_qpos_adrs = adrs
        return prof

    def reset(self) -> dict[str, Any]:
        self._last_obs = self._env.reset()
        sim = self._env.env.sim
        self._grip_site_id = int(sim.model.site_name2id(GRIP_SITE))
        disable_offscreen_camera_observables(self._env._rs)
        zero = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
        for _ in range(SETTLE_STEPS):
            self._last_obs, _, _, _ = self._env.step(zero)
        self._gripper_cmd = -1.0
        self._total_steps = 0
        self._env_done = False
        self._tags.clear()
        self._episodic.reset()
        self._clear_held_state()
        self._active_support_labels = set()
        self._held_audit_phys_target = None
        self._fk_guard = FkSweptClearanceGuard(sim, self._grip_site_id)
        self._contact_auditor = PerStepContactAuditor(
            sim, self._grip_site_id, discover_scene_object_root_bodies(sim, self._grip_site_id)
        )
        self._contact_auditor.reset()
        self._contact_auditor.snapshot_baseline_contacts()
        self._home_ee = self._ee_pos().copy()
        self._home_yaw = self._ee_yaw()
        self._profile = self._discover_robot_profile("robocasa")
        obs = self.observe_world()
        p = self._profile
        self._profile = RobotProfile(
            name=p.name,
            dof=p.dof,
            table_z_m=self._table_z,
            arm_base_xyz=p.arm_base_xyz,
            gripper_max_width_m=p.gripper_max_width_m,
            workspace_min_m=p.workspace_min_m,
            workspace_max_m=p.workspace_max_m,
            cameras=p.cameras,
            depth_source=p.depth_source,
        )
        self._record_current_frame(force=True)
        return obs
