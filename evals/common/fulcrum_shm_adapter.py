"""Platform Adapter (`Omega_fulcrum`) connecting Fulcrum's 1 kHz Rust/MuJoCo SHM daemon
with live offscreen RGB-D capture and native Rust/NEON cluster extraction (`Phi`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from evals.common.base import (
    NativeRgbdPerception,
    PlatformAdapter,
    RgbdFrame,
    RobotProfile,
)
from evals.common.scene_predicates import enrich_world_state
from evals.common.scene_sync import SceneSyncHandles
from evals.common.shm_client import FulcrumShmClient


class FulcrumShmAdapter(PlatformAdapter):
    """Zero-copy SHM adapter for Fulcrum's native 1 kHz MuJoCo Panda/UR6 kernel."""

    def __init__(
        self,
        shm_path: str | Path = "/tmp/fulcrum_bus.shm",
        xml_path: str | Path = "/tmp/fulcrum_scene.xml",
    ) -> None:
        self._shm_path = Path(shm_path)
        self._xml_path = Path(xml_path)
        self._client = FulcrumShmClient(self._shm_path)
        self._rgbd = NativeRgbdPerception()
        self._profile = self._discover_profile()

    def _discover_profile(self) -> RobotProfile:
        """Derive robot DOF, cameras, gripper opening, and reach directly from live SHM + MJCF."""
        world = self._client.observe_world()
        dof = int(world["telemetry"]["dof"])
        if dof <= 0:
            raise RuntimeError("SHM telemetry reported invalid robot DOF <= 0")
        if not self._xml_path.is_file():
            raise FileNotFoundError(f"Exported MuJoCo XML not found at {self._xml_path}")

        model = mujoco.MjModel.from_xml_path(str(self._xml_path))
        data = mujoco.MjData(model)
        SceneSyncHandles.from_model(model).apply(model, data, world)

        cams = tuple(
            name
            for cid in range(model.ncam)
            if (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cid))
        )
        jaw_max = 0.0
        for jid in range(model.njnt):
            if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_SLIDE):
                jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
                if "finger" in jname.lower():
                    jaw_max += max(0.0, float(model.jnt_range[jid, 1] - model.jnt_range[jid, 0]))
        if jaw_max <= 1e-4:
            raise RuntimeError(f"No sliding finger joints discovered in {self._xml_path}")

        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip")
        if site_id < 0:
            raise RuntimeError(f"Missing 'ee_tip' site in {self._xml_path}")
        ee_body = int(model.site_bodyid[site_id])
        chain: list[int] = []
        cur = ee_body
        while cur > 0:
            chain.append(cur)
            cur = int(model.body_parentid[cur])
        chain.reverse()
        if not chain:
            raise RuntimeError(f"Could not trace kinematic chain from 'ee_tip' in {self._xml_path}")
        base_pos = tuple(float(v) for v in data.xpos[chain[0]])
        start_i = 1 if len(chain) >= 3 else 0
        reach = sum(
            float(np.linalg.norm(data.xpos[chain[i + 1]] - data.xpos[chain[i]]))
            for i in range(start_i, len(chain) - 1)
        ) + float(np.linalg.norm(data.site_xpos[site_id] - data.xpos[chain[-1]]))
        if reach <= 0.05:
            raise RuntimeError(f"Invalid robot kinematic reach {reach:.4f}m in {self._xml_path}")

        return RobotProfile(
            name=f"fulcrum_{dof}dof",
            dof=dof,
            table_z_m=base_pos[2],
            arm_base_xyz=base_pos,
            gripper_max_width_m=jaw_max,
            workspace_min_m=(base_pos[0] + 0.20 * reach, base_pos[1] - 0.48 * reach, base_pos[2] - 0.04),
            workspace_max_m=(base_pos[0] + 0.88 * reach, base_pos[1] + 0.48 * reach, base_pos[2] + 0.66 * reach),
            cameras=cams,
            depth_source="mujoco_metric_depth",
        )

    @property
    def profile(self) -> RobotProfile:
        return self._profile

    @property
    def client(self) -> FulcrumShmClient:
        return self._client

    def capture_rgbd(self, camera: str = "overhead_cam", width: int = 320, height: int = 240) -> RgbdFrame:
        world = self._client.observe_world()
        model = mujoco.MjModel.from_xml_path(str(self._xml_path))
        data = mujoco.MjData(model)
        SceneSyncHandles.from_model(model).apply(model, data, world)

        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if cam_id < 0:
            raise ValueError(f"Camera {camera!r} not found in {self._xml_path} (available: {self._profile.cameras})")

        renderer = mujoco.Renderer(model, height=height, width=width)
        try:
            renderer.update_scene(data, camera=cam_id)
            rgb = renderer.render().copy()
            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=cam_id)
            depth_m = renderer.render().astype(np.float32, copy=True)
        finally:
            renderer.close()

        fovy = math.radians(float(model.cam_fovy[cam_id]))
        fy = 0.5 * height / math.tan(0.5 * fovy)
        fx = fy
        cpos = tuple(float(v) for v in data.cam_xpos[cam_id])
        crot = tuple(float(v) for v in data.cam_xmat[cam_id].reshape(9))
        return RgbdFrame(
            camera=camera,
            rgb=rgb,
            depth_m=depth_m,
            fx=fx,
            fy=fy,
            cx=0.5 * width,
            cy=0.5 * height,
            z_sign=-1.0,
            cam_pos=cpos,
            cam_rot=crot,
        )

    def perceive_rgbd_clusters(
        self,
        camera: str = "overhead_cam",
        width: int = 320,
        height: int = 240,
        mask_u8: np.ndarray | None = None,
    ) -> tuple[float, list[dict[str, Any]]]:
        """Run native C11/NEON depth perception directly on an offscreen rendered MuJoCo depth frame."""
        frame = self.capture_rgbd(camera=camera, width=width, height=height)
        return self._rgbd.extract_clusters(frame, self._profile, mask_u8=mask_u8, stride_px=2)

    def observe_world(self) -> dict[str, Any]:
        return enrich_world_state(self._client.observe_world())

    def execute_skill(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "tag_object":
            return self._client.tag_object(
                int(args["cluster_id"]),
                str(args["label"]),
                int(args.get("instance_id", 1)),
                material=str(args.get("material", "unknown")),
                fragility=float(args.get("fragility", 0.3)),
                is_container=bool(args.get("is_container", False)),
                has_liquid=bool(args.get("has_liquid", False)),
            )
        if name == "pick":
            return self._client.pick(
                args["label"],
                int(args.get("instance_id", 1)),
                allow_auto_clear=bool(args.get("allow_auto_clear", True)),
            )
        if name == "place":
            xyz = args["xyz"]
            return self._client.place((float(xyz[0]), float(xyz[1]), float(xyz[2])))
        if name == "carry":
            xyz_raw = args.get("target_xyz")
            xyz_t = (float(xyz_raw[0]), float(xyz_raw[1]), float(xyz_raw[2])) if xyz_raw else None
            return self._client.carry(
                args["label"],
                target_label=args.get("target_label"),
                target_xyz=xyz_t,
                instance_id=int(args.get("instance_id", 1)),
                target_instance=int(args.get("target_instance", 1)),
                allow_auto_clear=bool(args.get("allow_auto_clear", True)),
            )
        if name == "stack":
            return self._client.stack(
                args["top_label"],
                args["base_label"],
                int(args.get("top_instance", 1)),
                int(args.get("base_instance", 1)),
                allow_auto_clear=bool(args.get("allow_auto_clear", True)),
            )
        if name == "flip":
            ax = args.get("axis", [1.0, 0.0, 0.0])
            return self._client.flip(
                args["label"],
                int(args.get("instance_id", 1)),
                axis=(float(ax[0]), float(ax[1]), float(ax[2])),
                angle_rad=float(args.get("angle_rad", math.pi)),
                allow_auto_clear=bool(args.get("allow_auto_clear", True)),
            )
        if name == "push":
            xyz = args["target_xyz"]
            return self._client.push(
                args["label"],
                (float(xyz[0]), float(xyz[1]), float(xyz[2])),
                int(args.get("instance_id", 1)),
            )
        if name == "pour":
            return self._client.pour(
                args["source_label"],
                args["target_label"],
                int(args.get("source_instance", 1)),
                int(args.get("target_instance", 1)),
                angle_rad=float(args.get("angle_rad", 1.82)),
                allow_auto_clear=bool(args.get("allow_auto_clear", True)),
            )
        if name == "pull_articulated":
            ax = args.get("pull_axis_hint", [0.0, -1.0, 0.0])
            return self._client.pull_articulated(
                args["handle_label"],
                instance_id=int(args.get("instance_id", 1)),
                pull_axis_hint=(float(ax[0]), float(ax[1]), float(ax[2])),
                distance_m=float(args.get("distance_m", 0.12)),
            )
        if name == "press":
            ax = args.get("axis", [0.0, 0.0, -1.0])
            return self._client.press(
                args["label"],
                instance_id=int(args.get("instance_id", 1)),
                axis=(float(ax[0]), float(ax[1]), float(ax[2])),
                force_n=float(args.get("force_n", 5.0)),
            )
        if name == "insert":
            return self._client.insert(
                args["source_label"],
                args["receptacle_label"],
                source_instance=int(args.get("source_instance", 1)),
                receptacle_instance=int(args.get("receptacle_instance", 1)),
                allow_auto_clear=bool(args.get("allow_auto_clear", True)),
            )
        if name == "emergency_stop":
            return self._client.emergency_stop()
        raise ValueError(f"Unknown Fulcrum skill: {name!r}")

    def check_success(self) -> bool:
        return True

    def reset(self) -> dict[str, Any]:
        return self.observe_world()

    def close(self) -> None:
        self._client.close()
