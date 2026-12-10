"""Platform Adapter (`Omega_fulcrum`) connecting Fulcrum's 1 kHz Rust/MuJoCo SHM daemon
with live offscreen RGB-D capture and native Rust/NEON cluster extraction (`Phi`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from agent.platforms.base import (
    NativeRgbdPerception,
    PlatformAdapter,
    RgbdFrame,
    RobotProfile,
)
from agent.scene_predicates import enrich_world_state
from agent.scene_sync import SceneSyncHandles
from agent.shm_client import FulcrumShmClient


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
        self._profile = RobotProfile(
            name="fulcrum_franka_panda",
            dof=7,
            table_z_m=0.0,
            arm_base_xyz=(0.0, 0.0, 0.0),
            gripper_max_width_m=0.08,
            workspace_min_m=(0.18, -0.42, -0.04),
            workspace_max_m=(0.78, 0.42, 0.56),
            cameras=("overhead_cam", "front_cam", "wrist_cam"),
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
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam")
        if cam_id < 0:
            raise RuntimeError(f"Camera {camera!r} not found in {self._xml_path}")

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
