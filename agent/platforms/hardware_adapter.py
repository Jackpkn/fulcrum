"""Physical Robot & RealSense RGB-D Platform Adapter (`Omega_hardware`).

Connects real physical robot arms (Franka `franky`/`libfranka`, I2RT `YAM`, LeRobot `SO-101`,
or any driver implementing `HardwareArmDriver`) + real calibrated RGB-D cameras (`pyrealsense2`
or `HardwareCameraDriver`) directly to Fulcrum's C11/NEON perception & swept-capsule safety engine.

Enforces mandatory physical robot safety invariants (zero silent fallbacks or dummy values):
  1. **Joint Speed Limits**: defaults to `<= 0.50 rad/s` and hard-caps at `<= 1.00 rad/s` unless
     explicitly calibrated, using zero-endpoint-velocity cosine trajectory interpolation.
  2. **Background Motor Heartbeat**: runs a dedicated non-blocking keepalive thread so multi-second
     VLM calls never trip motor bus watchdogs (`LOST_COMM`).
  3. **Drop-Proof Teardown (`close()` + `SIGINT`/`SIGTERM`)**: retreats vertically from obstacles,
     reads actual live joint positions, and cosine-interpolates smoothly back to `park_q` at
     `<= 0.50 rad/s` before disabling torque.
"""

from __future__ import annotations

import math
import signal
import threading
import time
from typing import Any, Protocol

import numpy as np

from agent.episodic_memory import EpisodicMemoryGraph
from agent.platforms.arm_collision import compute_visual_sig_py
from agent.platforms.base import (
    NativeRgbdPerception,
    PlatformAdapter,
    RgbdFrame,
    RobotProfile,
)
from agent.scene_predicates import enrich_world_state

DEFAULT_JOINT_VEL_LIMIT_RAD_S = 0.50
HARD_CEILING_JOINT_VEL_RAD_S = 1.00


class HardwareArmDriver(Protocol):
    """Minimal hardware driver contract for physical arms (Franka, YAM, SO-101, UR)."""

    def get_profile(self) -> RobotProfile: ...
    def get_joint_positions(self) -> np.ndarray: ...
    def get_park_joint_positions(self) -> np.ndarray: ...
    def get_ee_pose(self) -> tuple[np.ndarray, float]: ...  # (xyz_m[3], yaw_rad)
    def get_jaw_width_m(self) -> float: ...
    def get_world_capsules(self) -> np.ndarray: ...  # (N, 7) float32 [ax,ay,az,bx,by,bz,rad]
    def solve_ik(self, target_xyz: np.ndarray, target_yaw_rad: float) -> np.ndarray | None: ...
    def command_joint_positions(self, q_rad: np.ndarray) -> None: ...
    def command_gripper(self, close: bool) -> None: ...
    def send_heartbeat(self) -> None: ...
    def shutdown_after_park(self) -> None: ...


class HardwareCameraDriver(Protocol):
    """Calibrated metric RGB-D camera source (e.g. `RealSenseCameraDriver`)."""

    def capture(self, camera: str) -> RgbdFrame: ...
    def close(self) -> None: ...


class RealSenseCameraDriver:
    """Live Intel RealSense (`pyrealsense2`) aligned RGB + metric depth driver (zero dummy frames)."""

    def __init__(
        self,
        serial_by_name: dict[str, str],
        extrinsics_by_name: dict[str, tuple[tuple[float, float, float], tuple[float, ...]]],
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ) -> None:
        try:
            import pyrealsense2 as rs  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("`pyrealsense2` is required for RealSenseCameraDriver.") from exc
        if not serial_by_name:
            raise ValueError("serial_by_name must map camera names to calibrated RealSense serial numbers")

        self._rs = rs
        self._extrinsics = dict(extrinsics_by_name)
        self._pipes: dict[str, Any] = {}
        self._scales: dict[str, float] = {}
        self._align = rs.align(rs.stream.color)

        for cname, serial in serial_by_name.items():
            if cname not in self._extrinsics:
                raise ValueError(f"Missing calibrated world extrinsics (cam_pos, cam_rot) for {cname!r}")
            pipe = rs.pipeline()
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
            cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
            prof = pipe.start(cfg)
            self._scales[cname] = float(prof.get_device().first_depth_sensor().get_depth_scale())
            self._pipes[cname] = pipe

    def capture(self, camera: str) -> RgbdFrame:
        if camera not in self._pipes:
            raise ValueError(f"Unknown RealSense camera {camera!r}; configured: {sorted(self._pipes)}")
        frames = self._align.process(self._pipes[camera].wait_for_frames(timeout_ms=1500))
        d_frame = frames.get_depth_frame()
        c_frame = frames.get_color_frame()
        if not d_frame or not c_frame:
            raise RuntimeError(f"RealSense {camera!r} returned incomplete RGB-D frame")
        intr = c_frame.profile.as_video_stream_profile().intrinsics
        rgb = np.asarray(c_frame.get_data(), dtype=np.uint8).copy()
        depth_m = np.asarray(d_frame.get_data(), dtype=np.float32) * self._scales[camera]
        cpos, crot = self._extrinsics[camera]
        return RgbdFrame(
            camera=camera,
            rgb=rgb,
            depth_m=depth_m,
            fx=float(intr.fx),
            fy=float(intr.fy),
            cx=float(intr.ppx),
            cy=float(intr.ppy),
            z_sign=1.0,  # OpenCV/RealSense optical frame (+Z forward, +Y down)
            cam_pos=cpos,
            cam_rot=crot,
        )

    def close(self) -> None:
        for pipe in self._pipes.values():
            pipe.stop()
        self._pipes.clear()


def cosine_interpolate_joints(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    *,
    max_vel_rad_s: float = DEFAULT_JOINT_VEL_LIMIT_RAD_S,
    control_hz: float = 100.0,
) -> list[np.ndarray]:
    """Generate a smooth zero-endpoint-velocity cosine trajectory bounded by `max_vel_rad_s`."""
    vel_cap = min(max(float(max_vel_rad_s), 0.05), HARD_CEILING_JOINT_VEL_RAD_S)
    q0 = np.asarray(q_start, dtype=np.float64)
    q1 = np.asarray(q_goal, dtype=np.float64)
    if q0.shape != q1.shape or q0.ndim != 1:
        raise ValueError(f"Joint vector shape mismatch: {q0.shape} vs {q1.shape}")
    peak_delta = float(np.max(np.abs(q1 - q0))) if q0.size > 0 else 0.0
    if peak_delta < 1e-5:
        return [q1.copy()]
    # Peak speed of cosine ramp `0.5*(1 - cos(pi*t/T))` is `(pi / 2) * (delta / T) <= vel_cap`.
    duration_s = max(0.10, (0.5 * math.pi * peak_delta) / vel_cap)
    n_steps = max(2, int(math.ceil(duration_s * control_hz)))
    out: list[np.ndarray] = []
    for k in range(1, n_steps + 1):
        u = k / float(n_steps)
        s = 0.5 * (1.0 - math.cos(math.pi * u))
        out.append(q0 + s * (q1 - q0))
    return out


class HardwareRgbdArmAdapter(PlatformAdapter):
    """Safety-enforced physical robot adapter backed by Fulcrum's C11/NEON memory & collision dylib."""

    def __init__(
        self,
        arm: HardwareArmDriver,
        camera: HardwareCameraDriver,
        *,
        max_joint_vel_rad_s: float = DEFAULT_JOINT_VEL_LIMIT_RAD_S,
        control_hz: float = 100.0,
        heartbeat_hz: float = 25.0,
        register_signals: bool = False,
    ) -> None:
        if max_joint_vel_rad_s <= 0.0 or max_joint_vel_rad_s > HARD_CEILING_JOINT_VEL_RAD_S:
            raise ValueError(
                f"max_joint_vel_rad_s={max_joint_vel_rad_s} violates mandatory physical safety ceiling "
                f"(0, {HARD_CEILING_JOINT_VEL_RAD_S}] rad/s"
            )
        self._arm = arm
        self._camera = camera
        self._profile = arm.get_profile()
        self._rgbd = NativeRgbdPerception()
        self._episodic = EpisodicMemoryGraph()
        self._max_vel = float(max_joint_vel_rad_s)
        self._control_hz = float(control_hz)
        self._tags: dict[str, dict[str, Any]] = {}
        self._last_clusters: list[dict[str, Any]] = []
        self._table_z = float(self._profile.table_z_m)
        self._steps = 0
        self._closed = False
        self._bus_lock = threading.Lock()
        self._stop_hb = threading.Event()
        self._hb_interval = 1.0 / max(5.0, float(heartbeat_hz))
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._hb_thread.start()

        if register_signals:
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, self._handle_signal)

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        self.close()
        raise SystemExit(128 + signum)

    def _heartbeat_loop(self) -> None:
        while not self._stop_hb.wait(self._hb_interval):
            if self._bus_lock.acquire(blocking=False):
                try:
                    self._arm.send_heartbeat()
                finally:
                    self._bus_lock.release()

    @property
    def profile(self) -> RobotProfile:
        return self._profile

    def reset(self) -> dict[str, Any]:
        self._tags.clear()
        self._episodic.reset()
        self._move_joints_safe(self._arm.get_park_joint_positions(), max_vel_rad_s=DEFAULT_JOINT_VEL_LIMIT_RAD_S)
        return self.observe_world()

    def _move_joints_safe(self, q_goal: np.ndarray, *, max_vel_rad_s: float | None = None) -> int:
        dt = 1.0 / self._control_hz
        with self._bus_lock:
            q_cur = self._arm.get_joint_positions()
            traj = cosine_interpolate_joints(
                q_cur,
                q_goal,
                max_vel_rad_s=max_vel_rad_s or self._max_vel,
                control_hz=self._control_hz,
            )
            for q_step in traj:
                self._arm.command_joint_positions(q_step)
                self._steps += 1
                time.sleep(dt)
        return len(traj)

    def capture_rgbd(self, camera: str = "overhead_cam", width: int = 640, height: int = 480) -> RgbdFrame:
        _ = (width, height)
        return self._camera.capture(camera)

    def observe_world(self) -> dict[str, Any]:
        primary_cam = self._profile.cameras[0]
        frame = self._camera.capture(primary_cam)
        cur_caps = self._arm.get_world_capsules()
        table_z, clusters = self._rgbd.extract_multiview_clusters(
            [frame],
            self._profile,
            cur_arm_caps=cur_caps,
            stride_px=2,
            voxel_size_m=0.008,
            robot_pad_m=0.022,
        )
        self._table_z = table_z
        self._last_clusters = clusters
        ee_pos, ee_yaw = self._arm.get_ee_pose()
        jaw_w = self._arm.get_jaw_width_m()
        objs = [{"label": k, **v} for k, v in self._tags.items()]
        world = enrich_world_state(
            {
                "table_z": round(table_z, 4),
                "total_steps": self._steps,
                "telemetry": {
                    "ee_pos": [round(float(v), 4) for v in ee_pos],
                    "ee_yaw_rad": round(float(ee_yaw), 4),
                    "jaw_width_m": round(float(jaw_w), 4),
                    "gripper_closed": jaw_w < 0.5 * self._profile.gripper_max_width_m,
                },
                "objects": objs,
                "clusters": clusters,
                "success": False,
            }
        )
        world["episodic_memory"] = self._episodic.update(world)
        return world

    def _move_ee_checked(self, target_xyz: np.ndarray, yaw_rad: float, *, min_clearance_m: float = 0.015) -> dict[str, Any]:
        q_goal = self._arm.solve_ik(target_xyz, yaw_rad)
        if q_goal is None:
            return {"ok": False, "fault": {"kind": "UnreachablePose"}}
        frame = self._camera.capture(self._profile.cameras[0])
        cur_caps = self._arm.get_world_capsules()
        ee_now, _ = self._arm.get_ee_pose()
        delta = (target_xyz - ee_now).astype(np.float32)
        swept = []
        for alpha in (0.25, 0.5, 0.75, 1.0):
            shifted = cur_caps.copy()
            shifted[:, 0:3] += delta * alpha
            shifted[:, 3:6] += delta * alpha
            swept.append(shifted)
        min_d, worst = self._rgbd.check_capsules_clearance(
            frame,
            self._profile,
            table_z=self._table_z,
            cur_arm_caps=cur_caps,
            query_caps=np.vstack(swept),
        )
        if min_d < min_clearance_m:
            return {"ok": False, "fault": {"kind": "SweptCollision", "capsule_idx": worst, "clearance_m": round(min_d, 4)}}
        self._move_joints_safe(q_goal)
        return {"ok": True}

    def execute_skill(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "tag_object":
            cid = int(args["cluster_id"])
            cl = next((c for c in self._last_clusters if c["cluster_id"] == cid), None)
            if cl is None:
                return {"ok": False, "fault": {"kind": "InvalidTarget"}}
            sig = compute_visual_sig_py(cl["centroid"], cl["half_extents"], cl.get("mean_rgb"), cl.get("rgb_std"))
            self._tags[str(args["label"])] = {
                "pos_world": list(cl["centroid"]),
                "half_extents": list(cl["half_extents"]),
                "quat_world": list(cl["quat_world"]),
                "mean_rgb": cl.get("mean_rgb"),
                "visual_sig": sig.tolist(),
                "is_container": bool(args.get("is_container", False)),
            }
            return {"ok": True, "tagged": args["label"], "pos_world": cl["centroid"]}

        if name == "carry":
            src = self._tags.get(str(args.get("label", "")))
            if src is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            dst_xyz = args.get("target_xyz")
            if dst_xyz is None:
                dst_obj = self._tags.get(str(args.get("target_label", "")))
                if dst_obj is None:
                    return {"ok": False, "fault": {"kind": "InvalidTarget"}}
                dst_xyz = [dst_obj["pos_world"][0], dst_obj["pos_world"][1], dst_obj["pos_world"][2] + dst_obj["half_extents"][2] + 0.035]
            p = np.asarray(src["pos_world"], dtype=np.float64)
            d = np.asarray(dst_xyz, dtype=np.float64)
            _, yaw = self._arm.get_ee_pose()
            hover_p = np.array([p[0], p[1], max(p[2] + 0.16, self._table_z + 0.22)])
            hover_d = np.array([d[0], d[1], max(d[2] + 0.16, self._table_z + 0.22)])
            with self._bus_lock:
                self._arm.command_gripper(False)
            for wp, min_c in ((hover_p, 0.015), (p, 0.0), (hover_p, 0.0)):
                r = self._move_ee_checked(wp, yaw, min_clearance_m=min_c)
                if not r["ok"]:
                    return r
                if np.allclose(wp, p):
                    with self._bus_lock:
                        self._arm.command_gripper(True)
                    if self._arm.get_jaw_width_m() <= 0.0018:
                        with self._bus_lock:
                            self._arm.command_gripper(False)
                        return {"ok": False, "fault": {"kind": "GripperEmpty"}}
            for wp, min_c in ((hover_d, 0.015), (d, 0.0)):
                r = self._move_ee_checked(wp, yaw, min_clearance_m=min_c)
                if not r["ok"]:
                    return r
            with self._bus_lock:
                self._arm.command_gripper(False)
            self._move_ee_checked(hover_d, yaw, min_clearance_m=0.0)
            return {"ok": True, "steps": self._steps}

        raise ValueError(f"Unsupported hardware skill {name!r}")

    def check_success(self) -> bool:
        return False

    def close(self) -> None:
        """Drop-proof physical teardown: vertical retreat -> smooth <= 0.50 rad/s park -> shutdown."""
        if self._closed:
            return
        self._closed = True
        self._stop_hb.set()
        self._hb_thread.join(timeout=1.0)
        try:
            ee_pos, ee_yaw = self._arm.get_ee_pose()
            safe_z = max(float(ee_pos[2]), self._table_z + 0.18)
            if safe_z > float(ee_pos[2]) + 0.01:
                q_retreat = self._arm.solve_ik(np.array([ee_pos[0], ee_pos[1], safe_z]), ee_yaw)
                if q_retreat is not None:
                    self._move_joints_safe(q_retreat, max_vel_rad_s=DEFAULT_JOINT_VEL_LIMIT_RAD_S)
            self._move_joints_safe(self._arm.get_park_joint_positions(), max_vel_rad_s=DEFAULT_JOINT_VEL_LIMIT_RAD_S)
        finally:
            with self._bus_lock:
                self._arm.shutdown_after_park()
            self._camera.close()
