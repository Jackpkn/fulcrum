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
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from agent.platforms.base import (
    NativeRgbdPerception,
    PlatformAdapter,
    RgbdFrame,
    RobotProfile,
)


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


def _linearize_opengl_depth(depth_buf: np.ndarray, znear: float, zfar: float) -> np.ndarray:
    """Convert normalized MuJoCo/robosuite OpenGL depth buffer [0, 1] into metric Z-depth (m)."""
    d = np.asarray(depth_buf, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    denom = np.maximum(1.0 - d * (1.0 - znear / max(zfar, 1e-6)), 1e-6)
    return (znear / denom).astype(np.float32)


def _project_point_to_frame(frame: RgbdFrame, pt: list[float]) -> tuple[int, int] | None:
    h, w = frame.rgb.shape[:2]
    cam_pos = np.asarray(frame.cam_pos, dtype=np.float64)
    cam_mat = np.asarray(frame.cam_rot, dtype=np.float64).reshape(3, 3)
    p_cam = cam_mat.T @ (np.asarray(pt, dtype=np.float64) - cam_pos)
    depth = -float(p_cam[2])
    if depth <= 0.05:
        return None
    u = int(round(frame.cx + frame.fx * (float(p_cam[0]) / depth)))
    v = int(round(frame.cy - frame.fy * (float(p_cam[1]) / depth)))
    if 4 <= u < w - 4 and 4 <= v < h - 4:
        return (u, v)
    return None


class LiberoAdapter(PlatformAdapter):
    """LIBERO-Long / LIBERO-100 single-arm Franka Panda Platform Adapter (`Omega_libero`)."""

    def __init__(
        self,
        suite_name: str = "libero_10",
        task_id: int = 0,
        init_state_idx: int = 0,
        camera_size: int = 384,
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
        self._gripper_cmd = -1.0  # -1 = open, +1 = closed in robosuite OSC_POSE
        self._table_z = 0.42
        self._total_steps = 0
        self._home_ee = np.zeros(3, dtype=np.float64)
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

        # Derive workspace crop directly from initial EE pose (zero hardcoded table height:
        # adapts automatically to living room 0.42m, study 0.74m, and kitchen 0.90m tables!).
        ee = self._ee_pos()
        self._home_ee = ee.copy()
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
        return self.observe_world()

    def _ee_pos(self) -> np.ndarray:
        return np.asarray(self._last_obs["robot0_eef_pos"], dtype=np.float64)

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
        depth_m = _linearize_opengl_depth(raw_depth, znear, zfar)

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

        return {
            "task": self.task_language,
            "table_z": round(table_z, 4),
            "total_steps": self._total_steps,
            "telemetry": {
                "ee_pos": [round(float(v), 4) for v in self._ee_pos()],
                "gripper_closed": self._gripper_cmd > 0.0,
            },
            "objects": [{"label": k, **v} for k, v in self._tags.items()],
            "clusters": clusters,
            "success": self.check_success(),
        }

    def render_som_views_b64(self) -> tuple[str, str, list[dict[str, Any]]]:
        """Render clean offset Set-of-Mark `agentview` + `robot0_eye_in_hand` PNGs for any VLM."""
        ov = self.capture_rgbd("agentview", self._cam_size, self._cam_size)
        wr = self.capture_rgbd("robot0_eye_in_hand", self._cam_size, self._cam_size)

        img = Image.fromarray(ov.rgb)
        draw = ImageDraw.Draw(img)
        h, w = ov.rgb.shape[:2]

        # Match tagged names by proximity to clusters for badge clarity.
        projected: list[dict[str, Any]] = []
        for cl in self._last_clusters:
            cid = cl["cluster_id"]
            tag = None
            for lbl, meta in self._tags.items():
                if float(np.linalg.norm(np.asarray(meta["pos_world"]) - np.asarray(cl["centroid"]))) < 0.04:
                    tag = lbl
                    break
            badge = f"[{cid}:{tag}]" if tag else f"[{cid}]"
            uv = _project_point_to_frame(ov, cl["centroid"])
            if uv is not None:
                u, v = uv
                accent = (18, 138, 68) if tag else (20, 24, 30)
                draw.ellipse([u - 3, v - 3, u + 3, v + 3], outline=(255, 255, 255), width=2)
                draw.ellipse([u - 2, v - 2, u + 2, v + 2], fill=accent)
                by = max(12, v - 18)
                draw.line([u, v - 3, u, by + 7], fill=(255, 255, 255), width=2)
                draw.line([u, v - 3, u, by + 7], fill=accent, width=1)
                box_w = 6 * len(badge) + 8
                bx0 = max(2, min(w - box_w - 2, u - box_w // 2))
                draw.rectangle([bx0, by - 7, bx0 + box_w, by + 7], fill=(255, 255, 255), outline=accent, width=1)
                draw.text((bx0 + 4, by - 5), badge, fill=accent)
            projected.append(
                {
                    "cluster_id": cid,
                    "tagged_label": tag,
                    "pixel_uv": list(uv) if uv is not None else None,
                    "centroid": cl["centroid"],
                    "half_extents": cl["half_extents"],
                }
            )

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
        max_steps: int = 75,
        tol_m: float = 0.012,
        stop_on_stall: bool = False,
    ) -> bool:
        """Closed-loop OSC_POSE Cartesian transit with workspace bounds check and stall reflex."""
        ws_min = np.asarray(self._profile.workspace_min_m, dtype=np.float64) - np.array([0.08, 0.08, 0.04])
        ws_max = np.asarray(self._profile.workspace_max_m, dtype=np.float64) + np.array([0.08, 0.08, 0.35])
        if np.any(target_xyz < ws_min) or np.any(target_xyz > ws_max):
            return False

        prev_pos = self._ee_pos()
        stall_cnt = 0
        for _ in range(max_steps):
            cur = self._ee_pos()
            err = target_xyz - cur
            if float(np.linalg.norm(err)) <= tol_m:
                return True
            if stop_on_stall and float(np.linalg.norm(cur - prev_pos)) < 0.0007:
                stall_cnt += 1
                if stall_cnt >= 6:
                    return True
            else:
                stall_cnt = 0
            prev_pos = cur
            delta = np.clip(err * 11.0, -0.95, 0.95)
            action = np.array([delta[0], delta[1], delta[2], 0.0, 0.0, 0.0, self._gripper_cmd], dtype=np.float64)
            self._last_obs, _, _, _ = self._env.step(action)
            self._total_steps += 1
        return float(np.linalg.norm(target_xyz - self._ee_pos())) <= tol_m * 2.8

    def _set_gripper(self, closed: bool, settle_steps: int = 16) -> None:
        self._gripper_cmd = 1.0 if closed else -1.0
        action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self._gripper_cmd], dtype=np.float64)
        for _ in range(settle_steps):
            self._last_obs, _, _, _ = self._env.step(action)
            self._total_steps += 1

    def _view_ray_xy(self, pt_xyz: np.ndarray) -> np.ndarray:
        """Unit horizontal vector from `agentview` camera toward `pt_xyz` (for single-view depth thickness compensation)."""
        sim = self._env.env.sim
        cid = sim.model.camera_name2id("agentview")
        cpos = np.asarray(sim.data.cam_xpos[cid], dtype=np.float64)
        d = pt_xyz[:2] - cpos[:2]
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-6 else np.array([-1.0, 0.0], dtype=np.float64)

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
                "is_container": bool(args.get("is_container", False)),
            }
            return {"ok": True, "tagged": args["label"], "pos_world": cl["centroid"]}

        if name == "pick":
            obj = self._tags.get(str(args["label"]))
            if obj is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            p = np.asarray(obj["pos_world"], dtype=np.float64).copy()
            he = obj["half_extents"]
            # Compensate single-view front-surface depth bias (~30% of narrow radius along camera ray).
            ray = self._view_ray_xy(p)
            p[:2] += ray * min(0.015, 0.30 * min(float(he[0]), float(he[1])))
            hz = float(he[2])
            hover_z = max(p[2] + hz + 0.16, self._table_z + 0.24)
            grasp_z = max(self._table_z + 0.016, p[2] + min(0.012, hz * 0.15))
            self._set_gripper(False, 8)
            if not self._move_cartesian(np.array([p[0], p[1], hover_z])):
                return {"ok": False, "fault": {"kind": "UnreachablePose"}}
            if not self._move_cartesian(np.array([p[0], p[1], grasp_z]), stop_on_stall=True):
                return {"ok": False, "fault": {"kind": "UnreachablePose"}}
            self._set_gripper(True, 18)
            self._move_cartesian(np.array([p[0], p[1], hover_z + 0.06]))
            return {"ok": True, "success": self.check_success(), "steps": self._total_steps}

        if name == "place":
            dst = np.asarray(args["xyz"], dtype=np.float64)
            hover_z = max(dst[2] + 0.16, self._table_z + 0.28)
            if not self._move_cartesian(np.array([dst[0], dst[1], hover_z])):
                return {"ok": False, "fault": {"kind": "UnreachablePose"}}
            self._move_cartesian(np.array([dst[0], dst[1], max(self._table_z + 0.03, dst[2])]), stop_on_stall=True)
            self._set_gripper(False, 14)
            self._move_cartesian(np.array([dst[0], dst[1], hover_z]))
            self._move_cartesian(self._home_ee)
            return {"ok": True, "success": self.check_success(), "steps": self._total_steps}

        if name in ("carry", "insert"):
            src_label = str(args.get("label") or args.get("source_label"))
            dst_label = args.get("target_label") or args.get("receptacle_label")
            if src_label not in self._tags:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            if dst_label and dst_label in self._tags:
                dst_obj = self._tags[str(dst_label)]
                dp = np.asarray(dst_obj["pos_world"], dtype=np.float64).copy()
                dhe = dst_obj["half_extents"]
                # Single-view depth on containers sees the front face; nudge slightly inward (<=1.5cm)
                # without overshooting the far lip of the basket.
                if dst_obj.get("is_container") or min(float(dhe[0]), float(dhe[1])) > 0.055:
                    ray = self._view_ray_xy(dp)
                    dp[:2] += ray * min(0.015, 0.18 * min(float(dhe[0]), float(dhe[1])))
                drop_z = float(dp[2]) + float(dhe[2]) + (0.045 if name == "insert" or dst_obj.get("is_container") else 0.030)
                dst_xyz = [float(dp[0]), float(dp[1]), drop_z]
            elif args.get("target_xyz") is not None:
                dst_xyz = [float(v) for v in args["target_xyz"]]
            else:
                return {"ok": False, "fault": {"kind": "InvalidTarget"}}

            r_pick = self.execute_skill("pick", {"label": src_label})
            if not r_pick.get("ok"):
                return r_pick
            res = self.execute_skill("place", {"xyz": dst_xyz})
            if res.get("ok"):
                self._tags[src_label]["pos_world"] = [
                    float(dst_xyz[0]),
                    float(dst_xyz[1]),
                    float(self._tags[src_label]["pos_world"][2]),
                ]
            return res

        if name == "push":
            obj = self._tags.get(str(args["label"]))
            if obj is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            p = np.asarray(obj["pos_world"], dtype=np.float64)
            t = np.asarray(args["target_xyz"], dtype=np.float64)
            d = t[:2] - p[:2]
            dn = float(np.linalg.norm(d))
            if dn < 0.01:
                return {"ok": True, "success": self.check_success()}
            u = d / dn
            behind = np.array([p[0] - u[0] * 0.08, p[1] - u[1] * 0.08, max(self._table_z + 0.025, p[2])])
            end = np.array([t[0] - u[0] * 0.02, t[1] - u[1] * 0.02, max(self._table_z + 0.025, p[2])])
            self._set_gripper(True, 8)
            self._move_cartesian(np.array([behind[0], behind[1], self._table_z + 0.20]))
            self._move_cartesian(behind)
            self._move_cartesian(end, stop_on_stall=True)
            self._move_cartesian(np.array([end[0], end[1], self._table_z + 0.22]))
            obj["pos_world"] = [float(t[0]), float(t[1]), float(obj["pos_world"][2])]
            return {"ok": True, "success": self.check_success(), "steps": self._total_steps}

        if name == "press":
            obj = self._tags.get(str(args["label"]))
            if obj is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            p = np.asarray(obj["pos_world"], dtype=np.float64)
            self._set_gripper(True, 8)
            self._move_cartesian(p + np.array([0.0, 0.0, 0.12]))
            self._move_cartesian(p + np.array([0.0, 0.0, 0.005]), stop_on_stall=True)
            self._move_cartesian(p + np.array([0.0, 0.0, 0.14]))
            return {"ok": True, "success": self.check_success(), "steps": self._total_steps}

        if name == "pull_articulated":
            obj = self._tags.get(str(args["handle_label"]))
            if obj is None:
                return {"ok": False, "fault": {"kind": "TrackingLost"}}
            p = np.asarray(obj["pos_world"], dtype=np.float64)
            ax_raw = np.asarray(args.get("pull_axis_hint", [-1.0, 0.0, 0.0]), dtype=np.float64)
            an = float(np.linalg.norm(ax_raw))
            ax = ax_raw / an if an > 1e-6 else np.array([-1.0, 0.0, 0.0])
            dist = float(args.get("distance_m", 0.14))
            self._set_gripper(False, 8)
            self._move_cartesian(np.array([p[0], p[1], p[2] + 0.14]))
            self._move_cartesian(p, stop_on_stall=True)
            self._set_gripper(True, 18)
            self._move_cartesian(p + ax * dist, max_steps=90, stop_on_stall=True)
            self._set_gripper(False, 12)
            self._move_cartesian(self._ee_pos() + np.array([0.0, 0.0, 0.14]))
            return {"ok": True, "success": self.check_success(), "steps": self._total_steps}

        raise ValueError(f"Unsupported LIBERO adapter skill: {name!r}")

    def check_success(self) -> bool:
        return bool(self._env.check_success())

    def close(self) -> None:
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
