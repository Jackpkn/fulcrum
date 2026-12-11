"""Robosuite / MuJoCo 3 runtime compatibility, profile introspection, and RGB-D capture helpers."""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from agent.platforms.base import RgbdFrame, RobotProfile
from agent.platforms.native_core import linearize_opengl_depth

CAMERA_ALIASES: dict[str, str] = {
    "overhead_cam": "agentview",
    "agentview": "agentview",
    "wrist_cam": "robot0_eye_in_hand",
    "robot0_eye_in_hand": "robot0_eye_in_hand",
}


def bridge_gymnasium_for_libero() -> None:
    """Expose maintained `gymnasium` as `gym` before importing LIBERO's `venv.py`."""
    import gymnasium

    sys.modules.setdefault("gym", gymnasium)


def patch_robosuite_mujoco3_compat() -> None:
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


def disable_offscreen_camera_observables(rs_env: Any) -> None:
    """Disable per-step throwaway OpenGL camera renders during 20 Hz control ticks."""
    for obs_name, obs in getattr(rs_env, "_observables", {}).items():
        if "image" in obs_name or "depth" in obs_name:
            obs.set_active(False)
            obs.set_enabled(False)


def discover_mujoco_robot_profile(
    sim: Any,
    robots: Any,
    grip_site_id: int,
    profile_name: str,
    ee_pos: np.ndarray,
) -> tuple[RobotProfile, list[int]]:
    """Read exact DOF, base pose, kinematic reach, cameras, and finger limits from `sim.model`."""
    import mujoco

    m = sim.model
    d = sim.data

    dof = len(robots[0].robot_joints)
    if dof <= 0:
        raise RuntimeError("MuJoCo robot reported invalid DOF <= 0")

    finger_qpos_adrs: list[int] = []
    jaw_max = 0.0
    for jid in range(m.njnt):
        if int(m.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_SLIDE):
            jname = m.joint_id2name(jid) or ""
            if "finger" in jname.lower():
                adr = int(m.jnt_qposadr[jid])
                finger_qpos_adrs.append(adr)
                jaw_max += abs(float(m.jnt_range[jid, 1] - m.jnt_range[jid, 0]))
    if not finger_qpos_adrs or jaw_max <= 1e-4:
        raise RuntimeError("Could not discover sliding gripper finger joints from MuJoCo model")

    ee_body = int(m.site_bodyid[grip_site_id])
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
    ) + float(np.linalg.norm(d.site_xpos[grip_site_id] - d.xpos[chain[-1]]))
    if reach <= 0.10:
        raise RuntimeError(f"Invalid kinematic reach {reach:.4f}m discovered from MuJoCo model")

    cams = tuple(
        cname
        for cname in ("agentview", "robot0_eye_in_hand")
        if m.camera_name2id(cname) >= 0
    )
    if len(cams) < 2:
        raise RuntimeError(f"Expected agentview and robot0_eye_in_hand cameras, found {cams}")

    profile = RobotProfile(
        name=profile_name,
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
            float(ee_pos[2] - 0.02),
        ),
        cameras=cams,
        depth_source="robosuite_opengl_depth",
    )
    return profile, finger_qpos_adrs


def capture_mujoco_rgbd(
    sim: Any,
    camera: str,
    width: int,
    height: int,
    default_cam_size: int,
) -> RgbdFrame:
    """Render calibrated RGB + linearized metric depth (`RgbdFrame`) from `sim`."""
    if camera not in CAMERA_ALIASES:
        raise ValueError(f"Unknown LIBERO camera {camera!r}; supported: {sorted(CAMERA_ALIASES)}")
    cam_name = CAMERA_ALIASES[camera]
    w = int(width or default_cam_size)
    h = int(height or default_cam_size)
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


def capture_masked_wrist_rgbd(sim: Any, grip_site_id: int, cam_size: int) -> RgbdFrame:
    """Capture `robot0_eye_in_hand` RGB-D with near-field finger/bracket self-occlusion masked."""
    wr = capture_mujoco_rgbd(sim, "robot0_eye_in_hand", cam_size, cam_size, cam_size)
    grip_pos = np.asarray(sim.data.site_xpos[grip_site_id], dtype=np.float64)
    cam_pos = np.asarray(wr.cam_pos, dtype=np.float64)
    finger_reach_from_lens = float(np.linalg.norm(grip_pos - cam_pos)) + 0.028
    cleaned = wr.depth_m.copy()
    cleaned[cleaned < finger_reach_from_lens] = 0.0
    wr.depth_m = cleaned
    return wr


def discover_scene_object_root_bodies(sim: Any, grip_site_id: int) -> dict[str, str]:
    """Discover non-robot physical prop/fixture root bodies from `sim.model` for contact auditing."""
    m = getattr(sim.model, "_model", sim.model)
    ee_body = int(m.site_bodyid[grip_site_id])
    robot_bodies: set[int] = set()
    cur = ee_body
    while cur > 0:
        robot_bodies.add(cur)
        cur = int(m.body_parentid[cur])
    changed = True
    while changed:
        changed = False
        for bid in range(1, int(m.nbody)):
            if bid not in robot_bodies and int(m.body_parentid[bid]) in robot_bodies:
                robot_bodies.add(bid)
                changed = True

    skip_tokens = ("robot", "panda", "mount", "base", "table", "floor", "wall", "room", "arena", "camera")
    roots: dict[str, str] = {}
    for bid in range(1, int(m.nbody)):
        if bid in robot_bodies or int(m.body_parentid[bid]) != 0:
            continue
        bname = str(sim.model.body_id2name(bid) or f"body_{bid}")
        low = bname.lower()
        if any(tok in low for tok in skip_tokens):
            continue
        roots[bname] = bname
    return roots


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
    return (u, v) if (4 <= u < w - 4 and 4 <= v < h - 4) else None


def draw_som_overlay(
    frame: RgbdFrame,
    clusters: list[dict[str, Any]],
    tags: dict[str, dict[str, Any]],
    *,
    draw_ruler: bool = True,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """Render non-occluding offset Set-of-Mark badges and subtle pixel coordinate ruler ticks."""
    img = Image.fromarray(frame.rgb)
    draw = ImageDraw.Draw(img)
    h, w = frame.rgb.shape[:2]

    if draw_ruler:
        for u in range(64, w, 64):
            draw.line([u, 0, u, 7], fill=(255, 255, 255), width=2)
            draw.line([u, 0, u, 7], fill=(20, 24, 30), width=1)
            draw.rectangle([u - 11, 8, u + 12, 18], fill=(20, 24, 30))
            draw.text((u - 9, 9), str(u), fill=(240, 244, 248))
        for v in range(64, h, 64):
            draw.line([0, v, 7, v], fill=(255, 255, 255), width=2)
            draw.line([0, v, 7, v], fill=(20, 24, 30), width=1)
            draw.rectangle([8, v - 5, 31, v + 5], fill=(20, 24, 30))
            draw.text((10, v - 4), str(v), fill=(240, 244, 248))

    projected: list[dict[str, Any]] = []
    for cl in clusters:
        cid = cl["cluster_id"]
        tag = None
        for lbl, meta in tags.items():
            if float(np.linalg.norm(np.asarray(meta["pos_world"]) - np.asarray(cl["centroid"]))) < 0.045:
                tag = lbl
                break
        badge = f"[{cid}:{tag}]" if tag else f"[{cid}]"
        uv = _project_point_to_frame(frame, cl["centroid"])
        if uv is not None:
            u, v = uv
            accent = (18, 138, 68) if tag else (20, 24, 30)
            draw.ellipse([u - 3, v - 3, u + 3, v + 3], outline=(255, 255, 255), width=2)
            draw.ellipse([u - 2, v - 2, u + 2, v + 2], fill=accent)
            by = max(22, v - 18)
            draw.line([u, v - 3, u, by + 7], fill=(255, 255, 255), width=2)
            draw.line([u, v - 3, u, by + 7], fill=accent, width=1)
            box_w = 6 * len(badge) + 8
            bx0 = max(34, min(w - box_w - 2, u - box_w // 2))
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
    return img, projected
