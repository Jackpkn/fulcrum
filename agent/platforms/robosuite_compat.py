"""Robosuite / MuJoCo 3 runtime compatibility, profile introspection, and RGB-D capture helpers."""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np

from agent.platforms.base import RgbdFrame, RobotProfile
from agent.platforms.rgbd_geometry import linearize_opengl_depth

CAMERA_ALIASES: dict[str, str] = {
    "overhead_cam": "agentview",
    "agentview": "agentview",
    "wrist_cam": "robot0_eye_in_hand",
    "robot0_eye_in_hand": "robot0_eye_in_hand",
    "robot1_eye_in_hand": "robot1_eye_in_hand",  # the second arm's wrist camera in two-arm scenes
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
    _patch_arm_mass_block()


# Above this many DOFs (a deformable's flex vertices add 3 each) the full nv x nv mass matrix robosuite
# builds every control tick is gigabytes; below it the original path is kept bit-for-bit.
_FULL_MASS_MATRIX_MAX_NV = 512


def _patch_arm_mass_block() -> None:
    """robosuite's controllers densify the whole mass matrix each tick only to keep the arm's block.
    With a cloth in the scene compute just that block: column j of M is `M e_j` (`mj_mulM`, exact)."""
    import mujoco
    from robosuite.controllers.base_controller import Controller  # type: ignore[import-not-found]

    if getattr(Controller, "_fulcrum_arm_mass_block", False):
        return
    original_update = Controller.update

    def update(self: Any, force: bool = False) -> None:
        model = self.sim.model._model
        if model.nv <= _FULL_MASS_MATRIX_MAX_NV or not (self.new_update or force):
            original_update(self, force)
            return
        self.sim.forward()
        data = self.sim.data
        sid = self.sim.model.site_name2id(self.eef_name)
        self.ee_pos = np.array(data.site_xpos[sid])
        self.ee_ori_mat = np.array(data.site_xmat[sid].reshape([3, 3]))
        self.ee_pos_vel = np.array(data.get_site_xvelp(self.eef_name))
        self.ee_ori_vel = np.array(data.get_site_xvelr(self.eef_name))
        self.joint_pos = np.array(data.qpos[self.qpos_index])
        self.joint_vel = np.array(data.qvel[self.qvel_index])
        self.J_pos = np.array(data.get_site_jacp(self.eef_name).reshape((3, -1))[:, self.qvel_index])
        self.J_ori = np.array(data.get_site_jacr(self.eef_name).reshape((3, -1))[:, self.qvel_index])
        self.J_full = np.array(np.vstack([self.J_pos, self.J_ori]))
        idx = np.asarray(self.qvel_index)
        probe, col = np.zeros(model.nv), np.zeros(model.nv)
        block = np.zeros((len(idx), len(idx)))
        for j, dof in enumerate(idx):
            probe[dof] = 1.0
            mujoco.mj_mulM(model, data._data, col, probe)
            probe[dof] = 0.0
            block[:, j] = col[idx]
        self.mass_matrix = block
        self.new_update = False

    Controller.update = update
    Controller._fulcrum_arm_mass_block = True


def disable_offscreen_camera_observables(rs_env: Any) -> None:
    """Disable per-step throwaway OpenGL camera renders during 20 Hz control ticks."""
    for obs_name, obs in getattr(rs_env, "_observables", {}).items():
        if "image" in obs_name or "depth" in obs_name:
            obs.set_active(False)
            obs.set_enabled(False)


def fingertip_reach_m(sim: Any, grip_site_id: int) -> float:
    """How far the gripper's collision geometry reaches past the grip point along the approach axis (the grip
    site's z). Rigid in the hand frame; the fingers only slide across that axis."""
    m, d = sim.model, sim.data
    prefix = (m.site_id2name(grip_site_id) or "").split("grip_site")[0]
    site = np.asarray(d.site_xpos[grip_site_id], dtype=np.float64)
    axis = np.asarray(d.site_xmat[grip_site_id], dtype=np.float64).reshape(3, 3)[:, 2]
    reach = 0.0
    for g in range(m.ngeom):
        body = m.body_id2name(int(m.geom_bodyid[g])) or ""
        if not prefix or not body.startswith(prefix) or not (m.geom_contype[g] | m.geom_conaffinity[g]):
            continue
        rot = np.asarray(d.geom_xmat[g], dtype=np.float64).reshape(3, 3)
        if int(m.geom_type[g]) == 7:  # mesh: its vertices
            adr, n = int(m.mesh_vertadr[m.geom_dataid[g]]), int(m.mesh_vertnum[m.geom_dataid[g]])
            pts = m.mesh_vert[adr : adr + n] @ rot.T + d.geom_xpos[g]
        elif int(m.geom_type[g]) == 6:  # box: its corners
            signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
            pts = (signs * m.geom_size[g]) @ rot.T + d.geom_xpos[g]
        else:  # other primitives: their bounding sphere along the axis
            pts = np.asarray(d.geom_xpos[g])[None, :] + axis * float(m.geom_rbound[g])
        reach = max(reach, float(((pts - site) @ axis).max()))
    return reach


def discover_mujoco_robot_profile(
    sim: Any,
    robots: Any,
    grip_site_id: int,
    profile_name: str,
    ee_pos: np.ndarray,
    reach_ceiling: bool = False,
    *,
    robot_index: int = 0,
    finger_prefix: str | None = None,
) -> tuple[RobotProfile, list[int]]:
    """Read exact DOF, base pose, kinematic reach, cameras, and finger limits from `sim.model`.

    The workspace ceiling is the start EE height (tabletop scenes), or with `reach_ceiling` the top of the
    arm's kinematic envelope (arm root + reach), for scenes with overhead fixtures such as wall cabinets.
    """
    import mujoco

    m = sim.model
    d = sim.data

    arm = robots[robot_index]
    dof = len(arm.robot_joints)
    if dof <= 0:
        raise RuntimeError("MuJoCo robot reported invalid DOF <= 0")

    finger_qpos_adrs: list[int] = []
    jaw_max = 0.0
    for jid in range(m.njnt):
        if int(m.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_SLIDE):
            jname = m.joint_id2name(jid) or ""
            if "finger" in jname.lower() and (finger_prefix is None or jname.startswith(finger_prefix)):
                adr = int(m.jnt_qposadr[jid])
                finger_qpos_adrs.append(adr)
                jaw_max += abs(float(m.jnt_range[jid, 1] - m.jnt_range[jid, 0]))
    if not finger_qpos_adrs or jaw_max <= 1e-4:
        raise RuntimeError("Could not discover sliding gripper finger joints from MuJoCo model")

    # The arm starts at the body carrying its first joint; anything above it (a fixed mount, or a mobile
    # base and torso) only places the arm and is not part of its reach.
    arm_root = int(m.body_parentid[int(m.jnt_bodyid[m.joint_name2id(arm.robot_joints[0])])])
    ee_body = int(m.site_bodyid[grip_site_id])
    chain: list[int] = []
    cur = ee_body
    while cur > 0:
        chain.append(cur)
        if cur == arm_root:
            break
        cur = int(m.body_parentid[cur])
    chain.reverse()
    if not chain or chain[0] != arm_root:
        raise RuntimeError("Could not trace the kinematic arm chain from the gripper site to the arm root")

    base_pos = tuple(float(v) for v in d.xpos[chain[0]])
    reach = sum(
        float(np.linalg.norm(d.xpos[chain[i + 1]] - d.xpos[chain[i]])) for i in range(len(chain) - 1)
    ) + float(np.linalg.norm(d.site_xpos[grip_site_id] - d.xpos[chain[-1]]))
    if reach <= 0.10:
        raise RuntimeError(f"Invalid kinematic reach {reach:.4f}m discovered from MuJoCo model")

    wrist_cam = f"robot{robot_index}_eye_in_hand"
    cams = tuple(
        cname
        for cname in ("agentview", wrist_cam)
        if m.camera_name2id(cname) >= 0
    )
    if len(cams) < 2:
        raise RuntimeError(f"Expected agentview and {wrist_cam} cameras, found {cams}")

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
            float(base_pos[2] + reach) if reach_ceiling else float(ee_pos[2] - 0.02),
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


def capture_masked_wrist_rgbd(
    sim: Any, grip_site_id: int, cam_size: int, wrist_cam: str = "robot0_eye_in_hand"
) -> RgbdFrame:
    """Capture `robot0_eye_in_hand` RGB-D with near-field finger/bracket self-occlusion masked."""
    wr = capture_mujoco_rgbd(sim, wrist_cam, cam_size, cam_size, cam_size)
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
