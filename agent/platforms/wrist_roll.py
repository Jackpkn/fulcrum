"""Joint-space wrist roll: turn the hand about its own axis with joint 7 while the arm holds the grip point.

Used to turn a gripped cap. A Cartesian yaw command makes the whole arm re-orient the hand, so the grip
point sweeps around the joint-7 axis under the controller's compliance and the thread's reaction torque, and
walks off the cap. Here, for the arm the skills drive, the controller's arm torques are replaced every physics
step by:

  - joint 7: a stiff PD to a target that ramps the hand's roll by the requested world-yaw change;
  - the grip point: a Cartesian spring-damper in the horizontal plane holding it on its start xy (the cap's
    axis), a constant downward force `press_n` and damping only along the vertical, so the thread can lift
    the hand by its pitch;
  - the hand's tilt: a rotational spring holding the approach axis on its start direction (no roll term:
    joint 7 owns the roll);
  - joints 1..6: a weak posture spring toward the start configuration (null-space drift only);
  - plus the controller's own gravity and Coriolis compensation (`qfrc_bias`).

The robot's gripper and every other arm keep their normal control. Gains are set from the arm's own mass
matrix so they are critically damped, not tuned per object.
"""

from __future__ import annotations

import os
from typing import Any

import mujoco
import numpy as np

# Natural frequencies (Hz) of the loops; the gains follow from the arm's mass matrix at the start pose.
XY_HZ = 6.0
TILT_HZ = 6.0
ROLL_HZ = 4.0
POSTURE_HZ = 0.8
ROLL_RATE_RAD_S = 1.2
# Vertical damping ratio relative to the xy loop (the hand floats vertically, it is only damped).
Z_DAMPING_FRAC = 0.5
DONE_TOL_RAD = 0.03
# The roll target stays this far inside joint 7's range: at the hard stop the task-space controller that takes
# over after the roll swings the hand (its posture term pulls the pinned joint and the other joints move instead).
JOINT_MARGIN_RAD = 0.35
SETTLE_POLICY_STEPS = 6
# A policy step that advances joint 7 by less than this share of the ramp increment counts as stalled.
STALL_FRAC = 0.15
STALL_STEPS = 8


def _site_jacobians(model: Any, data: Any, site_id: int, dof: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    return jacp[:, dof], jacr[:, dof]


def _task_mass(jac: np.ndarray, m_inv: np.ndarray) -> float:
    """Effective mass (or inertia) of a task direction set: the mean eigenvalue of (J M^-1 J^T)^-1."""
    lam_inv = jac @ m_inv @ jac.T
    return float(np.mean(1.0 / np.clip(np.linalg.eigvalsh(lam_inv), 1e-9, None)))


class _RollLaw:
    """Per-physics-step torque law for one roll; built at the start pose."""

    def __init__(self, sim: Any, robot: Any, site_id: int, delta_yaw_rad: float, press_n: float) -> None:
        self.model, self.data = sim.model._model, sim.data._data
        self.robot = robot
        self.site = site_id
        self.qpos_idx = np.asarray(robot._ref_joint_pos_indexes)
        self.dof = np.asarray(robot._ref_joint_vel_indexes)
        self.act = np.asarray(robot._ref_joint_actuator_indexes)
        self.q0 = self.data.qpos[self.qpos_idx].copy()
        self.p0 = self.data.site_xpos[site_id].copy()
        self.axis0 = self.data.site_xmat[site_id].reshape(3, 3)[:, 2].copy()
        # A world-yaw change maps onto joint 7 through the joint's world axis: d(yaw) = d(q7) * (axis . z).
        j7 = int(self.model.dof_jntid[self.dof[6]])
        axis_z = float(self.data.xaxis[j7][2])
        if abs(axis_z) < 0.5:
            raise ValueError("wrist_roll needs the hand's roll axis near vertical")
        delta_q7 = float(delta_yaw_rad) / axis_z
        lo, hi = (float(v) for v in self.model.jnt_range[j7])
        self.q7_goal = float(np.clip(self.q0[6] + delta_q7, lo + JOINT_MARGIN_RAD, hi - JOINT_MARGIN_RAD))
        self.q7_ref = float(self.q0[6])
        self.sign = 1.0 if delta_q7 >= 0.0 else -1.0
        self.press_n = float(press_n)
        self.dt = float(self.model.opt.timestep)
        m_full = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, self.data, m_full)
        m_arm = m_full[np.ix_(self.dof, self.dof)]
        m_inv = np.linalg.inv(m_arm)
        jp, jr = _site_jacobians(self.model, self.data, site_id, self.dof)
        w = lambda hz: 2.0 * np.pi * hz  # noqa: E731
        m_xy = _task_mass(jp[:2], m_inv)
        i_tilt = _task_mass(jr[:2], m_inv)
        i7 = float(m_arm[6, 6])
        self.kp_xy, self.kd_xy = m_xy * w(XY_HZ) ** 2, 2.0 * m_xy * w(XY_HZ)
        self.kd_z = Z_DAMPING_FRAC * self.kd_xy
        self.kr, self.dr = i_tilt * w(TILT_HZ) ** 2, 2.0 * i_tilt * w(TILT_HZ)
        self.k7, self.d7 = i7 * w(ROLL_HZ) ** 2, 2.0 * i7 * w(ROLL_HZ)
        diag = np.diag(m_arm)[:6]
        self.kn, self.dn = diag * w(POSTURE_HZ) ** 2, 2.0 * diag * w(POSTURE_HZ)

    def torques(self) -> np.ndarray:
        d = self.data
        q, qd = d.qpos[self.qpos_idx], d.qvel[self.dof]
        jp, jr = _site_jacobians(self.model, d, self.site, self.dof)
        p = d.site_xpos[self.site]
        v, om = jp @ qd, jr @ qd
        force = np.zeros(3)
        force[:2] = self.kp_xy * (self.p0[:2] - p[:2]) - self.kd_xy * v[:2]
        force[2] = -self.press_n - self.kd_z * v[2]
        axis = d.site_xmat[self.site].reshape(3, 3)[:, 2]
        tilt_err = np.cross(axis, self.axis0)
        om_tilt = om - np.dot(om, axis) * axis
        moment = self.kr * tilt_err - self.dr * om_tilt
        tau = jp.T @ force + jr.T @ moment
        # Ramp the roll reference, never past the goal.
        step = ROLL_RATE_RAD_S * self.dt
        self.q7_ref = (
            min(self.q7_ref + step, self.q7_goal) if self.sign > 0 else max(self.q7_ref - step, self.q7_goal)
        )
        tau[6] += self.k7 * (self.q7_ref - q[6]) - self.d7 * qd[6]
        tau[:6] += self.kn * (self.q0[:6] - q[:6]) - self.dn * qd[:6]
        tau += d.qfrc_bias[self.dof]
        low, high = self.robot.torque_limits
        return np.clip(tau, low, high)


def wrist_roll(adapter: Any, delta_yaw_rad: float, press_n: float, max_steps: int | None = None) -> tuple[bool, bool]:
    """Turn the driven arm's hand by `delta_yaw_rad` of world yaw (about +z) with joint 7 alone.

    Returns `(reached, stalled)`.
    """
    sim = adapter._env.env.sim
    robot = adapter._robot()
    law = _RollLaw(sim, robot, adapter._grip_site_id, float(delta_yaw_rad), float(press_n))
    if os.environ.get("FULCRUM_ROLL_DEBUG"):
        print(f"[roll] dyaw={delta_yaw_rad:+.3f} q7 {law.q0[6]:+.3f}->{law.q7_goal:+.3f} ee_yaw={adapter._ee_yaw():+.3f}", flush=True)
    original = robot.control

    def control(action: Any, policy_step: bool = False) -> None:
        original(action, policy_step=policy_step)
        sim.data.ctrl[law.act] = law.torques()

    robot.control = control
    per_step = ROLL_RATE_RAD_S / float(adapter._env.env.control_freq)
    budget = max_steps if max_steps is not None else int(abs(law.q7_goal - law.q7_ref) / per_step) + 40
    hold = np.zeros(6, dtype=np.float64)
    reached = stalled = False
    slow = settle = 0
    try:
        for _ in range(budget):
            before = float(sim.data.qpos[law.qpos_idx[6]])
            if not adapter._step_env(np.array([*hold, adapter._gripper_cmd], dtype=np.float64)):
                break
            q7 = float(sim.data.qpos[law.qpos_idx[6]])
            ramping = abs(law.q7_ref - law.q7_goal) > 1e-9
            if abs(q7 - law.q7_goal) <= DONE_TOL_RAD:
                settle += 1
                if settle >= SETTLE_POLICY_STEPS:
                    reached = True
                    break
            elif not ramping:
                slow = slow + 1 if abs(q7 - before) < STALL_FRAC * per_step else 0
                if slow >= STALL_STEPS:
                    stalled = True
                    break
    finally:
        robot.control = original
        # The controller resumes from where the roll left the hand.
        adapter._robot().controller.update(force=True)
    return reached, stalled
