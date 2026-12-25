//! Certified motion planning and 1 kHz shielded path execution for `SkillContext`.

use crate::backend::RobotBackend;
use crate::blocker::BlockerAnalyzer;
use crate::fabric::GeometricFabricController;
use crate::observer::ContactReflex;
use crate::planner::{IkQuery, rotation_error_vec};
use crate::shield::{SafetyShield, ShieldAction};
use crate::skills::SkillContext;
use crate::skills::closing::{Stand, is_moving, picture_age_s};
use crate::skills::look_again::{CAREFUL_M_S, MOST_DETOURS};
use crate::skills::pace::{Knot, Pace};
use crate::skills::pick::MIN_GRIP_DEPTH_M;
use crate::skills::touching::firm;
use crate::swept::{HeldVolume, ObstacleSet, segment_motion_bound_m};
use fulcrum_types::{ControllerMode, FaultKind, ObjectKey, ObjectSlot, SafetyFault};
use nalgebra::{Matrix3, Vector3};
use std::time::Instant;

/// A free motion has arrived this near its end (m). The next one starts from where the hand is, and the last millimetres
/// take as long as ten centimetres.
const NEARLY_M: f64 = 0.008;

impl<'a> SkillContext<'a> {
    /// Plan a certified collision-free path to `(target_pos, target_rot)` with automatic
    /// `BlockedBy` attribution if no collision-free corridor exists. `contact` lists objects that
    /// only the fingers / held payload may touch during this motion.
    pub fn plan_verified_to_pose(
        &mut self,
        backend: &dyn RobotBackend,
        target_pos: Vector3<f64>,
        target_rot: Matrix3<f64>,
        subject: ObjectKey,
        contact: &[ObjectKey],
    ) -> Result<(Vec<Vec<f64>>, f32), SafetyFault> {
        let t_plan = Instant::now();
        self.claim_payload_voxels(backend);
        if !subject.is_empty() {
            self.mem.hand_goal = Some([target_pos.x, target_pos.y, target_pos.z].map(|v| v as f32));
        }
        let scope = self.scope(contact);
        let q_start = backend.state().q;
        let obs = ObstacleSet::from_memory(self.mem, scope, self.held);
        let query = IkQuery {
            target_pos,
            target_rot,
            pos_tol_m: self.cfg.spatial.safety_clearance_m as f64 * 0.5,
            rot_tol_rad: self.cfg.motion.ik_rot_tol_rad,
        };
        let q_goal = match self.planner.solve_clear_target_config(
            backend,
            self.verifier,
            &obs,
            self.held,
            &self.cfg.spatial,
            &self.cfg.motion,
            &q_start,
            &query,
        ) {
            Ok(q) => q,
            Err(fault) => {
                self.trace.plan_us += t_plan.elapsed().as_micros() as u64;
                if fault.kind == FaultKind::SweptCollision && !subject.is_empty() {
                    if let Ok(q_kin) = self.planner.solve_target_config(
                        backend,
                        &q_start,
                        target_pos,
                        target_rot,
                        query.pos_tol_m,
                        query.rot_tol_rad,
                    ) {
                        if let Some(blocked) =
                            self.diagnose_blocker(backend, &q_start, &q_kin, subject)
                        {
                            return Err(blocked);
                        }
                    }
                }
                return Err(fault);
            }
        };
        match self.planner.plan_path(
            backend,
            self.mem,
            self.verifier,
            &self.cfg.motion,
            &q_start,
            &q_goal,
            scope,
            self.held,
        ) {
            Ok(path) => {
                let clear = self
                    .verifier
                    .verify_path(backend, self.mem, &path, scope, self.held)?;
                self.min_clearance_m = self.min_clearance_m.min(clear);
                self.trace.plan_us += t_plan.elapsed().as_micros() as u64;
                Ok((path, clear))
            }
            Err(fault) => {
                self.trace.plan_us += t_plan.elapsed().as_micros() as u64;
                if !subject.is_empty() {
                    if let Some(blocked) =
                        self.diagnose_blocker(backend, &q_start, &q_goal, subject)
                    {
                        return Err(blocked);
                    }
                }
                Err(fault)
            }
        }
    }

    /// Clearance margin (m) of the kinematic IK configuration reaching `(pos, rot)` under a contact
    /// scope; `-inf` if the pose is kinematically unreachable.
    pub fn grasp_clearance_margin(
        &mut self,
        backend: &dyn RobotBackend,
        pos: Vector3<f64>,
        rot: Matrix3<f64>,
        contact: &[ObjectKey],
    ) -> f32 {
        let obs = ObstacleSet::from_memory(self.mem, self.scope(contact), self.held);
        self.margin_among(backend, pos, rot, &obs)
    }

    /// The same among obstacles that were gathered before.
    pub(crate) fn margin_among(
        &mut self,
        backend: &dyn RobotBackend,
        pos: Vector3<f64>,
        rot: Matrix3<f64>,
        obs: &ObstacleSet,
    ) -> f32 {
        let q_start = backend.state().q;
        let Ok(q) = self.planner.solve_target_config(
            backend,
            &q_start,
            pos,
            rot,
            self.cfg.spatial.safety_clearance_m as f64 * 0.5,
            self.cfg.motion.ik_rot_tol_rad,
        ) else {
            return f32::NEG_INFINITY;
        };
        let c = self
            .verifier
            .clearance_at(backend, &q, obs, self.held, &self.cfg.spatial);
        c.env_margin_m.min(c.self_margin_m)
    }

    fn diagnose_blocker(
        &mut self,
        backend: &dyn RobotBackend,
        q_start: &[f64],
        q_goal: &[f64],
        subject: ObjectKey,
    ) -> Option<SafetyFault> {
        let t_blk = Instant::now();
        let diag = BlockerAnalyzer::diagnose(
            backend,
            self.mem,
            self.planner,
            self.verifier,
            &self.cfg.motion,
            q_start,
            q_goal,
            subject,
            self.held,
        );
        self.trace.blocker_diag_us += t_blk.elapsed().as_micros() as u64;
        diag.map(|d| {
            SafetyFault::blocked_by(
                subject,
                d.blocker,
                d.unlocked_clearance_m,
                d.suggested_park_xyz,
            )
        })
    }

    /// Execute a verified C-space path using the 1 kHz G3F controller, `SafetyShield`, and MIHC
    /// reflexes.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_verified_path(
        &mut self,
        backend: &mut dyn RobotBackend,
        path: &[Vec<f64>],
        gripper_width_m: f64,
        contact: &[ObjectKey],
        live_track_key: Option<(ObjectKey, Vector3<f64>)>,
        expect_touchdown: bool,
        force_limit_n: f64,
    ) -> Result<ContactReflex, SafetyFault> {
        self.execute_verified_path_at_speed(
            backend,
            path,
            gripper_width_m,
            contact,
            live_track_key,
            expect_touchdown,
            force_limit_n,
            None,
        )
    }

    /// Execute a verified C-space path with an optional speed cap for compliant contact motions
    /// (`push`, `pull`, `press`, `insert`).
    ///
    /// Every torque passes through `SafetyShield`. A waypoint that stops converging (`Patience`) or exceeds its finite motion-bound tick cap raises `MotionStalled`.
    /// See-through things in doubt near the path are settled first, and a free motion stopped by a new
    /// obstacle goes round it (`look_again`).
    #[allow(clippy::too_many_arguments)]
    pub fn execute_verified_path_at_speed(
        &mut self,
        backend: &mut dyn RobotBackend,
        path: &[Vec<f64>],
        gripper_width_m: f64,
        contact: &[ObjectKey],
        live_track_key: Option<(ObjectKey, Vector3<f64>)>,
        expect_touchdown: bool,
        force_limit_n: f64,
        max_speed_m_s: Option<f64>,
    ) -> Result<ContactReflex, SafetyFault> {
        let (mut path, careful) = self.settle_doubts(backend, path, contact);
        let speed = if careful {
            Some(max_speed_m_s.unwrap_or(f64::MAX).min(CAREFUL_M_S))
        } else {
            max_speed_m_s
        };
        let (speed, force_limit_n) = self.gently(speed, force_limit_n);
        for _ in 0..MOST_DETOURS {
            let result = self.follow_path(
                backend,
                &path,
                gripper_width_m,
                contact,
                live_track_key,
                expect_touchdown,
                force_limit_n,
                speed,
                max_speed_m_s.is_some(),
            );
            match result {
                Err(f) if f.kind == FaultKind::SweptCollision && max_speed_m_s.is_none() => {
                    match self.way_round(backend, &path, contact) {
                        Some(other) => path = other,
                        None => return Err(f),
                    }
                }
                done => return done,
            }
        }
        self.follow_path(
            backend,
            &path,
            gripper_width_m,
            contact,
            live_track_key,
            expect_touchdown,
            force_limit_n,
            speed,
            max_speed_m_s.is_some(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn follow_path(
        &mut self,
        backend: &mut dyn RobotBackend,
        path: &[Vec<f64>],
        gripper_width_m: f64,
        contact: &[ObjectKey],
        live_track_key: Option<(ObjectKey, Vector3<f64>)>,
        expect_touchdown: bool,
        force_limit_n: f64,
        max_speed_m_s: Option<f64>,
        allow_contact_limit: bool,
    ) -> Result<ContactReflex, SafetyFault> {
        let mut motion_cfg = self.cfg.motion;
        if let Some(v_cap) = max_speed_m_s {
            motion_cfg.fabric_max_speed_m_s = motion_cfg.fabric_max_speed_m_s.min(v_cap);
        }
        if self.touch.is_some() {
            motion_cfg = firm(motion_cfg);
        }
        let scope = self.scope(contact);
        let dt = self.cfg.robot.control_dt_s;
        let blend_pos_tol = (self.cfg.spatial.safety_clearance_m as f64 * 2.5).max(0.022);
        let is_brisk = contact.is_empty()
            && !expect_touchdown
            && self.touch.is_none()
            && max_speed_m_s.is_none();
        let final_pos_tol = if is_brisk {
            NEARLY_M
        } else {
            f64::from(self.cfg.spatial.ccd_sweep_step_m).clamp(0.0025, 0.0045)
        };
        let tau_pos_s = motion_cfg.fabric_kd_pos / motion_cfg.fabric_kp_pos;
        let progress_resolution = self.cfg.spatial.ccd_sweep_step_m as f64;
        let speed = motion_cfg.fabric_max_speed_m_s;
        let patience = Patience::new(tau_pos_s, speed, progress_resolution, dt);
        let rot_to_m = self.cfg.robot.wrist_length_m;
        self.observer.reset();
        let mut shield = SafetyShield::arm(self.mem, scope, self.held, &*backend, self.verifier);
        let path = densify_joint_path(&self.cfg.robot, path, blend_pos_tol, self.held);
        let path = path.as_slice();
        let mut global_tick = 0usize;
        // Nothing may touch the arm in such a motion, so what the observer feels is the motors.
        let is_free = contact.is_empty() && self.held.is_none() && !expect_touchdown;

        let mut pace = is_brisk.then(|| {
            let knots: Vec<Knot> = path
                .iter()
                .map(|q| Knot {
                    at: backend.forward_kinematics(q).ee_pos,
                    q,
                })
                .collect();
            let joints = &self.cfg.robot.max_joint_vel_rad_s;
            Pace::along(&knots, speed, joints, tau_pos_s, dt, self.held.is_some())
        });

        let end = path
            .last()
            .map(|q| backend.forward_kinematics(q).ee_pos)
            .unwrap_or_default();
        for (wp_idx, q_wp) in path.iter().enumerate().skip(1) {
            let fk_wp = backend.forward_kinematics(q_wp);
            // A thing on a belt goes on while the hand is on its way, and the way goes along with it.
            let share = wp_idx as f64 / (path.len() - 1) as f64;
            let along = live_track_key.map_or(Vector3::zeros(), |(key, offset)| {
                let age_s = picture_age_s(self.mem, backend.state().timestamp_ns);
                let thing = self.mem.objects.get(key);
                thing.map_or(Vector3::zeros(), |t| {
                    way_along(end, &Stand::beside(t, offset, age_s)) * share
                })
            });
            let mut tgt_pos = fk_wp.ee_pos + along;
            let tgt_rot = fk_wp.ee_rot;
            let is_last = wp_idx + 1 == path.len();
            let pos_tol = if is_last {
                final_pos_tol
            } else {
                blend_pos_tol
            };
            let rot_tol = if is_last { 0.12 } else { 0.25 };
            let seg_bound =
                segment_motion_bound_m(&self.cfg.robot, &path[wp_idx - 1], q_wp, self.held);
            let hard_tick_cap = patience.most_ticks(seg_bound);

            let mut tracked_vel = Vector3::zeros();
            let mut best_err = f64::INFINITY;
            let mut last_progress_step = 0usize;
            let mut reached = false;
            let mut last_err = (0.0, 0.0);
            let mut last_contact_force_n = 0.0f64;

            for step in 0..hard_tick_cap {
                if self.shm.is_some_and(|b| b.is_cancelled(self.cmd_id)) {
                    let fault = SafetyFault::simple(FaultKind::Cancelled);
                    self.enter_safe_hold(backend, fault);
                    return Err(fault);
                }
                let moving_target = live_track_key.is_some() && is_moving(&tracked_vel);
                let perceive_stride = if moving_target { 16 } else { 64 };
                global_tick += 1;
                if global_tick % perceive_stride == 1 {
                    self.sync_held_slot_pose(&*backend);
                    backend.perceive_into_memory(self.mem, self.cloud_scratch);
                    self.claim_payload_voxels(&*backend);
                    shield.refresh(self.mem, scope, self.held);
                    if let Some((track_key, offset)) = live_track_key {
                        if is_last {
                            let now_ns = backend.state().timestamp_ns;
                            let slot = match self.mem.objects.require_tracked(
                                track_key,
                                now_ns,
                                self.cfg.spatial.tracking_max_age_ns,
                            ) {
                                Ok(slot) => slot,
                                Err(fault) => {
                                    self.enter_safe_hold(backend, fault);
                                    return Err(fault);
                                }
                            };
                            let place =
                                Stand::beside(slot, offset, picture_age_s(self.mem, now_ns));
                            tracked_vel = place.speed;
                            tgt_pos = place.at;
                            if is_moving(&tracked_vel) {
                                tgt_pos += tracked_vel * tau_pos_s;
                                let min_z = lowest_hand(
                                    slot,
                                    self.mem.esdf.table_z().unwrap_or(0.0).into(),
                                    self.cfg.robot.gripper_tip_overhang_m
                                        + self.cfg.spatial.safety_clearance_m as f64,
                                );
                                tgt_pos.z = tgt_pos.z.max(min_z);
                            }
                        }
                    }
                    if let Some(bus) = self.shm {
                        self.mem.publish_to_shm(bus);
                    }
                } else if moving_target && is_last {
                    tgt_pos += tracked_vel * dt;
                }

                let tick_t0 = Instant::now();
                let (st, fk, m_mat, h_bias) = backend.live_kin_and_dyn();
                if !valid_feedback(&st, self.cfg.robot.dof) {
                    return Err(SafetyFault::simple(FaultKind::EmergencyStop));
                }
                let aim = match &mut pace {
                    Some(pace) => pace.aim(wp_idx, fk.ee_pos, tgt_pos),
                    None => tgt_pos,
                };
                self.observer.prime(&m_mat, &st.qdot);
                let tau_nom = GeometricFabricController::compute_torque(
                    &self.cfg.robot,
                    &motion_cfg,
                    &fk,
                    &m_mat,
                    &h_bias,
                    &st.q,
                    &st.qdot,
                    aim,
                    tgt_rot,
                    Some(q_wp),
                    self.mem,
                    contact,
                );
                let (tau, action) = shield.filter(
                    &*backend,
                    self.verifier,
                    &self.cfg.spatial,
                    &st,
                    &m_mat,
                    &h_bias,
                    &tau_nom,
                    self.held,
                );
                let compute_us = tick_t0.elapsed().as_micros() as u32;
                self.trace.tick_us_samples.push(compute_us);
                self.trace.exec_wall_us += compute_us as u64;

                if let ShieldAction::Brake(fault) = action {
                    if shield_stop_complete(&self.cfg.robot, &m_mat, &h_bias, &st.qdot) {
                        self.enter_safe_hold(backend, fault);
                        return Err(fault);
                    }
                }

                if !tau.iter().all(|v| v.is_finite()) || !gripper_width_m.is_finite() {
                    return Err(SafetyFault::simple(FaultKind::EmergencyStop));
                }
                let sent = self.drive(backend, &tau, &st.qdot, gripper_width_m);

                let st_next = backend.state();
                // A software hold also needs valid feedback. Never synthesize
                // another torque from a corrupt or stalled sample.
                if !valid_feedback(&st_next, self.cfg.robot.dof)
                    || !fresh_step(st.timestamp_ns, st_next.timestamp_ns, dt)
                {
                    return Err(SafetyFault::simple(FaultKind::EmergencyStop));
                }
                let f_ext =
                    self.observer
                        .update(&m_mat, &h_bias, &fk.jac_p, &st_next.qdot, &tau, dt);
                if is_free {
                    let unexplained = self.observer.residual().to_vec();
                    self.observer
                        .motors
                        .learn(&sent, &tau, &st.qdot, &unexplained);
                }
                if let Err(fault) = self
                    .observer
                    .check_residual(&self.cfg.robot.torque_limits_nm)
                {
                    self.enter_safe_hold(backend, fault);
                    return Err(fault);
                }
                self.peak_force_n = self.peak_force_n.max(f_ext.norm() as f32);
                last_contact_force_n = f_ext.norm();

                if step % 8 == 0 {
                    self.publish_telemetry(
                        backend,
                        ControllerMode::Executing,
                        f_ext,
                        SafetyFault::NONE,
                    );
                }

                match self.observer.evaluate_reflex(
                    f_ext,
                    st.jaw_width_m,
                    self.held.map(|h| h.empty_jaw_m),
                    expect_touchdown,
                    force_limit_n,
                    &self.cfg.safety,
                ) {
                    Ok(ContactReflex::Touchdown) => return Ok(ContactReflex::Touchdown),
                    Ok(ContactReflex::None | ContactReflex::ContactLimited) => {}
                    Err(fault) => {
                        self.enter_safe_hold(backend, fault);
                        return Err(fault);
                    }
                }

                let pos_err = (tgt_pos - fk.ee_pos).norm();
                let rot_err = rotation_error_vec(&(tgt_rot * fk.ee_rot.transpose())).norm();
                last_err = (pos_err, rot_err);
                if pos_err <= pos_tol && rot_err <= rot_tol {
                    reached = true;
                    break;
                }
                let err = pos_err + rot_err * rot_to_m;
                if err < best_err - progress_resolution {
                    best_err = err;
                    last_progress_step = step;
                } else if step - last_progress_step > patience.window {
                    break;
                }
            }

            if !reached
                && allow_contact_limit
                && !contact.is_empty()
                && last_contact_force_n >= self.cfg.safety.touchdown_force_n
            {
                return Ok(ContactReflex::ContactLimited);
            }
            if !reached {
                let fault = SafetyFault::motion_stalled(
                    wp_idx as u32,
                    last_err.0 as f32,
                    pos_tol as f32,
                    [tgt_pos.x as f32, tgt_pos.y as f32, tgt_pos.z as f32],
                );
                self.enter_safe_hold(backend, fault);
                return Err(fault);
            }
        }
        Ok(ContactReflex::None)
    }
}

/// How far from its planned `end` a way must end by now, over the ground, if it leads to a thing that moves. One at rest
/// that is seen a little beside has not moved.
fn way_along(end: Vector3<f64>, now: &Stand) -> Vector3<f64> {
    if !is_moving(&now.speed) {
        return Vector3::zeros();
    }
    let way = now.at - end;
    Vector3::new(way.x, way.y, 0.0)
}

/// Lowest height of the hand over a moving thing: `clear` above what the thing stands on, but never off the thing.
fn lowest_hand(slot: &ObjectSlot, table_z: f64, clear: f64) -> f64 {
    let [z, half] = [slot.pos_world[2], slot.half_extents[2]].map(f64::from);
    (z - half + clear)
        .min(z + half - MIN_GRIP_DEPTH_M)
        .max(table_z + clear)
}

/// How long a motion may take before it counts as stalled (control ticks).
#[derive(Clone, Copy, Debug)]
struct Patience {
    /// Longest time without progress.
    window: usize,
    ticks_per_m: f64,
}

impl Patience {
    /// Three time constants of the position control (`tau_s`), and at `speed_m_s` time enough for three times the
    /// least progress that counts (`step_m`): a slow motion is not a stalled one.
    fn new(tau_s: f64, speed_m_s: f64, step_m: f64, dt_s: f64) -> Self {
        let speed = speed_m_s.max(1e-3);
        let window_s = (3.0 * tau_s).max(3.0 * step_m / speed);
        Self {
            window: (window_s / dt_s).ceil() as usize,
            ticks_per_m: 4.0 / (speed * dt_s),
        }
    }

    /// Longest time for a segment on which no point of the robot moves farther than `travel_m`.
    fn most_ticks(&self, travel_m: f64) -> usize {
        (travel_m * self.ticks_per_m).ceil() as usize + 4 * self.window
    }
}

/// Subdivide each C-space segment so no robot point moves more than `max_travel_m` between
/// consecutive references.
fn densify_joint_path(
    spec: &fulcrum_types::RobotSpec,
    path: &[Vec<f64>],
    max_travel_m: f64,
    held: Option<HeldVolume>,
) -> Vec<Vec<f64>> {
    let mut out = Vec::with_capacity(path.len());
    if let Some(first) = path.first() {
        out.push(first.clone());
    }
    for w in path.windows(2) {
        let bound = segment_motion_bound_m(spec, &w[0], &w[1], held);
        let n = ((bound / max_travel_m).ceil() as usize).max(1);
        for k in 1..=n {
            let u = k as f64 / n as f64;
            out.push(
                w[0].iter()
                    .zip(w[1].iter())
                    .map(|(a, b)| a + (b - a) * u)
                    .collect(),
            );
        }
    }
    out
}

/// True once synchronized braking can cancel the remaining joint velocity within one tick.
pub(crate) fn shield_stop_complete(
    spec: &fulcrum_types::RobotSpec,
    m: &nalgebra::DMatrix<f64>,
    h: &nalgebra::DVector<f64>,
    qdot: &[f64],
) -> bool {
    crate::shield::max_brake_rate(spec, m, h, &nalgebra::DVector::from_column_slice(qdot))
        .is_some_and(|c| c * spec.control_dt_s >= 1.0)
}

pub(crate) fn valid_feedback(st: &crate::backend::ArmState, dof: usize) -> bool {
    st.q.len() == dof
        && st.qdot.len() == dof
        && st.jaw_width_m.is_finite()
        && st.q.iter().chain(&st.qdot).all(|x| x.is_finite())
}

// Synchronous step backend. A full missing interval invalidates integration.
pub(crate) fn fresh_step(before: u64, after: u64, dt: f64) -> bool {
    after > before && ((after - before) as f64) < 2.0e9 * dt
}

#[test]
fn over_a_belt_the_hand_stays_off_the_belt_and_not_only_off_the_table() {
    let on = |z: f32, half: f32| ObjectSlot {
        pos_world: [0.5, 0.0, z],
        half_extents: [0.022, 0.022, half],
        ..Default::default()
    };
    assert!((lowest_hand(&on(0.028, 0.022), 0.0, 0.0285) - 0.0345).abs() < 1e-6);
    assert!((lowest_hand(&on(0.022, 0.022), 0.0, 0.0285) - 0.0285).abs() < 1e-6);
    // Only the top of it was seen: the hand still reaches it.
    assert!(lowest_hand(&on(0.069, 0.009), 0.0, 0.0285) <= 0.078 - MIN_GRIP_DEPTH_M + 1e-6);
}

#[test]
fn the_way_down_goes_along_with_a_thing_on_a_belt() {
    let stand = |y: f64, speed: f64| Stand {
        at: Vector3::new(0.5, y, 0.03),
        speed: Vector3::new(0.0, speed, 0.0),
    };
    let end = Vector3::new(0.5, 0.10, 0.05);
    let went = way_along(end, &stand(0.08, -0.02));
    assert!((went - Vector3::new(0.0, -0.02, 0.0)).norm() < 1e-9);
    assert_eq!(way_along(end, &stand(0.102, 0.0)), Vector3::zeros());
}

#[test]
fn a_slow_motion_gets_the_time_it_needs() {
    let fast = Patience::new(0.125, 0.56, 0.004, 0.001);
    assert_eq!(fast.window, 375, "as long as before");
    let slow = Patience::new(0.125, 0.02, 0.004, 0.001);
    // Half as fast as wanted, it still makes the least progress that counts within the window.
    assert!(0.5 * 0.02 * 0.001 * slow.window as f64 >= 0.004);
    // And it comes to the end of a segment at that speed.
    assert!(0.5 * 0.02 * 0.001 * slow.most_ticks(0.022) as f64 >= 0.022);
}

#[test]
fn stale_or_skipped_feedback_interrupts_integration() {
    for delay in [1_000_000, 999_999, 1_000_001] {
        assert!(fresh_step(100, 100 + delay, 0.001));
    }
    for next in [99, 100, 2_000_100, 3_000_100] {
        assert!(!fresh_step(100, next, 0.001));
    }
}
