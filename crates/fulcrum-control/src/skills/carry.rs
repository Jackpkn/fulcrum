//! Consolidated self-checking `carry(object, destination)` skill.
//!
//!   1. Locate `source` (and optional `dest_target` container/surface) in System 2.
//!   2. Feasibility dry-run BEFORE any torque: the exact grasp pose `pick` will use and the
//!      destination hover pose must both have collision-free IK solutions (the grasp with fingers
//!      allowed to touch only the source, the hover with the predicted payload attached), so
//!      infeasible requests return a precise refusal without touching the scene.
//!   3. Execute orientation-aware `pick` + live-tracked `place`.
//!   4. Semantic postcondition measured by perception: the object must be inside the container
//!      footprint / supported over the target surface / at the requested point, resting on its
//!      support, and not tipped onto another face. One bounded re-pick/re-place on a miss, then an
//!      explicit fault carrying the measured error.

use crate::backend::RobotBackend;
use crate::planner::IkQuery;
use crate::skills::free_place::{is_between_walls, place_in};
use crate::skills::grasp_choice::choose_grasp;
use crate::skills::pick::{may_move_on, object_grasp_yaw_rad, pick_unless};
use crate::skills::place::{LetGo, execute_place_turned};
use crate::skills::rearrange::require_free_way;
use crate::skills::{SkillContext, rotate_around_axis};
use crate::swept::{HeldVolume, ObstacleScope, ObstacleSet};
use fulcrum_types::{DeltaEventKind, FaultKind, GraspMode, ObjectKey, ObjectSlot, SafetyFault};
use nalgebra::Vector3;
use std::time::Instant;

/// Fault code: the container has no free place for the thing.
const NO_ROOM: u32 = 12;

/// What the destination is, with the tolerances its semantics imply.
#[derive(Clone, Copy, Debug)]
struct Destination {
    goal: [f32; 3],
    /// Max horizontal offset of the object center that still satisfies the goal (m).
    xy_tol_m: f32,
    /// Allowed band for the object's bottom height `[lo, hi]` (m).
    bottom_band: [f32; 2],
    let_go: LetGo,
    /// The open container it goes into.
    into: Option<ObjectSlot>,
}

/// `held` is the thing in the hand and the width of the part between the fingers, once known.
fn resolve_destination(
    ctx: &SkillContext<'_>,
    src: &ObjectSlot,
    held: Option<(&HeldVolume, f64)>,
    dest_target: ObjectKey,
    dest_xyz: [f32; 3],
    now_ns: u64,
) -> Result<Destination, SafetyFault> {
    let spatial = &ctx.cfg.spatial;
    // Height resolution of perception: one voxel plus 3-sigma noise.
    let z_res = spatial.voxel_size_m + 3.0 * spatial.tracking_sigma_m;
    let src_hz = src.half_extents[2];
    let let_go = LetGo {
        yaw: 0.0,
        open: ctx.cfg.robot.gripper_max_width_m,
    };
    if dest_target.is_empty() {
        let support = dest_xyz[2] - src_hz;
        let table_z = ctx.mem.esdf.table_z().unwrap_or(support);
        return Ok(Destination {
            goal: dest_xyz,
            // Repeatability the system can verify: measurement + controller uncertainty and voxel
            // quantization.
            xy_tol_m: spatial.safety_clearance_m + ctx.mem.esdf.quantization_error_m(),
            // A released object settles onto a support surface (table or requested elevation),
            // never floating in mid-air if `dest_xyz[2]` specifies a release height above the table.
            bottom_band: [table_z.min(support) - z_res, support.max(table_z) + z_res],
            let_go,
            into: None,
        });
    }
    let dst = *ctx
        .mem
        .objects
        .require_tracked(dest_target, now_ns, spatial.tracking_max_age_ns)?;
    let d_min_half = dst.half_extents[0].min(dst.half_extents[1]);
    let d_bottom = dst.pos_world[2] - dst.half_extents[2];
    let d_top = dst.pos_world[2] + dst.half_extents[2];
    if dst.is_container != 0 {
        // Drop cleanly inside the container slightly above its floor.
        let z_place =
            (dst.pos_world[2] - dst.half_extents[2] * 0.35 + src_hz).max(dst.pos_world[2]);
        let (mut at, mut let_go) = ([dst.pos_world[0], dst.pos_world[1]], let_go);
        if let Some((held, width)) = held {
            let (place, by) = place_in(ctx, &dst, held, width)
                .ok_or_else(|| SafetyFault::unreachable(NO_ROOM, dst.pos_world))?;
            at = place.at;
            let_go = LetGo {
                yaw: place.yaw.into(),
                open: (width + by).min(let_go.open),
            };
        }
        Ok(Destination {
            goal: [at[0], at[1], z_place],
            xy_tol_m: d_min_half,
            // Higher than this it stands on the walls.
            bottom_band: [
                d_bottom - z_res,
                dst.pos_world[2] + 0.9 * dst.half_extents[2],
            ],
            let_go,
            into: Some(dst),
        })
    } else {
        // Stack centered atop the support: the center of mass must stay inside the support face
        // with the configured stability margin.
        Ok(Destination {
            goal: [dst.pos_world[0], dst.pos_world[1], d_top + src_hz + 0.002],
            xy_tol_m: d_min_half * (1.0 - ctx.cfg.safety.stack_com_margin_ratio as f32),
            bottom_band: [d_top - z_res, d_top + z_res],
            let_go,
            into: None,
        })
    }
}

fn top_normal(slot: &ObjectSlot) -> Vector3<f32> {
    let n = fulcrum_memory::rotate_vec_by_quat(slot.quat_world, [0.0, 0.0, 1.0]);
    Vector3::new(n[0], n[1], n[2])
}

/// Measured postcondition: `Ok(err_m)` or a fault describing which semantic check failed.
fn verify_placement(
    before: &ObjectSlot,
    after: &ObjectSlot,
    dest: &Destination,
    dest_target: ObjectKey,
) -> Result<f32, SafetyFault> {
    let err_xy = (after.pos_world[0] - dest.goal[0]).hypot(after.pos_world[1] - dest.goal[1]);
    let bottom = after.pos_world[2] - after.half_extents[2];
    // A face-settled rigid body is either on its original face or tipped onto another one; the
    // decision boundary is half a quarter turn unless the object declares a tighter tilt limit.
    let tilt_limit = if before.tilt_limit_rad > 0.0 {
        before.tilt_limit_rad
    } else {
        std::f32::consts::FRAC_PI_4
    };
    let tilt = top_normal(before).angle(&top_normal(after));
    let fail = |code: u32, metric: f32, limit: f32| {
        let mut f = SafetyFault::invalid_target(before.key);
        f.link_or_code = code;
        f.blocker = dest_target;
        f.metric_a = metric;
        f.metric_b = limit;
        f.vec_a = after.pos_world;
        f
    };
    let misses = match &dest.into {
        Some(container) => !is_between_walls(after, container),
        None => err_xy > dest.xy_tol_m,
    };
    if misses {
        return Err(fail(1, err_xy, dest.xy_tol_m));
    }
    if bottom < dest.bottom_band[0] || bottom > dest.bottom_band[1] {
        return Err(fail(2, bottom, dest.bottom_band[1]));
    }
    if tilt > tilt_limit {
        return Err(fail(3, tilt, tilt_limit));
    }
    Ok(err_xy)
}

fn is_loss(kind: FaultKind) -> bool {
    matches!(kind, FaultKind::SlipDetected | FaultKind::GripperEmpty)
}

/// Look whether `before` now is where it was to go. Returns where it is and how far off (m).
fn look_if_there(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    before: &ObjectSlot,
    dest: &Destination,
    dest_target: ObjectKey,
) -> Result<([f32; 3], f32), SafetyFault> {
    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    let after = *ctx.mem.objects.require_observed(
        before.key,
        backend.state().timestamp_ns,
        ctx.cfg.spatial.tracking_max_age_ns,
    )?;
    let err_m = verify_placement(before, &after, dest, dest_target)?;
    Ok((after.pos_world, err_m))
}

fn note_carried(
    ctx: &mut SkillContext<'_>,
    now_ns: u64,
    (source, dest): (ObjectKey, ObjectKey),
    (at, err_m): ([f32; 3], f32),
) {
    ctx.mem.deltas.push(
        now_ns,
        DeltaEventKind::CarrySucceeded,
        source,
        dest,
        at,
        err_m,
        FaultKind::None,
    );
}

pub fn execute_carry(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    source_key: ObjectKey,
    dest_target: ObjectKey,
    dest_xyz: [f32; 3],
    grasp_mode: GraspMode,
) -> Result<(), SafetyFault> {
    if ctx.held.is_some() && ctx.held.map(|h| h.key) != Some(source_key) {
        return Err(SafetyFault::simple(FaultKind::GripperOccupied));
    }
    if !dest_target.is_empty() && source_key == dest_target {
        return Err(SafetyFault::invalid_target(source_key));
    }

    let t_dry = Instant::now();
    let sim_dry = backend.state().timestamp_ns;
    let src_slot = *ctx.mem.objects.require_tracked(
        source_key,
        sim_dry,
        ctx.cfg.spatial.tracking_max_age_ns,
    )?;
    let dest = resolve_destination(ctx, &src_slot, None, dest_target, dest_xyz, sim_dry)?;

    // Stage 1: collision-aware dual-endpoint feasibility dry-run (zero torque on refusal).
    if ctx.held.is_none() {
        if dest_target.is_empty() {
            require_free_way(ctx, backend, &src_slot, None, dest.goal)?;
        }
        let q_now = backend.state().q;
        let yaw = object_grasp_yaw_rad(src_slot.quat_world, src_slot.half_extents);
        let rot = rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), yaw);
        let grasp = choose_grasp(ctx, backend, &src_slot, grasp_mode, rot, true)?;
        let gp = grasp.pose;
        let pos_tol = ctx.cfg.spatial.safety_clearance_m as f64 * 0.5;
        let source = [source_key];
        let grasp_scope = ObstacleScope {
            touch: grasp.touch,
            ..ObstacleScope::contact(&source)
        };
        let grasp_obs = ObstacleSet::from_memory(ctx.mem, grasp_scope, None);
        let q_grasp = ctx.planner.solve_clear_target_config(
            backend,
            ctx.verifier,
            &grasp_obs,
            None,
            &ctx.cfg.spatial,
            &ctx.cfg.motion,
            &q_now,
            &IkQuery {
                target_pos: gp.grasp_pos,
                target_rot: gp.base_rot,
                pos_tol_m: pos_tol,
                rot_tol_rad: ctx.cfg.motion.ik_rot_tol_rad,
            },
        )?;

        // Predicted payload attached at the planned grasp (same geometry `pick` will register).
        let fk_g = backend.forward_kinematics(&q_grasp);
        let center = Vector3::new(
            src_slot.pos_world[0] as f64,
            src_slot.pos_world[1] as f64,
            src_slot.pos_world[2] as f64,
        );
        let off = fk_g.ee_rot.transpose() * (center - fk_g.ee_pos);
        let q_ee = nalgebra::UnitQuaternion::from_matrix(&fk_g.ee_rot);
        let q_obj = nalgebra::UnitQuaternion::new_normalize(nalgebra::Quaternion::new(
            src_slot.quat_world[0] as f64,
            src_slot.quat_world[1] as f64,
            src_slot.quat_world[2] as f64,
            src_slot.quat_world[3] as f64,
        ));
        let q_rel = q_ee.inverse() * q_obj;
        let payload = HeldVolume {
            key: source_key,
            radius_m: src_slot.half_extents[0].max(src_slot.half_extents[1]),
            half_z_m: src_slot.half_extents[2],
            half_extents_local: src_slot.half_extents,
            grip_cmd_width_m: gp.grasp_width,
            empty_jaw_m: 0.0,
            offset_ee_local: [off.x as f32, off.y as f32, off.z as f32],
            quat_ee_local: [
                q_rel.w as f32,
                q_rel.i as f32,
                q_rel.j as f32,
                q_rel.k as f32,
            ],
        };
        let dest = resolve_destination(
            ctx,
            &src_slot,
            Some((&payload, gp.grasp_width)),
            dest_target,
            dest_xyz,
            sim_dry,
        )?;
        let place_rot =
            rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), dest.let_go.yaw);
        let goal = Vector3::new(
            dest.goal[0] as f64,
            dest.goal[1] as f64,
            dest.goal[2] as f64,
        );
        let hover_h = (payload.half_z_m * 2.0 + ctx.cfg.spatial.safety_clearance_m * 4.0)
            .max(ctx.cfg.robot.gripper_finger_length_m as f32) as f64;
        let place_hover = goal - place_rot * off + Vector3::new(0.0, 0.0, hover_h);
        let hover_obs =
            ObstacleSet::from_memory(ctx.mem, ObstacleScope::contact(&[]), Some(payload));
        ctx.planner.solve_clear_target_config(
            backend,
            ctx.verifier,
            &hover_obs,
            Some(payload),
            &ctx.cfg.spatial,
            &ctx.cfg.motion,
            &q_grasp,
            &IkQuery {
                target_pos: place_hover,
                target_rot: place_rot,
                pos_tol_m: pos_tol,
                rot_tol_rad: ctx.cfg.motion.ik_rot_tol_rad,
            },
        )?;
    }
    ctx.trace.push_stage(
        "carry_dry_run",
        t_dry.elapsed().as_micros() as u64,
        backend.state().timestamp_ns.saturating_sub(sim_dry) / 1_000_000,
    );

    // Stages 2-4: pick -> place -> measured semantic postcondition (one bounded retry).
    let extra_contact: Vec<ObjectKey> = if dest_target.is_empty() {
        Vec::new()
    } else {
        vec![dest_target]
    };
    let max_attempts = 2usize;
    let mut last_fault = SafetyFault::invalid_target(source_key);
    let mut bound_for = dest;
    for _ in 0..max_attempts {
        let picked = if ctx.held.map(|h| h.key) != Some(source_key) {
            pick_unless(ctx, backend, source_key, grasp_mode, |ctx, backend| {
                look_if_there(ctx, backend, &src_slot, &bound_for, dest_target).is_ok()
            })
        } else {
            Ok(())
        };
        let transported = picked.and_then(|()| {
            // Re-read the live destination right before placing (tracks moving trays/plates).
            ctx.sync_held_slot_pose(backend);
            backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
            let held = ctx.held.expect("just picked");
            let live = resolve_destination(
                ctx,
                &src_slot,
                Some((&held, backend.state().jaw_width_m)),
                dest_target,
                dest_xyz,
                backend.state().timestamp_ns,
            )?;
            bound_for = live;
            execute_place_turned(ctx, backend, live.goal, live.let_go, &extra_contact)
                .map(|()| live)
        });
        let live = match transported {
            Ok(live) => live,
            Err(f) if ctx.held.is_some() && !is_loss(f.kind) || !may_move_on(f.kind) => {
                return Err(f);
            }
            Err(f) => {
                ctx.abandon_payload(backend);
                // It may have dropped where it belongs, and is then left there.
                backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
                ctx.find_again(backend, source_key);
                if let Ok(end) = look_if_there(ctx, backend, &src_slot, &bound_for, dest_target) {
                    let now_ns = backend.state().timestamp_ns;
                    note_carried(ctx, now_ns, (source_key, dest_target), end);
                    ctx.trace
                        .push_stage(&format!("there_after:{:?}", f.kind), 0, 0);
                    let beside: Vec<_> =
                        extra_contact.iter().copied().chain([source_key]).collect();
                    return ctx.back_out(backend, &beside);
                }
                // Bounded recovery: the payload slipped or was taken; re-acquire it where it now is.
                if !is_loss(f.kind) {
                    return Err(f);
                }
                last_fault = f;
                continue;
            }
        };

        match look_if_there(ctx, backend, &src_slot, &live, dest_target) {
            Ok(end) => {
                let now_ns = backend.state().timestamp_ns;
                note_carried(ctx, now_ns, (source_key, dest_target), end);
                return Ok(());
            }
            // Seen, but not where it was to go.
            Err(f) if f.kind == FaultKind::InvalidTarget && f.link_or_code != 0 => last_fault = f,
            Err(f) => return Err(f),
        }
    }
    Err(last_fault)
}
