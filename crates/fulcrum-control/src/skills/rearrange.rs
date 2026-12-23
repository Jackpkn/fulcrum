//! Automatic Blocker Rearrangement Skill:
//! If a target skill fails with `SafetyFault::BlockedBy { blocker, suggested_park_xyz }`
//! and `allow_auto_clear == true`, picks `blocker`, parks it safely at `suggested_park_xyz`,
//! updates the live ESDF, and retries the target skill cleanly.

use crate::backend::RobotBackend;
use crate::blocker::{free_parking_spots, occupant_of_way, reachable_parking_spot};
use crate::skills::SkillContext;
use crate::skills::pick::execute_pick;
use crate::skills::place::execute_place;
use fulcrum_types::{DeltaEventKind, FaultKind, GraspMode, ObjectKey, ObjectSlot, SafetyFault};

/// Park a single blocking object safely at `park_xyz`.
pub fn park_blocker_aside(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    blocker_key: ObjectKey,
    park_xyz: [f32; 3],
) -> Result<(), SafetyFault> {
    execute_pick(ctx, backend, blocker_key, GraspMode::TopPinch)?;
    execute_place(ctx, backend, park_xyz, &[])?;
    backend.perceive_into_memory(ctx.mem, ctx.cloud_scratch);
    ctx.mem.deltas.push(
        backend.state().timestamp_ns,
        DeltaEventKind::BlockerCleared,
        blocker_key,
        ObjectKey::EMPTY,
        park_xyz,
        0.0,
        FaultKind::None,
    );
    Ok(())
}

/// Refuse before touching anything if another object stands where `mover` must go. Only objects the
/// hand could move aside are named; anything else is left to the motion checks.
pub fn require_free_way(
    ctx: &mut SkillContext<'_>,
    backend: &dyn RobotBackend,
    mover: &ObjectSlot,
    from: Option<[f32; 2]>,
    goal: [f32; 3],
) -> Result<(), SafetyFault> {
    let max_w = ctx.cfg.robot.gripper_max_width_m as f32;
    let movable = |s: &ObjectSlot| {
        s.is_container == 0 && 2.0 * s.half_extents[0].min(s.half_extents[1]) < max_w
    };
    let Some(blocker) = occupant_of_way(ctx.mem, mover, from, goal, movable).copied() else {
        return Ok(());
    };
    let park = reachable_parking_spot(
        backend,
        ctx.mem,
        ctx.planner,
        &ctx.cfg.motion,
        blocker.key,
        blocker.half_extents,
        goal,
    );
    match park {
        Some(xyz) => Err(SafetyFault::blocked_by(mover.key, blocker.key, 0.0, xyz)),
        None => Ok(()),
    }
}

/// Free spots tried before giving up on setting a payload down.
const SET_DOWN_TRIES: usize = 4;
/// Room to the next object that makes a spot comfortable for the open hand (m).
const SET_DOWN_GAP_M: f32 = 0.05;

/// Put the payload on the nearest free piece of table, so that the hand is empty again.
pub fn set_down(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
) -> Result<(), SafetyFault> {
    let Some(held) = ctx.held else { return Ok(()) };
    let hand = backend.forward_kinematics(&backend.state().q).ee_pos;
    let far = |p: [f32; 3]| (p[0] - hand.x as f32).hypot(p[1] - hand.y as f32);
    let mut spots = free_parking_spots(backend, ctx.mem, held.key, held.half_extents_local);
    spots.sort_by(|a, b| {
        let tight = |gap: f32| gap < SET_DOWN_GAP_M;
        tight(a.1)
            .cmp(&tight(b.1))
            .then(far(a.0).total_cmp(&far(b.0)))
    });
    let mut last = SafetyFault::invalid_target(held.key);
    for (spot, _) in spots.into_iter().take(SET_DOWN_TRIES) {
        match execute_place(ctx, backend, spot, &[]) {
            Err(f) if ctx.held.is_some() => {
                if matches!(f.kind, FaultKind::Cancelled | FaultKind::EmergencyStop) {
                    return Err(f);
                }
                last = f;
            }
            done => return done,
        }
    }
    Err(last)
}

/// Run `op`; if it returns `SafetyFault::BlockedBy` and `allow_auto_clear` is enabled,
/// move the attributed blocker aside once and re-run `op`. Never ignores any other fault.
pub fn run_with_optional_blocker_clear<F>(
    ctx: &mut SkillContext<'_>,
    backend: &mut dyn RobotBackend,
    allow_auto_clear: bool,
    mut op: F,
) -> Result<bool, SafetyFault>
where
    F: FnMut(&mut SkillContext<'_>, &mut dyn RobotBackend) -> Result<(), SafetyFault>,
{
    match op(ctx, backend) {
        Ok(()) => Ok(false),
        // With a full hand nothing can be moved aside, so the caller gets the real reason.
        Err(fault)
            if allow_auto_clear && fault.kind == FaultKind::BlockedBy && ctx.held.is_none() =>
        {
            park_blocker_aside(ctx, backend, fault.blocker, fault.vec_a)?;
            op(ctx, backend)?;
            Ok(true)
        }
        Err(fault) => Err(fault),
    }
}
