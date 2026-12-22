//! Automatic Blocker Rearrangement Skill:
//! If a target skill fails with `SafetyFault::BlockedBy { blocker, suggested_park_xyz }`
//! and `allow_auto_clear == true`, picks `blocker`, parks it safely at `suggested_park_xyz`,
//! updates the live ESDF, and retries the target skill cleanly.

use crate::backend::RobotBackend;
use crate::skills::SkillContext;
use crate::skills::pick::execute_pick;
use crate::skills::place::execute_place;
use fulcrum_types::{DeltaEventKind, FaultKind, GraspMode, ObjectKey, SafetyFault};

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
