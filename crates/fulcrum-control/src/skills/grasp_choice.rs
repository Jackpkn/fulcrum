//! Which grasp to take: on the real surface if it was seen, otherwise on the fitted box.
//!
//! `pick` and the dry run of `carry` ask here, so both speak of the same grasp.

use crate::backend::RobotBackend;
use crate::skills::pick::{
    GraspPose, clear_grasp, object_grasp_yaw_rad, plan_grasp_pose, roomier_half_turn,
};
use crate::skills::surface_grasp::{Fingers, Hold, holds};
use crate::skills::{SkillContext, rotate_around_axis};
use fulcrum_types::{GraspMode, ObjectSlot, SafetyFault};
use nalgebra::{Matrix3, Vector3};

/// Half the width of a finger pad (m).
const PAD_HALF_WIDTH_M: f64 = 0.010;
/// A body needs no more surface points than this to be held.
const MOST_POINTS: usize = 1200;
/// Holds checked against the surroundings; each one costs an arm solution.
const MOST_CHECKS: usize = 40;
/// Holds nearer to a refused one than this are refused too.
const SAME_PLACE_M: f64 = 0.006;
const SAME_ANGLE_RAD: f64 = 0.2;
/// Parts thinner than this are pinched like a rim: the fingers close fully on them (m).
const WALL_M: f64 = 0.012;

/// A grasp and how it was moved from the middle of the object's box.
#[derive(Clone, Copy, Debug)]
pub struct Grasp {
    pub pose: GraspPose,
    pub side: Vector3<f64>,
    /// The fingers close fully on a thin wall.
    pub thin: bool,
    /// The wrist angle was chosen for this place and does not fit another one.
    pub fixed_angle: bool,
}

/// `rot` is the wrist frame for the fitted box. With `free` the hand may move and turn.
pub fn choose_grasp(
    ctx: &mut SkillContext<'_>,
    backend: &dyn RobotBackend,
    slot: &ObjectSlot,
    mode: GraspMode,
    rot: Matrix3<f64>,
    free: bool,
) -> Result<Grasp, SafetyFault> {
    if free && let Some(g) = surface_grasp(ctx, backend, slot, mode) {
        return Ok(g);
    }
    let pose = plan_grasp_pose(ctx, slot, slot.key, mode, rot)?;
    let (rot, side) = if free && !pose.use_rim_grasp {
        clear_grasp(ctx, backend, slot, pose.base_rot, pose.grasp_pos)
    } else {
        (pose.base_rot, Vector3::zeros())
    };
    Ok(Grasp {
        pose: pose.moved(rot, side),
        side,
        thin: pose.use_rim_grasp,
        fixed_angle: side != Vector3::zeros(),
    })
}

/// The best hold on the seen surface at which the hand touches nothing else.
fn surface_grasp(
    ctx: &mut SkillContext<'_>,
    backend: &dyn RobotBackend,
    slot: &ObjectSlot,
    mode: GraspMode,
) -> Option<Grasp> {
    let points = thinned(ctx.mem.surface_of(slot)?);
    let robot = &ctx.cfg.robot;
    let fingers = Fingers {
        widest: robot.gripper_max_width_m,
        pad_half_width: PAD_HALF_WIDTH_M,
        thickness: 2.0 * robot.gripper_finger_half_thick_m,
        depth: 0.65 * robot.gripper_finger_length_m,
    };
    let mut refused: Vec<Hold> = Vec::new();
    for hold in holds(&points, &fingers) {
        if refused.len() >= MOST_CHECKS {
            break;
        }
        if refused
            .iter()
            .any(|r| r.is_near(&hold, SAME_PLACE_M, SAME_ANGLE_RAD))
        {
            continue;
        }
        let part = held_part(slot, &hold);
        let yaw = object_grasp_yaw_rad(part.quat_world, part.half_extents);
        let rot = rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), yaw);
        let pose = plan_grasp_pose(ctx, &part, slot.key, mode, rot).ok()?;
        let rot = roomier_half_turn(ctx, backend, pose.grasp_pos, rot);
        if ctx.grasp_clearance_margin(backend, pose.grasp_pos, rot, &[slot.key]) >= 0.0 {
            let side = pose.grasp_pos - pose.usual_place(slot);
            return Some(Grasp {
                pose: pose.moved(rot, Vector3::zeros()),
                side,
                thin: hold.width < WALL_M,
                fixed_angle: true,
            });
        }
        refused.push(hold);
    }
    None
}

/// The part between the fingers as an object of its own, standing on the same ground.
fn held_part(slot: &ObjectSlot, hold: &Hold) -> ObjectSlot {
    let bottom = slot.pos_world[2] - slot.half_extents[2];
    let half_z = (0.5 * (hold.top as f32 - bottom)).max(0.002);
    let half_w = (0.5 * hold.width) as f32;
    let half_yaw = 0.5 * hold.yaw as f32;
    ObjectSlot {
        pos_world: [hold.xy[0] as f32, hold.xy[1] as f32, bottom + half_z],
        half_extents: [half_w.max(PAD_HALF_WIDTH_M as f32) + 1e-3, half_w, half_z],
        quat_world: [half_yaw.cos(), 0.0, 0.0, half_yaw.sin()],
        is_container: 0,
        ..*slot
    }
}

fn thinned(points: &[[f32; 3]]) -> Vec<[f32; 3]> {
    let step = points.len().div_ceil(MOST_POINTS).max(1);
    points.iter().step_by(step).copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_held_part_stands_on_the_objects_ground() {
        let pan = ObjectSlot {
            pos_world: [0.5, 0.0, 0.03],
            half_extents: [0.15, 0.08, 0.02],
            is_container: 1,
            ..Default::default()
        };
        let handle = Hold {
            yaw: 0.3,
            xy: [0.6, 0.02],
            top: 0.04,
            width: 0.02,
            cost: 0.0,
        };
        let part = held_part(&pan, &handle);
        assert!((part.pos_world[2] - part.half_extents[2] - 0.01).abs() < 1e-6);
        assert!((part.pos_world[2] + part.half_extents[2] - 0.04).abs() < 1e-6);
        assert_eq!(part.is_container, 0);
        let yaw = object_grasp_yaw_rad(part.quat_world, part.half_extents);
        assert!((yaw - 0.3).abs() < 1e-4, "{yaw}");
    }

    #[test]
    fn thinning_keeps_small_clouds_whole() {
        assert_eq!(thinned(&[[0.0; 3]; 50]).len(), 50);
        assert!(thinned(&vec![[0.0; 3]; 9999]).len() <= MOST_POINTS);
    }
}
