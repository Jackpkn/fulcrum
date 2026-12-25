//! Which grasp to take: on the real surface if it was seen, otherwise on the fitted box.
//!
//! `pick` and the dry run of `carry` ask here, so both speak of the same grasp.

use crate::backend::RobotBackend;
use crate::skills::closing_room::half_width;
use crate::skills::pick::{
    GraspPose, clear_grasp, object_grasp_yaw_rad, plan_grasp_pose, roomier_half_turn,
};
use crate::skills::surface_grasp::{Fingers, Hold, holds};
use crate::skills::touching::tight_grasp;
use crate::skills::{SkillContext, rotate_around_axis};
use crate::swept::TouchZone;
use fulcrum_memory::grasp_belief::{Close, Seen};
use fulcrum_memory::rotate_vec_by_quat;
use fulcrum_types::{GraspMode, ObjectSlot, SafetyFault};
use nalgebra::{Matrix3, Vector3};

/// Half the width of a finger pad (m).
pub(crate) const PAD_HALF_WIDTH_M: f64 = 0.010;
/// A body needs no more surface points than this to be held.
const MOST_POINTS: usize = 1200;
/// Holds checked against the surroundings; each one costs an arm solution.
const MOST_CHECKS: usize = 40;
/// Holds nearer to a refused one than this are refused too.
const SAME_PLACE_M: f64 = 0.006;
const SAME_ANGLE_RAD: f64 = 0.2;
/// A usual grasp that works in fewer versions of the thing than this is not tried at all.
const CERTAIN_MISS: f64 = 0.05;
/// Smallest distance of the finger tips to the table (m).
const TIP_ROOM_M: f64 = 0.005;
/// Parts thinner than this are pinched like a rim: the fingers close fully on them (m).
const WALL_M: f64 = 0.012;

/// A grasp and how it was moved from the middle of the object's box.
#[derive(Clone, Copy, Debug)]
pub struct Grasp {
    pub pose: GraspPose,
    pub side: Vector3<f64>,
    /// How far beside the object's middle the held part lies.
    pub beside: Vector3<f64>,
    /// The fingers close fully on a thin wall.
    pub thin: bool,
    /// The wrist angle was chosen for this place and does not fit another one.
    pub fixed_angle: bool,
    /// Half the width of the part between the pads, if that is not the whole thing (m).
    pub part_half_m: Option<f64>,
    /// There is no room to go there without touching the neighbours.
    pub touch: Option<TouchZone>,
}

impl Grasp {
    /// Half the width between the pads once they hold `slot` with the wrist at `rot` (m).
    pub(crate) fn half_width(&self, slot: &ObjectSlot, rot: &Matrix3<f64>) -> f64 {
        self.part_half_m.unwrap_or_else(|| half_width(slot, rot))
    }
}

/// `rot` is the wrist frame for the fitted box. With `free` the hand may move and turn. A grasp that touches nothing
/// comes before one that brushes neighbours.
pub fn choose_grasp(
    ctx: &mut SkillContext<'_>,
    backend: &dyn RobotBackend,
    slot: &ObjectSlot,
    mode: GraspMode,
    rot: Matrix3<f64>,
    free: bool,
) -> Result<Grasp, SafetyFault> {
    let usual = usual_grasp(ctx, backend, slot, mode, rot, free);
    let is_free = |g: &Grasp| {
        let (p, half) = (&g.pose, g.half_width(slot, &g.pose.base_rot));
        ctx.has_room_at(backend, p.grasp_pos, p.base_rot, &[slot.key])
            && ctx.grasp_room(backend, (p.grasp_pos, p.base_rot), (slot, half)) >= 0.0
    };
    if !free || usual.as_ref().is_ok_and(is_free) {
        return usual;
    }
    tight_grasp(ctx, backend, slot, mode, rot).map_or(usual, Ok)
}

fn usual_grasp(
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
    if free && !pose.use_rim_grasp {
        let seen = as_seen(slot);
        let usual = closing_hand(ctx, pose.grasp_pos, &pose.base_rot);
        let doubtful =
            ctx.mem.grasps.has_failed(&seen) || ctx.mem.grasps.chance(&seen, &usual) < CERTAIN_MISS;
        if doubtful && let Some(g) = likeliest_grasp(ctx, backend, slot, &pose) {
            return Ok(g);
        }
    }
    let (rot, side) = if free && !pose.use_rim_grasp {
        clear_grasp(ctx, backend, slot, pose.base_rot, pose.grasp_pos)
    } else {
        (pose.base_rot, Vector3::zeros())
    };
    Ok(Grasp {
        pose: pose.moved(rot, side),
        side,
        beside: Vector3::zeros(),
        thin: pose.use_rim_grasp,
        fixed_angle: side != Vector3::zeros(),
        part_half_m: pose.use_rim_grasp.then_some(0.5 * WALL_M),
        touch: None,
    })
}

/// The thing as the cameras show it, for beliefs about grasps.
pub fn as_seen(slot: &ObjectSlot) -> Seen {
    let side = rotate_vec_by_quat(slot.quat_world, [1.0, 0.0, 0.0]);
    Seen {
        key: slot.key,
        at: [slot.pos_world[0], slot.pos_world[1]].map(f64::from),
        yaw: f64::from(side[1].atan2(side[0])),
        half: [slot.half_extents[0], slot.half_extents[1]].map(f64::from),
        top: f64::from(slot.pos_world[2] + slot.half_extents[2]),
    }
}

/// The open hand at a grasp, for beliefs about grasps.
pub fn closing_hand(ctx: &SkillContext<'_>, at: Vector3<f64>, rot: &Matrix3<f64>) -> Close {
    Close {
        at: [at.x, at.y],
        across: [rot[(0, 1)], rot[(1, 1)]],
        tip_z: at.z - ctx.cfg.robot.gripper_tip_overhang_m,
        open: ctx.cfg.robot.gripper_max_width_m,
    }
}

/// After a failed grasp: of all grasps nearby, higher and lower, the one that works in most versions of where the
/// thing may be and at which the hand touches nothing else.
fn likeliest_grasp(
    ctx: &mut SkillContext<'_>,
    backend: &dyn RobotBackend,
    slot: &ObjectSlot,
    pose: &GraspPose,
) -> Option<Grasp> {
    let seen = as_seen(slot);
    // How low the hand may really go is decided by the clearance check below.
    let table_z = f64::from(ctx.mem.esdf.table_z().unwrap_or(0.0));
    let lowest = table_z + ctx.cfg.robot.gripper_tip_overhang_m + TIP_ROOM_M;
    let quarter = rotate_around_axis(pose.base_rot, Vector3::z(), std::f64::consts::FRAC_PI_2);
    let mut tries: Vec<(f64, Matrix3<f64>, Vector3<f64>)> = Vec::new();
    for rot in [pose.base_rot, quarter] {
        for (along, across, up) in nearby_shifts() {
            let half = seen.half[0].max(seen.half[1]);
            let shift = rot.column(0) * (along * half) + rot.column(1) * across;
            let mut at = pose.grasp_pos + shift;
            at.z = (at.z + up).max(lowest);
            let chance = ctx.mem.grasps.chance(&seen, &closing_hand(ctx, at, &rot));
            tries.push((chance, rot, at - pose.grasp_pos));
        }
    }
    tries.sort_by(|a, b| b.0.total_cmp(&a.0));
    tries
        .into_iter()
        .take(MOST_CHECKS)
        .filter(|t| t.0 > 0.0)
        .find(|(_, rot, shift)| {
            let at = pose.grasp_pos + shift;
            ctx.grasp_room(backend, (at, *rot), (slot, half_width(slot, rot))) >= 0.0
        })
        .map(|(_, rot, side)| Grasp {
            pose: pose.moved(rot, side),
            side,
            beside: Vector3::zeros(),
            thin: false,
            fixed_angle: true,
            part_half_m: None,
            touch: None,
        })
}

/// (Share of the half length along the pads, metres across them, metres up); the unchanged grasp comes first.
fn nearby_shifts() -> impl Iterator<Item = (f64, f64, f64)> {
    [0.0, -0.5, 0.5, -1.0, 1.0].into_iter().flat_map(|along| {
        [0.0, -0.008, 0.008].into_iter().flat_map(move |across| {
            [0.0, -0.010, -0.020, -0.035, 0.010].map(move |up| (along, across, up))
        })
    })
}

/// The best hold on the seen surface at which the hand touches nothing else.
fn surface_grasp(
    ctx: &mut SkillContext<'_>,
    backend: &dyn RobotBackend,
    slot: &ObjectSlot,
    mode: GraspMode,
) -> Option<Grasp> {
    for (hold, thin) in seen_holds(ctx, slot) {
        let part = held_part(slot, &hold);
        let yaw = object_grasp_yaw_rad(part.quat_world, part.half_extents);
        let rot = rotate_around_axis(SkillContext::top_down_rot(), Vector3::z(), yaw);
        let pose = plan_grasp_pose(ctx, &part, slot.key, mode, rot).ok()?;
        let rot = roomier_half_turn(ctx, backend, pose.grasp_pos, rot);
        let half = 0.5 * hold.width;
        if ctx.grasp_room(backend, (pose.grasp_pos, rot), (slot, half)) >= 0.0 {
            let side = pose.grasp_pos - pose.usual_place(slot);
            return Some(Grasp {
                pose: pose.moved(rot, Vector3::zeros()),
                side,
                beside: side,
                thin,
                fixed_angle: true,
                part_half_m: Some(half),
                touch: None,
            });
        }
    }
    None
}

/// Different holds on the seen surface, the best first, and whether each is one of a thin wall.
pub(crate) fn seen_holds(ctx: &SkillContext<'_>, slot: &ObjectSlot) -> Vec<(Hold, bool)> {
    let Some(surface) = ctx.mem.surface_of(slot) else {
        return Vec::new();
    };
    let robot = &ctx.cfg.robot;
    let fingers = Fingers {
        widest: robot.gripper_max_width_m,
        pad_half_width: PAD_HALF_WIDTH_M,
        thickness: 2.0 * robot.gripper_finger_half_thick_m,
        depth: 0.65 * robot.gripper_finger_length_m,
    };
    let mut different: Vec<Hold> = Vec::new();
    for hold in holds(&thinned(surface), &fingers) {
        if different.len() >= MOST_CHECKS {
            break;
        }
        let is_like = |r: &Hold| r.is_near(&hold, SAME_PLACE_M, SAME_ANGLE_RAD);
        if !different.iter().any(is_like) {
            different.push(hold);
        }
    }
    different
        .into_iter()
        .map(|h| (h, h.width < WALL_M))
        .collect()
}

/// The part between the fingers as an object of its own, standing on the same ground.
pub(crate) fn held_part(slot: &ObjectSlot, hold: &Hold) -> ObjectSlot {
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
