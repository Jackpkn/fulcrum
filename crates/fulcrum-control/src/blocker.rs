//! Counterfactual Swept-Volume Blocker Attribution & Parking Pocket Synthesis (< 2 ms).
//!
//! When no collision-free path exists to target `T`, tests virtually masking each neighboring
//! `ObjectSlot` one by one in the ESDF. The moment removing `slot_B` opens a verified collision-free
//! corridor, finds a verified collision-free parking spot for `slot_B` and returns exact
//! `SafetyFault::BlockedBy { blocker, clearance_gap_m, suggested_park_xyz }`.

use crate::backend::RobotBackend;
use crate::planner::GlobalPlanner;
use crate::skills::SkillContext;
use crate::swept::{HeldVolume, ObstacleScope, SweptVerifier};
use fulcrum_memory::WorldMemory;
use fulcrum_types::{MotionConfig, ObjectKey, ObjectSlot, VisibilityState};
use nalgebra::Vector3;

#[derive(Clone, Copy, Debug)]
pub struct BlockerDiagnosis {
    pub blocker: ObjectKey,
    pub unlocked_clearance_m: f32,
    pub suggested_park_xyz: [f32; 3],
}

pub struct BlockerAnalyzer;

impl BlockerAnalyzer {
    /// Identify which single obstacle object blocks reaching `q_goal` from `q_start` and
    /// synthesize a verified free parking spot for it inside the robot's reachable workspace.
    #[allow(clippy::too_many_arguments)]
    pub fn diagnose(
        backend: &dyn RobotBackend,
        mem: &WorldMemory,
        planner: &mut GlobalPlanner,
        verifier: &mut SweptVerifier,
        motion: &MotionConfig,
        q_start: &[f64],
        q_goal: &[f64],
        target_key: ObjectKey,
        held: Option<HeldVolume>,
    ) -> Option<BlockerDiagnosis> {
        let target_pos = mem.objects.get(target_key).map(|s| s.pos_world)?;

        // Sort candidate blockers by proximity to target so the immediate obstacle is checked first.
        let mut candidates: Vec<(ObjectKey, f32, [f32; 3], [f32; 3])> = mem
            .objects
            .active_slots()
            .iter()
            .filter(|s| {
                s.key != target_key
                    && s.visibility != VisibilityState::HeldByGripper as u8
                    && s.is_container == 0
            })
            .map(|s| {
                let d2 = (0..3)
                    .map(|k| (s.pos_world[k] - target_pos[k]).powi(2))
                    .sum::<f32>();
                (s.key, d2, s.pos_world, s.half_extents)
            })
            .collect();
        candidates.sort_by(|a, b| a.1.total_cmp(&b.1));

        for (cand_key, _, _, cand_ext) in candidates {
            // Counterfactual: the candidate is removed entirely; the target stays contact-only.
            let ignore = [cand_key];
            let contact = [target_key];
            let scope = ObstacleScope {
                ignore: &ignore,
                contact: &contact,
                touch: None,
            };
            if let Ok(path) =
                planner.plan_path(backend, mem, verifier, motion, q_start, q_goal, scope, held)
            {
                if let Ok(clear) = verifier.verify_path(backend, mem, &path, scope, held) {
                    if let Some(park_xyz) = reachable_parking_spot(
                        backend, mem, planner, motion, cand_key, cand_ext, target_pos,
                    ) {
                        return Some(BlockerDiagnosis {
                            blocker: cand_key,
                            unlocked_clearance_m: clear,
                            suggested_park_xyz: park_xyz,
                        });
                    }
                }
            }
        }
        None
    }
}

/// Best free parking coordinate for an object: far from both the target corridor and every other
/// active obstacle.
pub fn find_free_parking_spot(
    backend: &dyn RobotBackend,
    mem: &WorldMemory,
    mover_key: ObjectKey,
    mover_extents: [f32; 3],
    avoid_xyz: [f32; 3],
) -> Option<[f32; 3]> {
    ranked_parking_spots(backend, mem, mover_key, mover_extents, avoid_xyz)
        .first()
        .copied()
}

fn ranked_parking_spots(
    backend: &dyn RobotBackend,
    mem: &WorldMemory,
    mover_key: ObjectKey,
    mover_extents: [f32; 3],
    avoid_xyz: [f32; 3],
) -> Vec<[f32; 3]> {
    // Beyond comfortable room more distance adds nothing but reach, so the shorter carry wins.
    let score = |p: [f32; 3], gap: f32| {
        gap.min(0.08) + 0.5 * (p[0] - avoid_xyz[0]).hypot(p[1] - avoid_xyz[1]).min(0.20)
    };
    let from = mem
        .objects
        .get(mover_key)
        .map_or(avoid_xyz, |s| s.pos_world);
    let carry = |p: [f32; 3]| (p[0] - from[0]).hypot(p[1] - from[1]);
    let mut spots = free_parking_spots(backend, mem, mover_key, mover_extents);
    spots.sort_by(|a, b| {
        score(b.0, b.1)
            .total_cmp(&score(a.0, a.1))
            .then(carry(a.0).total_cmp(&carry(b.0)))
    });
    spots.into_iter().map(|(p, _)| p).collect()
}

/// Every collision-free tabletop coordinate of a coarse grid inside
/// `RobotSpec::workspace_{min,max}_m`, with its gap to the nearest known object.
pub fn free_parking_spots(
    backend: &dyn RobotBackend,
    mem: &WorldMemory,
    mover_key: ObjectKey,
    mover_extents: [f32; 3],
) -> Vec<([f32; 3], f32)> {
    let spec = backend.spec();
    let tz = mem.esdf.table_z().unwrap_or(spec.workspace_min_m[2] as f32);
    let mover_rad = mover_extents[0].hypot(mover_extents[1]) + mem.cfg.safety_clearance_m;
    let pad = (mover_rad as f64).max(mem.cfg.voxel_size_m as f64);

    let x_lo = spec.workspace_min_m[0] + pad;
    let x_hi = spec.workspace_max_m[0] - pad;
    let y_lo = spec.workspace_min_m[1] + pad;
    let y_hi = spec.workspace_max_m[1] - pad;
    if x_lo >= x_hi || y_lo >= y_hi {
        return Vec::new();
    }

    let nx = 9usize;
    let ny = 11usize;
    let mut spots = Vec::new();
    let place_z = tz + mover_extents[2];
    // Measured surface that belongs to no known object. The table itself is not clutter, so only
    // horizontal distance counts: a low, wide object is always close to the table.
    let clutter: Vec<[f32; 3]> = mem
        .esdf
        .occupied_entries()
        .filter(|(_, e)| e.owner.is_empty() && e.center[2] > tz + mem.cfg.voxel_size_m)
        .map(|(_, e)| e.center)
        .collect();

    for ix in 0..nx {
        let cx = (x_lo + (x_hi - x_lo) * (ix as f64 / (nx - 1) as f64)) as f32;
        for iy in 0..ny {
            let cy = (y_lo + (y_hi - y_lo) * (iy as f64 / (ny - 1) as f64)) as f32;
            let p = [cx, cy, place_z];
            // Must clear every other active object footprint plus safety margin.
            let gap = mem
                .objects
                .active_slots()
                .iter()
                .filter(|s| s.key != mover_key)
                .map(|s| {
                    let s_rad = s.half_extents[0].hypot(s.half_extents[1]);
                    (cx - s.pos_world[0]).hypot(cy - s.pos_world[1]) - (mover_rad + s_rad)
                })
                .fold(f32::MAX, f32::min);
            if gap < mem.cfg.safety_clearance_m {
                continue;
            }
            if clutter
                .iter()
                .any(|c| (cx - c[0]).hypot(cy - c[1]) < mover_rad)
            {
                continue;
            }
            spots.push((p, gap));
        }
    }
    spots
}

/// Best parking spot the hand can actually reach, both on the table and above it.
pub fn reachable_parking_spot(
    backend: &dyn RobotBackend,
    mem: &WorldMemory,
    planner: &mut GlobalPlanner,
    motion: &MotionConfig,
    mover_key: ObjectKey,
    mover_extents: [f32; 3],
    avoid_xyz: [f32; 3],
) -> Option<[f32; 3]> {
    let q = backend.state().q;
    let rot = SkillContext::top_down_rot();
    let tol = mem.cfg.safety_clearance_m as f64 * 0.5;
    let lift = 2.0 * mover_extents[2] + backend.spec().gripper_finger_length_m as f32;
    ranked_parking_spots(backend, mem, mover_key, mover_extents, avoid_xyz)
        .into_iter()
        .find(|p| {
            [p[2], p[2] + lift].iter().all(|&z| {
                let at = Vector3::new(p[0] as f64, p[1] as f64, z as f64);
                planner
                    .solve_target_config(backend, &q, at, rot, tol, motion.ik_rot_tol_rad)
                    .is_ok()
            })
        })
}

/// Extra room demanded between two footprints (m), about one depth voxel of position error.
const FOOTPRINT_GAP_M: f32 = 0.005;
const MAX_WAY_SAMPLES: f32 = 200.0;

/// First known object standing where `mover` must go: along the straight table line `from -> goal`,
/// or only at `goal` when `from` is `None`. Only objects accepted by `movable` count, and lost objects
/// never do. The mover keeps its heading.
pub fn occupant_of_way<'m>(
    mem: &'m WorldMemory,
    mover: &ObjectSlot,
    from: Option<[f32; 2]>,
    goal: [f32; 3],
    movable: impl Fn(&ObjectSlot) -> bool,
) -> Option<&'m ObjectSlot> {
    let start = from.unwrap_or([goal[0], goal[1]]);
    let line = [goal[0] - start[0], goal[1] - start[1]];
    let n = (line[0].hypot(line[1]) / 0.01)
        .ceil()
        .clamp(1.0, MAX_WAY_SAMPLES) as usize;
    let level = |s: &ObjectSlot| {
        (s.pos_world[2] - goal[2]).abs()
            < s.half_extents[2] + mover.half_extents[2] - FOOTPRINT_GAP_M
    };
    mem.objects.active_slots().iter().find(|s| {
        s.key != mover.key
            && s.visibility != VisibilityState::HeldByGripper as u8
            && s.visibility != VisibilityState::TrackingLost as u8
            && movable(s)
            && level(s)
            && (0..=n).any(|i| {
                let u = i as f32 / n as f32;
                let at = [start[0] + line[0] * u, start[1] + line[1] * u];
                footprints_overlap(mover, at, s, [s.pos_world[0], s.pos_world[1]])
            })
    })
}

/// Separating-axis test between two box footprints standing at `pa` and `pb`.
fn footprints_overlap(a: &ObjectSlot, pa: [f32; 2], b: &ObjectSlot, pb: [f32; 2]) -> bool {
    let axes = |s: &ObjectSlot| {
        let x = fulcrum_memory::rotate_vec_by_quat(s.quat_world, [1.0, 0.0, 0.0]);
        let n = x[0].hypot(x[1]).max(1e-6);
        let (c, s) = (x[0] / n, x[1] / n);
        [[c, s], [-s, c]]
    };
    let (aa, ab) = (axes(a), axes(b));
    let spread = |s: &ObjectSlot, own: [[f32; 2]; 2], n: [f32; 2]| {
        (0..2)
            .map(|k| s.half_extents[k] * (own[k][0] * n[0] + own[k][1] * n[1]).abs())
            .sum::<f32>()
    };
    let d = [pb[0] - pa[0], pb[1] - pa[1]];
    aa.into_iter().chain(ab).all(|n| {
        (d[0] * n[0] + d[1] * n[1]).abs() < spread(a, aa, n) + spread(b, ab, n) + FOOTPRINT_GAP_M
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fulcrum_types::SpatialConfig;

    fn world(objects: &[(&str, [f32; 3], [f32; 3])]) -> WorldMemory {
        let cfg = SpatialConfig::derive_from_sensor(0.005, 0.001, 0.002, 0.024, 1_000).unwrap();
        let mut mem = WorldMemory::new(cfg);
        for &(label, pos, half) in objects {
            let mat = fulcrum_types::MaterialClass::Unknown;
            let q = [1.0, 0.0, 0.0, 0.0];
            mem.objects
                .upsert_object(label, 1, pos, q, half, mat, 0.0, 0.35, false, 0)
                .expect("slot");
        }
        mem
    }

    const CRATE: [f32; 3] = [0.068, 0.058, 0.028];

    #[test]
    fn only_objects_on_the_way_at_the_same_level_are_in_the_way() {
        let cube = [0.021, 0.021, 0.030];
        let name = |mem: &WorldMemory, from| {
            let crate_slot = mem.objects.active_slots()[0];
            occupant_of_way(mem, &crate_slot, from, [0.40, -0.10, 0.028], |_| true).is_some()
        };
        let start = Some([0.38, -0.28]);
        let at = |p| world(&[("crate", [0.38, -0.28, 0.028], CRATE), ("cube", p, cube)]);
        assert!(name(&at([0.466, -0.119, 0.030]), start), "at the goal");
        assert!(name(&at([0.39, -0.19, 0.030]), start), "on the way");
        assert!(
            !name(&at([0.39, -0.19, 0.030]), None),
            "only the goal counts"
        );
        assert!(!name(&at([0.57, -0.15, 0.030]), start), "beside the way");
        assert!(!name(&at([0.38, -0.28, 0.086]), start), "riding on top");
        let mut gone = at([0.466, -0.119, 0.030]);
        gone.objects.active_slots_mut()[1].visibility = VisibilityState::TrackingLost as u8;
        assert!(!name(&gone, start), "taken away");
    }
}
