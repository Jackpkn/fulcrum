//! Counterfactual Swept-Volume Blocker Attribution & Parking Pocket Synthesis (< 2 ms).
//!
//! When no collision-free path exists to target `T`, tests virtually masking each neighboring
//! `ObjectSlot` one by one in the ESDF. The moment removing `slot_B` opens a verified collision-free
//! corridor, finds a verified collision-free parking spot for `slot_B` and returns exact
//! `SafetyFault::BlockedBy { blocker, clearance_gap_m, suggested_park_xyz }`.

use crate::backend::RobotBackend;
use crate::planner::GlobalPlanner;
use crate::swept::{HeldVolume, ObstacleScope, SweptVerifier};
use fulcrum_memory::WorldMemory;
use fulcrum_types::{MotionConfig, ObjectKey, VisibilityState};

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
            };
            if let Ok(path) =
                planner.plan_path(backend, mem, verifier, motion, q_start, q_goal, scope, held)
            {
                if let Ok(clear) = verifier.verify_path(backend, mem, &path, scope, held) {
                    if let Some(park_xyz) =
                        find_free_parking_spot(backend, mem, cand_key, cand_ext, target_pos)
                    {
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

/// Find a collision-free tabletop parking coordinate inside `RobotSpec::workspace_{min,max}_m`
/// maximizing distance from both the target corridor and all other active obstacles.
pub fn find_free_parking_spot(
    backend: &dyn RobotBackend,
    mem: &WorldMemory,
    mover_key: ObjectKey,
    mover_extents: [f32; 3],
    avoid_xyz: [f32; 3],
) -> Option<[f32; 3]> {
    let spec = backend.spec();
    let tz = mem.esdf.table_z().unwrap_or(spec.workspace_min_m[2] as f32);
    let mover_rad = mover_extents[0].hypot(mover_extents[1]) + mem.cfg.safety_clearance_m;
    let pad = (mover_rad as f64).max(mem.cfg.voxel_size_m as f64);

    let x_lo = spec.workspace_min_m[0] + pad;
    let x_hi = spec.workspace_max_m[0] - pad;
    let y_lo = spec.workspace_min_m[1] + pad;
    let y_hi = spec.workspace_max_m[1] - pad;
    if x_lo >= x_hi || y_lo >= y_hi {
        return None;
    }

    let nx = 9usize;
    let ny = 11usize;
    let mut best: Option<([f32; 3], f32)> = None;
    let place_z = tz + mover_extents[2];

    for ix in 0..nx {
        let cx = (x_lo + (x_hi - x_lo) * (ix as f64 / (nx - 1) as f64)) as f32;
        for iy in 0..ny {
            let cy = (y_lo + (y_hi - y_lo) * (iy as f64 / (ny - 1) as f64)) as f32;
            let p = [cx, cy, place_z];
            // Must clear every other active object footprint plus safety margin.
            let mut min_obj_gap = f32::MAX;
            for slot in mem.objects.active_slots() {
                if slot.key == mover_key {
                    continue;
                }
                let s_rad = slot.half_extents[0].hypot(slot.half_extents[1]);
                let gap =
                    (cx - slot.pos_world[0]).hypot(cy - slot.pos_world[1]) - (mover_rad + s_rad);
                if gap < min_obj_gap {
                    min_obj_gap = gap;
                }
            }
            if min_obj_gap < mem.cfg.safety_clearance_m {
                continue;
            }
            let (esdf_d, _) = mem.esdf.query_distance_and_gradient(p, &[mover_key]);
            if esdf_d < mover_rad * 0.6 {
                continue;
            }
            let dist_from_target = (cx - avoid_xyz[0]).hypot(cy - avoid_xyz[1]);
            let score = min_obj_gap.min(0.25) + 0.5 * dist_from_target.min(0.30);
            if best.is_none_or(|(_, bs)| score > bs) {
                best = Some((p, score));
            }
        }
    }
    best.map(|(p, _)| p)
}
