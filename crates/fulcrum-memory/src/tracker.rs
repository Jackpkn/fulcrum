//! System 2 Live Disturbance Tracker (60–200 Hz, ARM64 NEON SIMD accelerated).
//!
//! Compares incoming RGB-D point clouds against cached `ObjectSlot` OBBs in < 0.5 ms:
//! - Stationary objects: smooth centroid & velocity refinement.
//! - Human moves an object mid-task: detects OBB drop (`MovedUnconfirmed`), searches the local
//!   disturbance radius for the unowned foreground cluster matching the object's geometry, re-locks
//!   the same `ObjectKey(class_hash, instance_id)` with ZERO VLM calls, and logs `MovedByDisturbance`.
//! - Object truly vanishes past `tracking_max_age_ns`: transitions to `TrackingLost` (fail-fast).

use crate::delta_log::EpisodicDeltaLog;
use crate::registry::{ObjectRegistry, quat_to_world_to_local_rows};
use fulcrum_simd::{PointCloudSoA, count_points_in_obb};
use fulcrum_types::{DeltaEventKind, FaultKind, ObjectKey, SpatialConfig, VisibilityState};

/// External live observation of an object cluster (from RGB-D segmentation or tracker).
#[derive(Clone, Copy, Debug)]
pub struct ObservedCluster {
    pub centroid: [f32; 3],
    pub half_extents: [f32; 3],
    pub quat: Option<[f32; 4]>,
    pub point_count: u32,
}

pub struct LiveDisturbanceTracker {
    min_obb_points: u32,
}

impl LiveDisturbanceTracker {
    pub fn new(min_obb_points: u32) -> Self {
        Self {
            min_obb_points: min_obb_points.max(1),
        }
    }

    /// Update all active `ObjectSlot`s from the current 3D point cloud + foreground clusters.
    /// Returns the list of `(ObjectKey, new_pos)` re-locked autonomously after human movement.
    pub fn update(
        &self,
        cloud: &PointCloudSoA,
        clusters: &[ObservedCluster],
        registry: &mut ObjectRegistry,
        deltas: &mut EpisodicDeltaLog,
        cfg: &SpatialConfig,
        now_ns: u64,
        table_z: Option<f32>,
    ) -> Vec<(ObjectKey, [f32; 3])> {
        let mut relocated = Vec::new();
        let pad = cfg.voxel_size_m;
        let n_slots = registry.active_slots().len();
        let mut used_cluster = vec![false; clusters.len()];

        // Pass 1: Verify stationary slots directly in their cached OBBs via NEON SIMD.
        let mut missing_indices = Vec::new();
        for i in 0..n_slots {
            let slot = &mut registry.active_slots_mut()[i];
            if slot.visibility == VisibilityState::HeldByGripper as u8 {
                slot.last_seen_ns = now_ns;
                if let Some((ci, _)) = find_best_cluster(
                    slot.pos_world,
                    slot.half_extents,
                    clusters,
                    &used_cluster,
                    cfg.tracker_assoc_radius_m,
                ) {
                    used_cluster[ci] = true;
                    slot.pos_world = clusters[ci].centroid;
                    if let Some(q) = clusters[ci].quat {
                        slot.quat_world = crate::registry::normalize_quat(q);
                        slot.top_normal_world =
                            crate::registry::rotate_vec_by_quat(slot.quat_world, [0.0, 0.0, 1.0]);
                    }
                }
                continue;
            }
            let rot = quat_to_world_to_local_rows(slot.quat_world);
            let padded = [
                slot.half_extents[0] + pad,
                slot.half_extents[1] + pad,
                slot.half_extents[2] + pad,
            ];
            let (cnt, centroid) = count_points_in_obb(cloud, slot.pos_world, rot, padded);
            if cnt >= self.min_obb_points {
                let dt_s = (now_ns.saturating_sub(slot.last_seen_ns) as f32 * 1e-9).max(1e-4);
                let prev = slot.pos_world;
                // Prefer the full matched 3D foreground cluster centroid (avoids partial-corner OBB
                // clipping bias and top-surface Z bias under real single/dual-view RGB-D depth!).
                if let Some((ci, dist)) = find_best_cluster(
                    prev,
                    slot.half_extents,
                    clusters,
                    &used_cluster,
                    cfg.disturbance_reacquire_radius_m.min(0.14).max(cfg.tracker_assoc_radius_m),
                ) {
                    used_cluster[ci] = true;
                    let c = clusters[ci];
                    for axis in 0..3 {
                        slot.vel_world[axis] = (c.centroid[axis] - prev[axis]) / dt_s;
                    }
                    slot.pos_world = c.centroid;
                    if let Some(q) = c.quat {
                        slot.quat_world = crate::registry::normalize_quat(q);
                        slot.top_normal_world =
                            crate::registry::rotate_vec_by_quat(slot.quat_world, [0.0, 0.0, 1.0]);
                    }
                    if dist > cfg.voxel_size_m * 2.0 {
                        deltas.push(
                            now_ns,
                            DeltaEventKind::MovedByDisturbance,
                            slot.key,
                            ObjectKey::EMPTY,
                            c.centroid,
                            dist,
                            FaultKind::None,
                        );
                        relocated.push((slot.key, c.centroid));
                    }
                } else {
                    for axis in 0..3 {
                        slot.vel_world[axis] = (centroid[axis] - prev[axis]) / dt_s;
                        slot.pos_world[axis] = 0.7 * centroid[axis] + 0.3 * prev[axis];
                    }
                    if let Some(tz) = table_z {
                        slot.pos_world[2] =
                            slot.pos_world[2].max(tz + slot.half_extents[2] * 0.5);
                    }
                }
                slot.last_seen_ns = now_ns;
                slot.confidence = (slot.confidence + 0.1).min(1.0);
                slot.visibility = VisibilityState::Visible as u8;
            } else {
                slot.visibility = VisibilityState::MovedUnconfirmed as u8;
                missing_indices.push(i);
            }
        }

        // Pass 2: Autonomous System 2 re-acquisition for moved objects (ZERO VLM calls).
        for idx in missing_indices {
            let slot = &mut registry.active_slots_mut()[idx];
            if let Some((ci, dist)) = find_best_cluster(
                slot.pos_world,
                slot.half_extents,
                clusters,
                &used_cluster,
                cfg.disturbance_reacquire_radius_m,
            ) {
                used_cluster[ci] = true;
                let c = clusters[ci];
                let dt_s = (now_ns.saturating_sub(slot.last_seen_ns) as f32 * 1e-9).max(1e-3);
                for axis in 0..3 {
                    slot.vel_world[axis] = (c.centroid[axis] - slot.pos_world[axis]) / dt_s;
                }
                slot.pos_world = c.centroid;
                if let Some(q) = c.quat {
                    slot.quat_world = crate::registry::normalize_quat(q);
                    slot.top_normal_world =
                        crate::registry::rotate_vec_by_quat(slot.quat_world, [0.0, 0.0, 1.0]);
                }
                slot.last_seen_ns = now_ns;
                slot.confidence = 0.95;
                slot.visibility = VisibilityState::Visible as u8;
                deltas.push(
                    now_ns,
                    DeltaEventKind::MovedByDisturbance,
                    slot.key,
                    ObjectKey::EMPTY,
                    c.centroid,
                    dist,
                    FaultKind::None,
                );
                relocated.push((slot.key, c.centroid));
            } else if now_ns.saturating_sub(slot.last_seen_ns) > cfg.tracking_max_age_ns {
                // Hard fail-fast: never hallucinate pose when object genuinely disappeared.
                slot.visibility = VisibilityState::TrackingLost as u8;
                slot.confidence = 0.0;
            } else {
                slot.confidence = (slot.confidence * 0.92).max(0.05);
            }
        }

        relocated
    }
}

fn find_best_cluster(
    ref_pos: [f32; 3],
    ref_extents: [f32; 3],
    clusters: &[ObservedCluster],
    used: &[bool],
    max_radius_m: f32,
) -> Option<(usize, f32)> {
    let mut best: Option<(usize, f32, f32)> = None;
    for (i, c) in clusters.iter().enumerate() {
        if used[i] || c.point_count == 0 {
            continue;
        }
        let dx = c.centroid[0] - ref_pos[0];
        let dy = c.centroid[1] - ref_pos[1];
        let dz = c.centroid[2] - ref_pos[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist > max_radius_m {
            continue;
        }
        // Check rotation-invariant size compatibility (compare sorted XY extents + Z)
        // so rotating an object 90 deg never breaks association.
        let (c_big, c_small) = if c.half_extents[0] >= c.half_extents[1] {
            (c.half_extents[0], c.half_extents[1])
        } else {
            (c.half_extents[1], c.half_extents[0])
        };
        let (r_big, r_small) = if ref_extents[0] >= ref_extents[1] {
            (ref_extents[0], ref_extents[1])
        } else {
            (ref_extents[1], ref_extents[0])
        };
        let size_err = (c_big - r_big).abs()
            + (c_small - r_small).abs()
            + (c.half_extents[2] - ref_extents[2]).abs();
        let ref_scale = (ref_extents[0] + ref_extents[1] + ref_extents[2]).max(1e-3);
        if size_err > 1.2 * ref_scale {
            continue;
        }
        let score = dist + 0.5 * size_err;
        if best.is_none_or(|(_, _, bs)| score < bs) {
            best = Some((i, dist, score));
        }
    }
    best.map(|(i, d, _)| (i, d))
}
