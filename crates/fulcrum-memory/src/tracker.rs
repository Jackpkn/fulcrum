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
    /// Optional calibrated mean RGB color in `[0.0, 1.0]` for identical-shape color re-ID.
    pub mean_rgb: Option<[f32; 3]>,
}

/// Sort 3 half-extents descending (`d0 >= d1 >= d2 >= 1e-4`) so 3D shape signatures are 100%
/// invariant to arbitrary 90-degree object toppling (e.g. an upright can knocked flat onto its side).
#[inline]
pub fn sort3_extents_desc(half_extents: [f32; 3]) -> [f32; 3] {
    let mut d = [
        half_extents[0].max(1e-4),
        half_extents[1].max(1e-4),
        half_extents[2].max(1e-4),
    ];
    if d[0] < d[1] {
        d.swap(0, 1);
    }
    if d[1] < d[2] {
        d.swap(1, 2);
    }
    if d[0] < d[1] {
        d.swap(0, 1);
    }
    d
}

/// Compute a 3D topple-invariant 8-float physical (+ optional RGB + chromatic contrast) signature
/// for sub-2us System 2 re-identification.
#[inline]
pub fn compute_visual_signature_with_contrast(
    _centroid: [f32; 3],
    half_extents: [f32; 3],
    mean_rgb: Option<[f32; 3]>,
    rgb_std: Option<f32>,
) -> [f32; 8] {
    let [d0, d1, d2] = sort3_extents_desc(half_extents);
    let vol = (8.0 * d0 * d1 * d2).max(1e-7);
    let elong = (d0 / d2).min(10.0);
    if let Some([r, g, b]) = mean_rgb {
        let tail = match rgb_std {
            Some(s) => 0.16 * s.clamp(0.0, 1.0),
            None => 0.025 * elong,
        };
        [
            d0,
            d1,
            d2,
            0.02 * vol.ln(),
            tail,
            0.14 * r.clamp(0.0, 1.0),
            0.14 * g.clamp(0.0, 1.0),
            0.14 * b.clamp(0.0, 1.0),
        ]
    } else {
        [
            d0,
            d1,
            d2,
            0.02 * vol.ln(),
            0.02 * elong,
            0.02 * (d0 / d1).min(10.0),
            0.02 * (d1 / d2).min(10.0),
            0.30 * (d0 + d1 + d2),
        ]
    }
}

/// Compute a 3D topple-invariant 8-float physical (+ optional RGB appearance) signature.
#[inline]
pub fn compute_visual_signature(
    centroid: [f32; 3],
    half_extents: [f32; 3],
    mean_rgb: Option<[f32; 3]>,
) -> [f32; 8] {
    compute_visual_signature_with_contrast(centroid, half_extents, mean_rgb, None)
}

/// Depth-only 8-float shape signature (convenience wrapper when RGB is unavailable).
#[inline]
pub fn compute_shape_signature(centroid: [f32; 3], half_extents: [f32; 3]) -> [f32; 8] {
    compute_visual_signature(centroid, half_extents, None)
}

/// Auto-vectorized 8-float L2 signature distance (< 5 ns on Apple Silicon NEON).
#[inline]
pub fn signature_l2(a: &[f32; 8], b: &[f32; 8]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..8 {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum.sqrt()
}

#[inline]
fn smooth_velocity(prev_vel: [f32; 3], prev_pos: [f32; 3], new_pos: [f32; 3], dt_s: f32) -> [f32; 3] {
    let alpha = 0.45f32;
    let mut out = [0.0f32; 3];
    for axis in 0..3 {
        let raw = ((new_pos[axis] - prev_pos[axis]) / dt_s).clamp(-1.5, 1.5);
        let blended = alpha * raw + (1.0 - alpha) * prev_vel[axis];
        out[axis] = if blended.abs() < 0.004 { 0.0 } else { blended };
    }
    out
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
        let cluster_sigs: Vec<[f32; 8]> = clusters
            .iter()
            .map(|c| compute_visual_signature(c.centroid, c.half_extents, c.mean_rgb))
            .collect();

        // Pass 1: Verify stationary slots directly in their cached OBBs via NEON SIMD.
        let mut missing_indices = Vec::new();
        for i in 0..n_slots {
            let slot = &mut registry.active_slots_mut()[i];
            if slot.visibility == VisibilityState::HeldByGripper as u8 {
                slot.last_seen_ns = now_ns;
                if let Some((ci, _)) = find_best_cluster(
                    slot.pos_world,
                    slot.half_extents,
                    &slot.visual_sig,
                    clusters,
                    &cluster_sigs,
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
                let dt_s = (now_ns.saturating_sub(slot.last_seen_ns) as f32 * 1e-9).max(1e-3);
                let prev = slot.pos_world;
                if let Some((ci, dist)) = find_best_cluster(
                    prev,
                    slot.half_extents,
                    &slot.visual_sig,
                    clusters,
                    &cluster_sigs,
                    &used_cluster,
                    cfg.disturbance_reacquire_radius_m.min(0.14).max(cfg.tracker_assoc_radius_m),
                ) {
                    used_cluster[ci] = true;
                    let c = clusters[ci];
                    slot.vel_world = smooth_velocity(slot.vel_world, prev, c.centroid, dt_s);
                    slot.pos_world = c.centroid;
                    if (c.half_extents[2] - slot.half_extents[2]).abs()
                        > 0.35 * slot.half_extents[2].max(slot.half_extents[0])
                    {
                        slot.half_extents = c.half_extents;
                    }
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
                    let next_pos = [
                        0.7 * centroid[0] + 0.3 * prev[0],
                        0.7 * centroid[1] + 0.3 * prev[1],
                        if let Some(tz) = table_z {
                            (0.7 * centroid[2] + 0.3 * prev[2]).max(tz + slot.half_extents[2] * 0.5)
                        } else {
                            0.7 * centroid[2] + 0.3 * prev[2]
                        },
                    ];
                    slot.vel_world = smooth_velocity(slot.vel_world, prev, next_pos, dt_s);
                    slot.pos_world = next_pos;
                }
                slot.last_seen_ns = now_ns;
                slot.confidence = (slot.confidence + 0.1).min(1.0);
                slot.visibility = VisibilityState::Visible as u8;
            } else {
                slot.visibility = VisibilityState::MovedUnconfirmed as u8;
                missing_indices.push(i);
            }
        }

        // Pass 2: Local disturbance re-acquisition + Pass 3: Global visual_sig[8] workspace re-ID
        // (re-locks exact `track_id` even if a human picks up and moves an object 40+ cm away!).
        for idx in missing_indices {
            let slot = &mut registry.active_slots_mut()[idx];
            let local_match = find_best_cluster(
                slot.pos_world,
                slot.half_extents,
                &slot.visual_sig,
                clusters,
                &cluster_sigs,
                &used_cluster,
                cfg.disturbance_reacquire_radius_m,
            );
            let matched = local_match.or_else(|| {
                find_global_signature_match(
                    slot.pos_world,
                    slot.half_extents,
                    &slot.visual_sig,
                    clusters,
                    &cluster_sigs,
                    &used_cluster,
                )
            });

            if let Some((ci, dist)) = matched {
                used_cluster[ci] = true;
                let c = clusters[ci];
                let dt_s = (now_ns.saturating_sub(slot.last_seen_ns) as f32 * 1e-9).max(1e-3);
                slot.vel_world = smooth_velocity(slot.vel_world, slot.pos_world, c.centroid, dt_s);
                slot.pos_world = c.centroid;
                if (c.half_extents[2] - slot.half_extents[2]).abs()
                    > 0.35 * slot.half_extents[2].max(slot.half_extents[0])
                {
                    slot.half_extents = c.half_extents;
                }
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
                slot.vel_world = [0.0; 3];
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
    ref_sig: &[f32; 8],
    clusters: &[ObservedCluster],
    cluster_sigs: &[[f32; 8]],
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
        let c_sorted = sort3_extents_desc(c.half_extents);
        let r_sorted = sort3_extents_desc(ref_extents);
        let size_err = (c_sorted[0] - r_sorted[0]).abs()
            + (c_sorted[1] - r_sorted[1]).abs()
            + (c_sorted[2] - r_sorted[2]).abs();
        let ref_scale = (ref_extents[0] + ref_extents[1] + ref_extents[2]).max(1e-3);
        let sig_err = signature_l2(ref_sig, &cluster_sigs[i]);
        if size_err > 0.65 * ref_scale || sig_err > 0.055 {
            continue;
        }
        let score = dist + 0.5 * size_err + 0.8 * sig_err;
        if best.is_none_or(|(_, _, bs)| score < bs) {
            best = Some((i, dist, score));
        }
    }
    best.map(|(i, d, _)| (i, d))
}

/// Workspace-wide re-identification when an object relocates far beyond local radius.
/// Requires both tight physical signature match AND uniqueness margin over runner-up so two
/// identical objects are never silently swapped (zero unsafe fallback).
fn find_global_signature_match(
    ref_pos: [f32; 3],
    ref_extents: [f32; 3],
    ref_sig: &[f32; 8],
    clusters: &[ObservedCluster],
    cluster_sigs: &[[f32; 8]],
    used: &[bool],
) -> Option<(usize, f32)> {
    let r_sorted = sort3_extents_desc(ref_extents);
    let mut best_idx: Option<usize> = None;
    let mut best_sig = f32::MAX;
    let mut second_sig = f32::MAX;
    for (i, c) in clusters.iter().enumerate() {
        if used[i] || c.point_count == 0 {
            continue;
        }
        let c_sorted = sort3_extents_desc(c.half_extents);
        if (c_sorted[0] - r_sorted[0]).abs() > 0.33 * r_sorted[0] {
            continue;
        }
        let sig_err = signature_l2(ref_sig, &cluster_sigs[i]);
        if sig_err < best_sig {
            second_sig = best_sig;
            best_sig = sig_err;
            best_idx = Some(i);
        } else if sig_err < second_sig {
            second_sig = sig_err;
        }
    }
    let idx = best_idx?;
    // Require tight signature match AND clear ambiguity separation if multiple unowned clusters exist.
    if best_sig > 0.032 {
        return None;
    }
    if second_sig < f32::MAX && second_sig < (best_sig * 1.35).max(best_sig + 0.008) {
        return None;
    }
    let c = clusters[idx];
    let dx = c.centroid[0] - ref_pos[0];
    let dy = c.centroid[1] - ref_pos[1];
    let dz = c.centroid[2] - ref_pos[2];
    Some((idx, (dx * dx + dy * dy + dz * dz).sqrt()))
}

/// C-ABI input descriptor for a tracked object slot during Python-bridge tag reconciliation.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TagStateC {
    pub centroid: [f32; 3],
    pub half_extents: [f32; 3],
    pub visual_sig: [f32; 8],
    pub is_container: u32,
    pub region_anchor: u32,
}

/// C-ABI input descriptor for a live 3D RGB-D foreground cluster during tag reconciliation.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ReconcileClusterC {
    pub centroid: [f32; 3],
    pub half_extents: [f32; 3],
    pub mean_rgb: [f32; 3],
    pub rgb_std: f32,
    pub has_rgb: u32,
}

/// Compute Fulcrum's 8-float topple-invariant 3D shape + RGB + contrast signature over C-ABI.
///
/// # Safety
/// `half_extents` must point to 3 finite `f32`s and `out_sig` must point to 8 writable `f32`s.
/// When `has_rgb != 0`, `mean_rgb` must point to 3 readable `f32`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_compute_visual_sig(
    half_extents: *const f32,
    has_rgb: u32,
    mean_rgb: *const f32,
    has_rgb_std: u32,
    rgb_std: f32,
    out_sig: *mut f32,
) {
    if half_extents.is_null() || out_sig.is_null() {
        return;
    }
    let he = unsafe { core::slice::from_raw_parts(half_extents, 3) };
    let rgb = if has_rgb != 0 && !mean_rgb.is_null() {
        let s = unsafe { core::slice::from_raw_parts(mean_rgb, 3) };
        Some([s[0], s[1], s[2]])
    } else {
        None
    };
    let std_opt = if has_rgb_std != 0 { Some(rgb_std) } else { None };
    let sig = compute_visual_signature_with_contrast([0.0; 3], [he[0], he[1], he[2]], rgb, std_opt);
    let out = unsafe { core::slice::from_raw_parts_mut(out_sig, 8) };
    out.copy_from_slice(&sig);
}

/// Reconcile `n_tags` tracked slots against `n_clusters` live RGB-D clusters (Pass 1 local +
/// Pass 2 unique global re-ID for movable non-container objects), writing cluster index `0..n_clusters-1`
/// or `-1` into `out_matched_idx[t]`.
///
/// # Safety
/// All non-empty slices must point to valid initialized buffers of the specified lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_reconcile_tags(
    tags: *const TagStateC,
    n_tags: usize,
    clusters: *const ReconcileClusterC,
    n_clusters: usize,
    out_matched_idx: *mut i32,
) {
    if n_tags == 0 || out_matched_idx.is_null() {
        return;
    }
    let out = unsafe { core::slice::from_raw_parts_mut(out_matched_idx, n_tags) };
    out.fill(-1);
    if tags.is_null() || clusters.is_null() || n_clusters == 0 {
        return;
    }
    let tag_slice = unsafe { core::slice::from_raw_parts(tags, n_tags) };
    let cl_slice = unsafe { core::slice::from_raw_parts(clusters, n_clusters) };

    let cl_sigs: Vec<[f32; 8]> = cl_slice
        .iter()
        .map(|c| {
            let rgb = if c.has_rgb != 0 { Some(c.mean_rgb) } else { None };
            compute_visual_signature_with_contrast(c.centroid, c.half_extents, rgb, Some(c.rgb_std))
        })
        .collect();

    let mut used = vec![false; n_clusters];
    let mut unmatched: Vec<usize> = Vec::new();

    // Pass 1: Local spatial + visual-signature re-lock (< 10 cm; tighter + shape-bounded for region anchors).
    for (ti, t) in tag_slice.iter().enumerate() {
        let is_region = t.region_anchor != 0;
        let ref_max_xy = t.half_extents[0].max(t.half_extents[1]).max(0.01);
        let max_d = if is_region { 0.06 } else { 0.10 };
        let mut best: Option<(usize, f32)> = None;
        for (ci, c) in cl_slice.iter().enumerate() {
            if used[ci] {
                continue;
            }
            let dx = c.centroid[0] - t.centroid[0];
            let dy = c.centroid[1] - t.centroid[1];
            let dz = c.centroid[2] - t.centroid[2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if d >= max_d {
                continue;
            }
            if is_region {
                let c_max_xy = c.half_extents[0].max(c.half_extents[1]).max(0.01);
                if c_max_xy > 1.8 * ref_max_xy || c_max_xy < 0.45 * ref_max_xy {
                    continue;
                }
            }
            let sig_err = signature_l2(&t.visual_sig, &cl_sigs[ci]);
            if sig_err > 0.065 {
                continue;
            }
            let score = d + 0.8 * sig_err;
            if best.is_none_or(|(_, bs)| score < bs) {
                best = Some((ci, score));
            }
        }
        if let Some((ci, _)) = best {
            used[ci] = true;
            out[ti] = ci as i32;
        } else {
            unmatched.push(ti);
        }
    }

    // Pass 2: Workspace-wide global re-ID strictly for movable non-container objects.
    for ti in unmatched {
        let t = &tag_slice[ti];
        if t.region_anchor != 0 || t.is_container != 0 {
            continue;
        }
        let mut best_ci: Option<usize> = None;
        let mut best_err = f32::MAX;
        let mut second_err = f32::MAX;
        for ci in 0..n_clusters {
            if used[ci] {
                continue;
            }
            let err = signature_l2(&t.visual_sig, &cl_sigs[ci]);
            if err < best_err {
                second_err = best_err;
                best_err = err;
                best_ci = Some(ci);
            } else if err < second_err {
                second_err = err;
            }
        }
        if let Some(ci) = best_ci {
            if best_err <= 0.036
                && !(second_err < f32::MAX && second_err < (best_err * 1.35).max(best_err + 0.008))
            {
                used[ci] = true;
                out[ti] = ci as i32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topple_invariant_visual_signature_matches_upright_and_fallen_cylinder() {
        let upright = [0.032f32, 0.032, 0.074];
        let fallen_x = [0.074f32, 0.032, 0.032];
        let fallen_y = [0.032f32, 0.074, 0.032];
        let rgb = Some([0.82, 0.18, 0.15]);

        let s_up = compute_visual_signature([0.3, 0.0, 0.08], upright, rgb);
        let s_fx = compute_visual_signature([0.35, 0.02, 0.035], fallen_x, rgb);
        let s_fy = compute_visual_signature([0.35, 0.02, 0.035], fallen_y, rgb);
        assert!(signature_l2(&s_up, &s_fx) < 1e-6);
        assert!(signature_l2(&s_up, &s_fy) < 1e-6);

        // Chromatic contrast distinguishes patterned vs solid object with identical mean RGB & size.
        let s_solid = compute_visual_signature_with_contrast([0.3, 0.0, 0.08], upright, rgb, Some(0.02));
        let s_patterned = compute_visual_signature_with_contrast([0.3, 0.0, 0.08], upright, rgb, Some(0.32));
        assert!(signature_l2(&s_solid, &s_patterned) > 0.04);
    }
}
