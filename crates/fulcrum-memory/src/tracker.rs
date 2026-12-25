//! System 2 Live Disturbance Tracker (60–200 Hz, ARM64 NEON SIMD accelerated).
//!
//! Compares incoming RGB-D point clouds against cached `ObjectSlot` OBBs in < 0.5 ms:
//! - Stationary objects: smooth centroid & velocity refinement.
//! - Human moves an object mid-task: detects OBB drop (`MovedUnconfirmed`), searches the local
//!   disturbance radius for the unowned foreground cluster matching the object's geometry, re-locks
//!   the same `ObjectKey(class_hash, instance_id)` with ZERO VLM calls, and logs `MovedByDisturbance`.
//! - Object truly vanishes past `tracking_max_age_ns`: transitions to `TrackingLost` (fail-fast).

use crate::delta_log::EpisodicDeltaLog;
use crate::one_place;
use crate::own_colour::OwnColours;
use crate::registry::ObjectRegistry;
use crate::settled::View;
use crate::standers::Standers;
use crate::tracker::assign::Sought;
use crate::visibility::HIDDEN_HORIZON_NS;
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{
    DeltaEventKind, FaultKind, ObjectKey, ObjectSlot, SpatialConfig, VisibilityState,
};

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
fn smooth_velocity(
    prev_vel: [f32; 3],
    prev_pos: [f32; 3],
    new_pos: [f32; 3],
    dt_s: f32,
) -> [f32; 3] {
    let alpha = 0.45f32;
    let mut out = [0.0f32; 3];
    for axis in 0..3 {
        let raw = ((new_pos[axis] - prev_pos[axis]) / dt_s).clamp(-1.5, 1.5);
        let blended = alpha * raw + (1.0 - alpha) * prev_vel[axis];
        out[axis] = if blended.abs() < 0.004 { 0.0 } else { blended };
    }
    out
}

/// A thing from elsewhere is not found where an equal one is believed to be that nothing else in the picture shows.
fn drop_taken_places(
    choice: &mut [Option<usize>],
    slots: &[ObjectSlot],
    clusters: &[ObservedCluster],
) {
    for i in 0..slots.len() {
        let Some(c) = choice[i].map(|j| &clusters[j]) else {
            continue;
        };
        let is_taken =
            |k: usize| k != i && choice[k].is_none() && one_place::is_place_of(c, &slots[k]);
        if assign::is_elsewhere(&slots[i], c) && (0..slots.len()).any(is_taken) {
            choice[i] = None;
        }
    }
}

pub struct LiveDisturbanceTracker {
    min_obb_points: u32,
    /// Things without a name, which a lost thing must not be mistaken for.
    pub(crate) standers: Standers,
    /// Things that a picture showed whole and unmistakably, when it did so last and how.
    clearly_seen: Vec<(ObjectKey, u64, View)>,
    /// When a picture last showed a thing itself, see `shown_ns`.
    shown: Vec<(ObjectKey, u64)>,
}

impl LiveDisturbanceTracker {
    pub fn new(min_obb_points: u32) -> Self {
        Self {
            min_obb_points: min_obb_points.max(1),
            standers: Standers::default(),
            clearly_seen: Vec::new(),
            shown: Vec::new(),
        }
    }

    /// When a picture last showed the whole thing by itself, so that it cannot have been anything else.
    pub fn clearly_seen_ns(&self, key: ObjectKey) -> Option<u64> {
        let (_, t, _) = self.clearly_seen.iter().find(|(k, ..)| *k == key)?;
        Some(*t)
    }

    /// When a picture last showed this thing itself and not only that its place is filled.
    pub fn shown_ns(&self, key: ObjectKey) -> Option<u64> {
        let (_, t) = self.shown.iter().find(|(k, _)| *k == key)?;
        Some(*t)
    }

    /// How the picture of `now_ns` showed a thing.
    pub(crate) fn view_of(&self, key: ObjectKey, now_ns: u64) -> View {
        let seen = self.clearly_seen.iter().find(|(k, ..)| *k == key);
        seen.filter(|(_, t, _)| *t == now_ns)
            .map_or(View::Part, |(.., view)| *view)
    }

    /// Which cluster shows which free thing, and whether points still fill each thing's old place.
    fn who_is_who(
        &self,
        cloud: &PointCloudSoA,
        clusters: &[ObservedCluster],
        used: &[bool],
        slots: &[ObjectSlot],
        view: &assign::View<'_>,
    ) -> (Vec<Option<usize>>, Vec<bool>) {
        let held = |s: &ObjectSlot| s.visibility == VisibilityState::HeldByGripper as u8;
        let there: Vec<bool> = slots
            .iter()
            .map(|s| {
                presence::is_there(cloud, s, view.pad_m, self.min_obb_points)
                    && !clusters.iter().any(|c| assign::is_replaced(s, c))
                    && !view.colours.is_gone(s, view.shows_place_of(s))
            })
            .collect();
        let free: Vec<usize> = (0..slots.len()).filter(|&i| !held(&slots[i])).collect();
        let sought: Vec<Sought> = free
            .iter()
            .map(|&i| Sought::new(&slots[i], there[i], clusters, view))
            .collect();
        let found = assign::decide(
            &sought,
            clusters,
            |i, j| {
                let (slot, c) = (&sought[i].slot, &clusters[j]);
                used[j]
                    || self.standers.is_another(slot, c, view.colours)
                    || view.colours.is_not(slot, c)
                    || view.colours.is_twin(slot, c)
            },
            |j| used[j] || slots.iter().any(|s| assign::is_part_of(s, &clusters[j])),
        );
        let mut choice = vec![None; slots.len()];
        for (&i, j) in free.iter().zip(found) {
            choice[i] = j;
        }
        drop_taken_places(&mut choice, slots, clusters);
        (choice, there)
    }

    /// Update all active `ObjectSlot`s from the current 3D point cloud + foreground clusters.
    /// Returns the list of `(ObjectKey, new_pos)` re-locked autonomously after human movement.
    pub fn update(
        &mut self,
        cloud: &PointCloudSoA,
        clusters: &[ObservedCluster],
        registry: &mut ObjectRegistry,
        deltas: &mut EpisodicDeltaLog,
        cfg: &SpatialConfig,
        maybe_hidden: Option<&[ObjectKey]>,
        colours: &OwnColours,
        now_ns: u64,
    ) -> Vec<(ObjectKey, [f32; 3])> {
        // Without frames nothing is known about the view: neither "hidden" nor "seen empty".
        let views_known = maybe_hidden.is_some();
        let maybe_hidden = maybe_hidden.unwrap_or(&[]);
        let mut relocated = Vec::new();
        let pad = cfg.voxel_size_m;
        let n_slots = registry.active_slots().len();
        let mut used_cluster = vec![false; clusters.len()];

        // Pass 0: held payloads claim everything seen at their known place in the hand before any
        // free object can mistake it for itself. Their pose stays the one from joint positions.
        let known = registry.active_slots().to_vec();
        for slot in registry.active_slots_mut() {
            if slot.visibility == VisibilityState::HeldByGripper as u8 {
                slot.last_seen_ns = now_ns;
                partial::claim_held(slot, &known, clusters, &mut used_cluster);
            }
        }

        let view = assign::View {
            pad_m: pad,
            hidden: views_known.then_some(maybe_hidden),
            colours,
            now_ns,
        };
        let (choice, there) = self.who_is_who(cloud, clusters, &used_cluster, &known, &view);
        self.note_clearly_seen(&known, clusters, &choice, now_ns);
        for (slot, ci) in registry.active_slots_mut().iter_mut().zip(&choice) {
            let colour = ci.and_then(|ci| assign::first_colour(slot, &clusters[ci]));
            slot.visual_sig = colour.unwrap_or(slot.visual_sig);
        }

        // Pass 1: Verify stationary slots directly in their cached OBBs via NEON SIMD.
        let mut missing_indices = Vec::new();
        for i in 0..n_slots {
            let slot = &mut registry.active_slots_mut()[i];
            if slot.visibility == VisibilityState::HeldByGripper as u8 {
                continue;
            }
            let far = |c: &ObservedCluster| {
                let d = (0..3).map(|k| (c.centroid[k] - slot.pos_world[k]).powi(2));
                d.sum::<f32>().sqrt()
            };
            let match_ = choice[i].map(|ci| (ci, far(&clusters[ci])));
            let reach = cfg
                .disturbance_reacquire_radius_m
                .min(0.14)
                .max(cfg.tracker_assoc_radius_m);
            if there[i] && match_.is_none_or(|(_, d)| d <= reach) {
                let dt_s = (now_ns.saturating_sub(slot.last_seen_ns) as f32 * 1e-9).max(1e-3);
                let prev = slot.pos_world;
                if let Some((ci, dist)) = match_ {
                    let c = partial::completed(slot, &clusters[ci]);
                    if partial::holds_another(slot, &c, &known, maybe_hidden.contains(&slot.key)) {
                        // Merged with a neighbour: neither its centre nor its size is this object's.
                        slot.vel_world = [0.0; 3];
                    } else if !partial::is_full_view(slot, &c) {
                        // Points still fill the old place, so a far fragment is something else.
                        let pos = partial::covering_position(slot, &c, cloud, &known);
                        let jump = (pos[0] - prev[0]).hypot(pos[1] - prev[1]);
                        let near = jump < slot.half_extents[0].max(slot.half_extents[1]);
                        if !near && views_known && !maybe_hidden.contains(&slot.key) {
                            // The camera sees the old place empty: the few points left in it belong
                            // to whatever stands beside it, perhaps this very object.
                            slot.visibility = VisibilityState::MovedUnconfirmed as u8;
                            missing_indices.push(i);
                            continue;
                        }
                        used_cluster[ci] = near;
                        // A correction below the depth resolution is noise, not motion.
                        if used_cluster[ci] && jump > cfg.voxel_size_m {
                            slot.vel_world = smooth_velocity(slot.vel_world, prev, pos, dt_s);
                            slot.pos_world = pos;
                        } else {
                            slot.vel_world = [0.0; 3];
                        }
                    } else {
                        used_cluster[ci] = true;
                        slot.vel_world = smooth_velocity(slot.vel_world, prev, c.centroid, dt_s);
                        slot.pos_world = c.centroid;
                        if partial::toppled(slot.half_extents, c.half_extents) {
                            slot.half_extents = c.half_extents;
                        }
                        if let Some(q) = c.quat {
                            slot.half_extents =
                                partial::sizes_along(slot.half_extents, c.half_extents);
                            slot.quat_world = crate::registry::normalize_quat(q);
                            slot.top_normal_world = crate::registry::rotate_vec_by_quat(
                                slot.quat_world,
                                [0.0, 0.0, 1.0],
                            );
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
                    }
                } else {
                    // Part of the object is still where it was; the rest is hidden or merged. The
                    // centre of the visible points is not the object's centre, so keep the pose.
                    slot.vel_world = [0.0; 3];
                }
                slot.last_seen_ns = now_ns;
                slot.confidence = (slot.confidence + 0.1).min(1.0);
                slot.visibility = VisibilityState::Visible as u8;
            } else {
                slot.visibility = VisibilityState::MovedUnconfirmed as u8;
                missing_indices.push(i);
            }
        }

        // Pass 2: things that left their place are where the whole picture says they are, however far that is.
        for idx in missing_indices {
            let slot = &mut registry.active_slots_mut()[idx];
            let hidden = maybe_hidden.contains(&slot.key);
            let matched = choice[idx]
                .filter(|&ci| !partial::holds_another(slot, &clusters[ci], &known, hidden));
            if let Some(ci) = matched {
                used_cluster[ci] = true;
                let mut c = partial::completed(slot, &clusters[ci]);
                if !partial::nearly_fits(slot, &c) {
                    c.centroid = partial::covering_position(slot, &c, cloud, &known);
                }
                let d = (0..3).map(|k| (c.centroid[k] - slot.pos_world[k]).powi(2));
                let dist = d.sum::<f32>().sqrt();
                let dt_s = (now_ns.saturating_sub(slot.last_seen_ns) as f32 * 1e-9).max(1e-3);
                slot.vel_world = smooth_velocity(slot.vel_world, slot.pos_world, c.centroid, dt_s);
                slot.pos_world = c.centroid;
                let known = partial::sizes_along(slot.half_extents, c.half_extents);
                if c.quat.is_some() {
                    slot.half_extents = known;
                }
                if partial::toppled(slot.half_extents, c.half_extents) {
                    slot.half_extents = c.half_extents;
                } else if !partial::is_full_view(slot, &c) {
                    // Either view may have left out a side edge, and neither can add one. The top is
                    // seen from above in any view, so the height is already right.
                    slot.half_extents = partial::with_missed_edges(known, c.half_extents);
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
            } else if maybe_hidden.contains(&slot.key)
                && now_ns.saturating_sub(slot.last_seen_ns) < HIDDEN_HORIZON_NS
            {
                // Something blocks the view, often the robot itself. That is no sign of motion.
                slot.visibility = VisibilityState::Occluded as u8;
            } else if now_ns.saturating_sub(slot.last_seen_ns) > cfg.tracking_max_age_ns {
                // Hard fail-fast: never hallucinate pose when object genuinely disappeared.
                slot.visibility = VisibilityState::TrackingLost as u8;
                slot.confidence = 0.0;
                slot.vel_world = [0.0; 3];
            } else {
                slot.confidence = (slot.confidence * 0.92).max(0.05);
            }
        }

        self.note_shown(registry.active_slots(), clusters, &choice, &view);
        relocated
    }

    /// A thing shows if something of about its size and of its colour is seen at the place that is believed now, or if
    /// most of what is seen there has its colour: beside others or in a box it may never show as one body.
    fn note_shown(
        &mut self,
        slots: &[ObjectSlot],
        clusters: &[ObservedCluster],
        choice: &[Option<usize>],
        view: &assign::View<'_>,
    ) {
        self.shown
            .retain(|(k, _)| slots.iter().any(|s| s.key == *k));
        let in_view = |s: &ObjectSlot| s.visibility == VisibilityState::Visible as u8;
        for (slot, ci) in slots.iter().zip(choice).filter(|(s, _)| in_view(s)) {
            let is_it = ci.is_some_and(|ci| {
                let c = partial::completed(slot, &clusters[ci]);
                presence::alike(slot.half_extents, c.half_extents)
                    && assign::looks_right(slot, &c)
                    && !assign::is_elsewhere(slot, &c)
            });
            if is_it || view.colours.shows(slot) {
                self.shown.retain(|(k, _)| *k != slot.key);
                self.shown.push((slot.key, view.now_ns));
            }
        }
    }

    fn note_clearly_seen(
        &mut self,
        slots: &[ObjectSlot],
        clusters: &[ObservedCluster],
        choice: &[Option<usize>],
        now_ns: u64,
    ) {
        self.clearly_seen
            .retain(|(k, ..)| slots.iter().any(|s| s.key == *k));
        for (slot, ci) in slots.iter().zip(choice) {
            let Some(c) = &ci.map(|ci| partial::completed(slot, &clusters[ci])) else {
                continue;
            };
            if partial::nearly_fits(slot, c) && assign::looks_right(slot, c) {
                self.clearly_seen.retain(|(k, ..)| *k != slot.key);
                let view = if partial::fits(slot, c) {
                    View::Exact(c.centroid)
                } else {
                    View::Whole
                };
                self.clearly_seen.push((slot.key, now_ns, view));
            }
        }
    }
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
    let std_opt = if has_rgb_std != 0 {
        Some(rgb_std)
    } else {
        None
    };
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
            let rgb = if c.has_rgb != 0 {
                Some(c.mean_rgb)
            } else {
                None
            };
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
    fn a_lost_can_is_not_the_one_that_stands_in_the_box() {
        let slot = |name, pos_world| ObjectSlot {
            key: ObjectKey::from_label(name, 1),
            pos_world,
            half_extents: [0.021, 0.021, 0.034],
            visibility: VisibilityState::Occluded as u8,
            ..Default::default()
        };
        let seen = ObservedCluster {
            centroid: [0.339, 0.250, 0.036],
            half_extents: [0.021, 0.022, 0.036],
            quat: None,
            point_count: 100,
            mean_rgb: None,
        };
        let (rode_away, in_the_box) = (
            slot("a", [0.566, -0.606, 0.036]),
            slot("b", [0.338, 0.244, 0.052]),
        );
        let after = |slots: &[ObjectSlot], mut choice: Vec<Option<usize>>| {
            drop_taken_places(&mut choice, slots, &[seen, seen]);
            choice
        };
        let both = [rode_away, in_the_box];
        assert_eq!(after(&both, vec![Some(0), None]), [None, None]);
        assert_eq!(after(&both, vec![None, Some(0)]), [None, Some(0)]);
        assert_eq!(
            after(&both, vec![Some(0), Some(1)]),
            [Some(0), Some(1)],
            "the other one shows elsewhere"
        );
        let red = [0.9, 0.2, 0.2];
        let other = ObjectSlot {
            visual_sig: compute_visual_signature([0.0; 3], in_the_box.half_extents, Some(red)),
            ..in_the_box
        };
        let blue = ObservedCluster {
            mean_rgb: Some([0.2, 0.4, 0.9]),
            ..seen
        };
        let mut choice = vec![Some(0), None];
        drop_taken_places(&mut choice, &[rode_away, other], &[blue]);
        assert_eq!(choice, [Some(0), None], "a red one cannot look like that");
    }

    /// A person took a flat purple block from the tall light-blue one below it. Points still fill its place.
    #[test]
    fn what_was_below_a_thing_does_not_show_the_thing() {
        let block = ObjectSlot {
            key: ObjectKey::from_label("block", 1),
            pos_world: [0.5, 0.0, 0.09],
            half_extents: [0.030, 0.022, 0.010],
            visual_sig: compute_visual_signature(
                [0.0; 3],
                [0.030, 0.022, 0.010],
                Some([0.7, 0.35, 0.8]),
            ),
            visibility: VisibilityState::Visible as u8,
            ..Default::default()
        };
        let body = |half_extents, rgb| ObservedCluster {
            centroid: [0.5, 0.0, 0.08],
            half_extents,
            quat: None,
            point_count: 100,
            mean_rgb: Some(rgb),
        };
        let shown = |c| {
            let mut t = LiveDisturbanceTracker::new(4);
            let view = assign::View {
                pad_m: 0.008,
                hidden: Some(&[]),
                colours: &OwnColours::default(),
                now_ns: 7,
            };
            t.note_shown(&[block], &[c], &[Some(0)], &view);
            t.shown_ns(block.key)
        };
        let itself = body([0.027, 0.020, 0.012], [0.65, 0.33, 0.75]);
        assert_eq!(shown(itself), Some(7), "measured a little wrong");
        let below = [0.018, 0.018, 0.060];
        assert_eq!(shown(body(below, [0.35, 0.8, 0.85])), None);
        assert_eq!(shown(body(below, [0.7, 0.35, 0.8])), None, "another size");
        let equal_size = body(block.half_extents, [0.35, 0.8, 0.85]);
        assert_eq!(shown(equal_size), None, "another colour");
        let elsewhere = ObservedCluster {
            centroid: [0.6, 0.0, 0.08],
            ..itself
        };
        assert_eq!(shown(elsewhere), None, "not where it is believed to be");
    }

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
        let s_solid =
            compute_visual_signature_with_contrast([0.3, 0.0, 0.08], upright, rgb, Some(0.02));
        let s_patterned =
            compute_visual_signature_with_contrast([0.3, 0.0, 0.08], upright, rgb, Some(0.32));
        assert!(signature_l2(&s_solid, &s_patterned) > 0.04);
    }
}

// ---------------------------------------------------------------------------------------------
// Cluster re-lock for adapters that track labelled objects as per-frame RGB-D clusters (LIBERO).
// ---------------------------------------------------------------------------------------------

pub(crate) mod assign;
pub(crate) mod partial;
pub(crate) mod presence;
mod support;

/// Tag flags for [`TagObservation::flags`].
pub const TAG_REGION_ANCHOR: u32 = 1;
pub const TAG_CONTAINER: u32 = 2;
pub const TAG_HELD: u32 = 4;
/// A release estimate constrains association until a local observation confirms it.
pub const TAG_RELEASE_PENDING: u32 = 8;

/// Pass-1 local re-lock radius (m); tighter for `box_uv` sub-region anchors.
const RELOCK_RADIUS_M: f32 = 0.10;
const RELOCK_REGION_RADIUS_M: f32 = 0.06;
/// Largest-extent ratio a re-lock may accept (sorted dims are topple-invariant).
const SIZE_RATIO_RANGE: (f32, f32) = (0.55, 1.8);
/// Footprint ratio a region anchor may accept.
const REGION_FOOTPRINT_RANGE: (f32, f32) = (0.45, 1.8);
const LOCAL_MAX_SIG_ERR: f32 = 0.065;
const LOCAL_SIG_WEIGHT: f32 = 0.8;
const GLOBAL_MAX_SIG_ERR: f32 = 0.036;
/// A global re-ID is ambiguous when the runner-up is within this factor / margin of the best.
const GLOBAL_AMBIGUITY_RATIO: f32 = 1.35;
const GLOBAL_AMBIGUITY_MARGIN: f32 = 0.008;
/// Margin (m) added to a cluster box when testing whether it encloses a tracked object.
const ENCLOSE_MARGIN_M: f32 = 0.01;

/// A labelled object's last known state.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TagObservation {
    pub pos: [f32; 3],
    pub half_extents: [f32; 3],
    /// `[w, x, y, z]`.
    pub quat: [f32; 4],
    pub signature: [f32; 8],
    pub flags: u32,
}

/// One fresh RGB-D cluster. `rgb_std` is NaN when unknown; `has_rgb == 0` when colour is unknown.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ClusterObservation {
    pub centroid: [f32; 3],
    pub half_extents: [f32; 3],
    pub quat: [f32; 4],
    pub mean_rgb: [f32; 3],
    pub rgb_std: f32,
    pub has_rgb: u32,
}

impl ClusterObservation {
    pub fn signature(&self) -> [f32; 8] {
        let rgb = (self.has_rgb != 0).then_some(self.mean_rgb);
        let std = (!self.rgb_std.is_nan()).then_some(self.rgb_std);
        compute_visual_signature_with_contrast(self.centroid, self.half_extents, rgb, std)
    }

    /// Whether world point `p` lies inside this cluster's yaw-oriented box (plus margin).
    fn encloses(&self, p: [f32; 3]) -> bool {
        let q = self.quat;
        let yaw = 2.0 * q[3].atan2(q[0]);
        let (sy, cy) = yaw.sin_cos();
        let d = [
            p[0] - self.centroid[0],
            p[1] - self.centroid[1],
            p[2] - self.centroid[2],
        ];
        let local = [d[0] * cy + d[1] * sy, -d[0] * sy + d[1] * cy, d[2]];
        (0..3).all(|a| local[a].abs() <= self.half_extents[a] + ENCLOSE_MARGIN_M)
    }
}

/// Re-lock outcome per tag.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelockState {
    Unmatched = 0,
    Matched = 1,
    /// The tag sits inside a cluster that encloses 2+ tags (e.g. bowl inside drawer): keep last pose.
    Merged = 2,
    Support = 3,
}

fn max3(v: [f32; 3]) -> f32 {
    v[0].max(v[1]).max(v[2])
}

fn ratio_in(r: f32, range: (f32, f32)) -> bool {
    (range.0..=range.1).contains(&r)
}

/// Match labelled tags to fresh clusters: composite-cluster detection, then a local spatial +
/// signature re-lock, then a workspace-wide signature re-ID for movable non-container items.
/// Returns, per tag, the matched cluster index (or -1) and its [`RelockState`].
pub fn relock_tags(
    tags: &[TagObservation],
    clusters: &[ClusterObservation],
) -> Vec<(i32, RelockState)> {
    let sigs: Vec<[f32; 8]> = clusters.iter().map(ClusterObservation::signature).collect();
    let mut used = vec![false; clusters.len()];
    let mut out = vec![(-1i32, RelockState::Unmatched); tags.len()];

    for (ci, c) in clusters.iter().enumerate() {
        let inside: Vec<usize> = (0..tags.len())
            .filter(|&t| tags[t].flags & TAG_HELD == 0 && c.encloses(tags[t].pos))
            .collect();
        if inside.len() >= 2 {
            used[ci] = true;
            for t in inside {
                out[t].1 = RelockState::Merged;
            }
        }
    }

    // A confirmed footprint says nothing about the item inside. Do not
    // substitute the composite height for the support height.
    for (ti, tag) in tags.iter().enumerate() {
        if out[ti].1 != RelockState::Merged {
            continue;
        }
        let mut matches = clusters.iter().enumerate().filter(|(ci, c)| {
            used[*ci]
                && c.encloses(tag.pos)
                && support::confirmed(tag, c)
                && tags
                    .iter()
                    .any(|t| t.flags & TAG_RELEASE_PENDING != 0 && c.encloses(t.pos))
                // A nested stack needs a separate height measurement to
                // decide which surface is exposed. Preserve both as merged.
                && tags.iter().filter(|t| t.flags & (TAG_CONTAINER | TAG_HELD) == TAG_CONTAINER
                    && c.encloses(t.pos)).count() == 1
        });
        if let (Some((ci, _)), None) = (matches.next(), matches.next()) {
            out[ti] = (ci as i32, RelockState::Support);
        }
    }

    let mut unmatched = Vec::new();
    for (ti, tag) in tags.iter().enumerate() {
        // A held tag's last visible location may now contain another object.
        if tag.flags & TAG_HELD != 0 || out[ti].1 != RelockState::Unmatched {
            continue;
        }
        let region = tag.flags & TAG_REGION_ANCHOR != 0;
        let radius = if region {
            RELOCK_REGION_RADIUS_M
        } else {
            RELOCK_RADIUS_M
        };
        let ref_xy = tag.half_extents[0].max(tag.half_extents[1]).max(0.01);
        let ref_max = max3(tag.half_extents).max(1e-4);
        let mut best: Option<(usize, f32)> = None;
        let mut runner_up = f32::INFINITY;
        for (ci, c) in clusters.iter().enumerate() {
            if used[ci] {
                continue;
            }
            let d = (0..3)
                .map(|a| (c.centroid[a] - tag.pos[a]).powi(2))
                .sum::<f32>()
                .sqrt();
            if d >= radius {
                continue;
            }
            let c_xy = c.half_extents[0].max(c.half_extents[1]).max(0.01);
            if region && !ratio_in(c_xy / ref_xy, REGION_FOOTPRINT_RANGE) {
                continue;
            }
            if !ratio_in(max3(c.half_extents) / ref_max, SIZE_RATIO_RANGE) {
                continue;
            }
            let err = signature_l2(&tag.signature, &sigs[ci]);
            if err > LOCAL_MAX_SIG_ERR {
                continue;
            }
            let score = d + LOCAL_SIG_WEIGHT * err;
            if best.is_none_or(|(_, s)| score < s) {
                runner_up = best.map_or(f32::INFINITY, |(_, s)| s);
                best = Some((ci, score));
            } else {
                runner_up = runner_up.min(score);
            }
        }
        // Do not let cluster order resolve a crossing. A local tie must also
        // bypass global appearance-only matching on this observation.
        if best.is_some_and(|(_, score)| runner_up - score <= 0.003) {
            continue;
        }
        match best {
            Some((ci, _)) => {
                used[ci] = true;
                out[ti] = (ci as i32, RelockState::Matched);
            }
            None => unmatched.push(ti),
        }
    }

    for ti in unmatched {
        let tag = &tags[ti];
        if tag.flags & (TAG_REGION_ANCHOR | TAG_CONTAINER | TAG_RELEASE_PENDING) != 0 {
            continue; // No workspace-wide reassignment for spatially constrained tags.
        }
        let (mut best_i, mut best, mut second) = (None, f32::MAX, f32::MAX);
        for (ci, sig) in sigs.iter().enumerate() {
            if used[ci] {
                continue;
            }
            let err = signature_l2(&tag.signature, sig);
            if err < best {
                (second, best, best_i) = (best, err, Some(ci));
            } else if err < second {
                second = err;
            }
        }
        let Some(ci) = best_i else { continue };
        let ambiguous = second < f32::MAX
            && second < (best * GLOBAL_AMBIGUITY_RATIO).max(best + GLOBAL_AMBIGUITY_MARGIN);
        if best <= GLOBAL_MAX_SIG_ERR && !ambiguous {
            used[ci] = true;
            out[ti] = (ci as i32, RelockState::Matched);
        }
    }
    out
}

/// C ABI for [`relock_tags`]: writes `out_cluster[n_tags]` and `out_state[n_tags]`. Returns 0, or -1.
///
/// # Safety
/// Pointers must hold the documented lengths (`clusters` may be null when `n_clusters == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_relock_tags(
    tags: *const TagObservation,
    n_tags: u32,
    clusters: *const ClusterObservation,
    n_clusters: u32,
    out_cluster: *mut i32,
    out_state: *mut u8,
) -> i32 {
    if (n_tags > 0 && (tags.is_null() || out_cluster.is_null() || out_state.is_null()))
        || (n_clusters > 0 && clusters.is_null())
    {
        return -1;
    }
    let tags = if n_tags == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(tags, n_tags as usize) }
    };
    let clusters = if n_clusters == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(clusters, n_clusters as usize) }
    };
    for (i, (ci, st)) in relock_tags(tags, clusters).into_iter().enumerate() {
        unsafe {
            *out_cluster.add(i) = ci;
            *out_state.add(i) = st as u8;
        }
    }
    0
}

/// C ABI for [`compute_visual_signature_with_contrast`]. `mean_rgb` may be null; `rgb_std` NaN = unknown.
///
/// # Safety
/// `centroid`, `half_extents` hold 3 values, `mean_rgb` 3 (or null), `out` 8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_visual_signature(
    centroid: *const f32,
    half_extents: *const f32,
    mean_rgb: *const f32,
    rgb_std: f32,
    out: *mut f32,
) -> i32 {
    if centroid.is_null() || half_extents.is_null() || out.is_null() {
        return -1;
    }
    let read3 = |p: *const f32| {
        let s = unsafe { std::slice::from_raw_parts(p, 3) };
        [s[0], s[1], s[2]]
    };
    let rgb = (!mean_rgb.is_null()).then(|| read3(mean_rgb));
    let std = (!rgb_std.is_nan()).then_some(rgb_std);
    let sig =
        compute_visual_signature_with_contrast(read3(centroid), read3(half_extents), rgb, std);
    unsafe { std::slice::from_raw_parts_mut(out, 8) }.copy_from_slice(&sig);
    0
}

#[cfg(test)]
mod relock_tests {
    use super::*;

    fn cluster(c: [f32; 3], he: [f32; 3]) -> ClusterObservation {
        ClusterObservation {
            centroid: c,
            half_extents: he,
            quat: [1.0, 0.0, 0.0, 0.0],
            mean_rgb: [0.0; 3],
            rgb_std: f32::NAN,
            has_rgb: 0,
        }
    }

    fn tag_from(c: &ClusterObservation, flags: u32) -> TagObservation {
        TagObservation {
            pos: c.centroid,
            half_extents: c.half_extents,
            quat: c.quat,
            signature: c.signature(),
            flags,
        }
    }

    #[test]
    fn crossing_twins_stay_unknown_until_separated() {
        let c = cluster([0.4, 0., 0.05], [0.03; 3]);
        let tag = tag_from(&c, 0);
        let left = cluster([0.36, 0., 0.05], [0.03; 3]);
        let right = cluster([0.44, 0., 0.05], [0.03; 3]);
        for pair in [[left, right], [right, left]] {
            assert_eq!(relock_tags(&[tag], &pair)[0].1, RelockState::Unmatched);
        }
        assert_eq!(relock_tags(&[tag], &[right])[0].1, RelockState::Matched);
    }

    #[test]
    fn local_relock_follows_a_small_move_and_rejects_size_change() {
        let before = cluster([0.4, 0.0, 0.05], [0.03, 0.03, 0.05]);
        let tag = tag_from(&before, 0);
        let moved = cluster([0.43, 0.01, 0.05], [0.03, 0.03, 0.05]);
        let grown = cluster([0.41, 0.0, 0.05], [0.09, 0.09, 0.05]);
        assert_eq!(
            relock_tags(&[tag], &[grown, moved]),
            vec![(1, RelockState::Matched)]
        );
        assert_eq!(
            relock_tags(&[tag], &[grown]),
            vec![(-1, RelockState::Unmatched)]
        );
    }

    #[test]
    fn uncertain_release_does_not_steal_a_distant_lookalike() {
        let target = cluster([0.4, 0.0, 0.05], [0.03, 0.03, 0.05]);
        let pending = tag_from(&target, TAG_RELEASE_PENDING);
        let distant = cluster([0.7, 0.0, 0.05], target.half_extents);
        assert_eq!(
            relock_tags(&[pending], &[distant]),
            vec![(-1, RelockState::Unmatched)]
        );
        assert_eq!(
            relock_tags(&[pending], &[distant, target]),
            vec![(1, RelockState::Matched)]
        );
    }

    #[test]
    fn merged_payload_does_not_hide_a_measured_support() {
        let base = cluster([0., 0., 0.02], [0.08, 0.08, 0.02]);
        let item = cluster([0., 0., 0.07], [0.03; 3]);
        let tags = [
            tag_from(&base, TAG_CONTAINER),
            tag_from(&item, TAG_RELEASE_PENDING),
        ];
        let merged = cluster([0., 0., 0.05], [0.08, 0.08, 0.05]);
        assert_eq!(
            relock_tags(&tags, &[merged]),
            vec![(0, RelockState::Support), (-1, RelockState::Merged)]
        );
        assert_eq!(
            relock_tags(&tags, &[merged, merged])[0].1,
            RelockState::Merged
        );
        let shifted = cluster([0.04, 0., 0.05], [0.08, 0.08, 0.05]);
        assert_eq!(relock_tags(&tags, &[shifted])[0].1, RelockState::Merged);
    }

    #[test]
    fn nested_supports_stay_merged_for_depth_resolution() {
        let base = cluster([0., 0., 0.02], [0.08, 0.08, 0.02]);
        let top = cluster([0., 0., 0.035], base.half_extents);
        let item = cluster([0., 0., 0.07], [0.03; 3]);
        let tags = [
            tag_from(&base, TAG_CONTAINER),
            tag_from(&top, TAG_CONTAINER),
            tag_from(&item, TAG_RELEASE_PENDING),
        ];
        let merged = cluster([0., 0., 0.05], [0.08, 0.08, 0.05]);
        assert_eq!(
            relock_tags(&tags, &[merged]),
            vec![(-1, RelockState::Merged); 3]
        );
    }

    #[test]
    fn held_tag_cannot_consume_a_fresh_detection() {
        let c = cluster([0.4, 0.0, 0.05], [0.03, 0.03, 0.05]);
        let tags = [tag_from(&c, TAG_HELD), tag_from(&c, 0)];
        assert_eq!(
            relock_tags(&tags, &[c]),
            vec![(-1, RelockState::Unmatched), (0, RelockState::Matched)]
        );
    }

    #[test]
    fn composite_cluster_marks_members_merged() {
        let bowl = tag_from(&cluster([0.40, 0.00, 0.05], [0.05, 0.05, 0.03]), 0);
        let drawer = tag_from(
            &cluster([0.41, 0.01, 0.06], [0.12, 0.15, 0.06]),
            TAG_CONTAINER,
        );
        let blob = cluster([0.405, 0.005, 0.06], [0.13, 0.16, 0.07]);
        assert_eq!(
            relock_tags(&[bowl, drawer], &[blob]),
            vec![(-1, RelockState::Merged); 2]
        );
    }

    #[test]
    fn global_reid_skips_containers_and_ambiguous_twins() {
        let can = tag_from(&cluster([0.0, 0.3, 0.05], [0.03, 0.03, 0.05]), 0);
        let far = cluster([0.5, -0.3, 0.05], [0.03, 0.03, 0.05]);
        assert_eq!(relock_tags(&[can], &[far]), vec![(0, RelockState::Matched)]);
        let container = TagObservation {
            flags: TAG_CONTAINER,
            ..can
        };
        assert_eq!(
            relock_tags(&[container], &[far]),
            vec![(-1, RelockState::Unmatched)]
        );
        let twin = cluster([0.5, 0.3, 0.05], [0.03, 0.03, 0.05]);
        assert_eq!(
            relock_tags(&[can], &[far, twin]),
            vec![(-1, RelockState::Unmatched)]
        );
    }
}
