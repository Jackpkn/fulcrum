//! Tier 2 Spatial Occupancy & Distance Memory: parameterized Sparse Voxel ESDF.
//!
//! Voxel pitch and truncation distance come strictly from `SpatialConfig` (zero hardcoded sizes).
//! Supports fast counterfactual masking (`build_obstacle_cloud_excluding`) for target grasping
//! and sub-millisecond blocker attribution.

use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{ObjectKey, ObjectSlot, SpatialConfig};
use std::collections::HashMap;

/// Lowest sliding or rolling resistance assumed for an object nobody is holding.
const MIN_FRICTION: f32 = 0.05;
const GRAVITY: f32 = 9.81;

#[derive(Clone, Copy, Debug)]
pub struct VoxelEntry {
    pub center: [f32; 3],
    pub owner: ObjectKey,
    pub last_updated_ns: u64,
}

/// Dynamic sparse voxel occupancy & signed distance field parameterized by `SpatialConfig`.
pub struct SparseEsdf {
    voxel_size: f32,
    inv_voxel: f32,
    trunc_dist: f32,
    /// Distance outside a tracked OBB within which a measured point is still attributed to that
    /// object: voxel quantization plus the 3-sigma measurement noise.
    ownership_pad: f32,
    /// The highest that noise lifts a measured point (m).
    noise_m: f32,
    occupied: HashMap<(i32, i32, i32), VoxelEntry>,
    /// Whether the points in a voxel all lie so near its floor that noise may have lifted them there.
    barely: HashMap<(i32, i32, i32), bool>,
    table_z: Option<f32>,
}

impl SparseEsdf {
    pub fn new(cfg: &SpatialConfig) -> Self {
        let voxel_size = cfg.voxel_size_m.max(1e-4);
        Self {
            voxel_size,
            inv_voxel: 1.0 / voxel_size,
            trunc_dist: voxel_size * (cfg.esdf_truncation_cells.max(1) as f32),
            ownership_pad: 0.5 * 3.0f32.sqrt() * voxel_size + 3.0 * cfg.tracking_sigma_m,
            noise_m: (3.0 * cfg.tracking_sigma_m).min(0.5 * voxel_size),
            occupied: HashMap::with_capacity(4096),
            barely: HashMap::with_capacity(4096),
            table_z: None,
        }
    }

    #[inline]
    pub fn voxel_size_m(&self) -> f32 {
        self.voxel_size
    }

    #[inline]
    pub fn table_z(&self) -> Option<f32> {
        self.table_z
    }

    pub fn set_table_z(&mut self, z: f32) {
        self.table_z = Some(z);
    }

    #[inline]
    pub fn quantize(&self, p: [f32; 3]) -> (i32, i32, i32) {
        (
            (p[0] * self.inv_voxel).floor() as i32,
            (p[1] * self.inv_voxel).floor() as i32,
            (p[2] * self.inv_voxel).floor() as i32,
        )
    }

    #[inline]
    fn cell_center(&self, c: (i32, i32, i32)) -> [f32; 3] {
        [
            (c.0 as f32 + 0.5) * self.voxel_size,
            (c.1 as f32 + 0.5) * self.voxel_size,
            (c.2 as f32 + 0.5) * self.voxel_size,
        ]
    }

    #[inline]
    pub fn cell_center_of(&self, c: (i32, i32, i32)) -> [f32; 3] {
        self.cell_center(c)
    }

    #[inline]
    pub fn has_cell(&self, c: (i32, i32, i32)) -> bool {
        self.occupied.contains_key(&c)
    }

    pub fn occupied_entries(&self) -> impl Iterator<Item = ((i32, i32, i32), &VoxelEntry)> {
        self.occupied.iter().map(|(&k, v)| (k, v))
    }

    pub fn clear(&mut self) {
        self.occupied.clear();
    }

    /// Rebuild sparse occupied voxels from a live 3D point cloud, tagging each voxel with its
    /// owning `ObjectSlot` (if it lies inside an active object OBB) or `ObjectKey::EMPTY` (scene clutter).
    pub fn update_from_cloud(&mut self, cloud: &PointCloudSoA, slots: &[ObjectSlot], now_ns: u64) {
        self.occupied.clear();
        self.barely.clear();
        for i in 0..cloud.len() {
            let p = [cloud.x[i], cloud.y[i], cloud.z[i]];
            if let Some(tz) = self.table_z {
                if p[2] < tz + 0.25 * self.voxel_size {
                    continue;
                }
            }
            let cell = self.quantize(p);
            let pad = self.ownership_pad;
            let center = self.cell_center(cell);
            let is_low = p[2] - (center[2] - 0.5 * self.voxel_size) <= self.noise_m;
            *self.barely.entry(cell).or_insert(true) &= is_low;
            self.occupied.entry(cell).or_insert_with(|| {
                let owner = find_owning_slot(p, slots, pad);
                VoxelEntry {
                    center,
                    owner,
                    last_updated_ns: now_ns,
                }
            });
        }
        self.drop_noise();
    }

    /// A flat top just below the border of two layers of voxels is lifted over it here and there by noise, and each
    /// such point stood for a lump as high as a voxel. Voxels that only noise reaches from a surface in the layer
    /// below are left out: the distance kept from that surface allows for the noise already.
    fn drop_noise(&mut self) {
        let is_surface = |cell: &(i32, i32, i32), owner: ObjectKey| {
            let entry = self.occupied.get(cell);
            entry.is_some_and(|e| e.owner == owner) && self.barely.get(cell) == Some(&false)
        };
        let is_noise = |&(x, y, z): &(i32, i32, i32)| {
            let owner = self.occupied[&(x, y, z)].owner;
            (-1..=1).any(|i| (-1..=1).any(|j| is_surface(&(x + i, y + j, z - 1), owner)))
        };
        let low = self.barely.iter().filter(|(_, low)| **low);
        let noise: Vec<_> = low.map(|(c, _)| *c).filter(is_noise).collect();
        for cell in noise {
            self.occupied.remove(&cell);
        }
    }

    /// Populate solid surface voxels for an explicit tracked object OBB (useful for occluded objects
    /// that must remain protected in ESDF memory even while temporarily behind another object).
    pub fn stamp_object_obb(&mut self, slot: &ObjectSlot, now_ns: u64) {
        let step = self.voxel_size;
        let hx = slot.half_extents[0];
        let hy = slot.half_extents[1];
        let hz = slot.half_extents[2];
        let nx = ((2.0 * hx / step).ceil() as i32).max(1);
        let ny = ((2.0 * hy / step).ceil() as i32).max(1);
        let nz = ((2.0 * hz / step).ceil() as i32).max(1);

        for ix in 0..=nx {
            let lx = -hx + (2.0 * hx) * (ix as f32 / nx as f32);
            for iy in 0..=ny {
                let ly = -hy + (2.0 * hy) * (iy as f32 / ny as f32);
                for iz in 0..=nz {
                    let lz = -hz + (2.0 * hz) * (iz as f32 / nz as f32);
                    // Only stamp outer shell for speed when interior is large
                    if ix > 0 && ix < nx && iy > 0 && iy < ny && iz > 0 && iz < nz {
                        continue;
                    }
                    let offset = crate::registry::rotate_vec_by_quat(slot.quat_world, [lx, ly, lz]);
                    let pw = [
                        slot.pos_world[0] + offset[0],
                        slot.pos_world[1] + offset[1],
                        slot.pos_world[2] + offset[2],
                    ];
                    let cell = self.quantize(pw);
                    self.occupied.insert(
                        cell,
                        VoxelEntry {
                            center: self.cell_center(cell),
                            owner: slot.key,
                            last_updated_ns: now_ns,
                        },
                    );
                }
            }
        }
    }

    /// Export obstacle voxel centers as an SoA cloud suitable for NEON SIMD capsule sweeps,
    /// masking out any `excluded` object keys (e.g. target being grasped or hypothetical blocker).
    pub fn obstacle_cloud_excluding(&self, excluded: &[ObjectKey], out: &mut PointCloudSoA) {
        out.clear();
        for entry in self.occupied.values() {
            if !entry.owner.is_empty() && excluded.contains(&entry.owner) {
                continue;
            }
            out.push(entry.center);
        }
    }

    /// Partition obstacle voxel centers into a `strict` cloud (must be cleared by every robot
    /// capsule) and a `contact` cloud (objects the end-effector contact geometry may touch),
    /// dropping `ignore`d owners entirely (attached payload or counterfactual hypotheses).
    pub fn partition_obstacles(
        &self,
        ignore: &[ObjectKey],
        contact: &[ObjectKey],
        strict_out: &mut PointCloudSoA,
        contact_out: &mut PointCloudSoA,
    ) {
        strict_out.clear();
        contact_out.clear();
        for entry in self.occupied.values() {
            if entry.owner.is_empty() {
                strict_out.push(entry.center);
            } else if ignore.contains(&entry.owner) {
                continue;
            } else if contact.contains(&entry.owner) {
                contact_out.push(entry.center);
            } else {
                strict_out.push(entry.center);
            }
        }
    }

    /// Attribute unowned (clutter) voxels lying inside the capsule `a-b` of radius `radius_m`
    /// (plus the ownership pad) to `owner`. Called at grasp time with the attached payload volume:
    /// unowned measurements inside the payload are the payload itself (partial-view OBB misfit).
    /// Voxels owned by other tracked objects are never reassigned.
    pub fn claim_unowned_within_capsule(
        &mut self,
        a: [f32; 3],
        b: [f32; 3],
        radius_m: f32,
        owner: ObjectKey,
    ) -> usize {
        let r = radius_m + self.ownership_pad;
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        let mut n = 0;
        for e in self.occupied.values_mut() {
            if !e.owner.is_empty() {
                continue;
            }
            let ap = [e.center[0] - a[0], e.center[1] - a[1], e.center[2] - a[2]];
            let t = if ab2 > f32::EPSILON {
                ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let d = [ap[0] - t * ab[0], ap[1] - t * ab[1], ap[2] - t * ab[2]];
            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= r * r {
                e.owner = owner;
                n += 1;
            }
        }
        n
    }

    /// Tracked object that a measured or inferred point at `p` belongs to (`EMPTY` if none).
    pub fn owner_of(&self, p: [f32; 3], slots: &[ObjectSlot]) -> ObjectKey {
        find_owning_slot(p, slots, self.ownership_pad)
    }

    /// Worst-case distance between a voxel center and the true surface point it represents.
    #[inline]
    pub fn quantization_error_m(&self) -> f32 {
        0.5 * 3.0f32.sqrt() * self.voxel_size
    }

    /// Extra clearance margin (m) derived from an object's live tracking uncertainty:
    ///   - kinematic drift `|v| * dt_stale` since the last direct observation, up to where friction
    ///     stops the object,
    ///   - 3-sigma measurement inflation `3 * sigma * (1/conf - 1)` when `confidence < 1`,
    ///   - one voxel of occlusion uncertainty while `Occluded` or `MovedUnconfirmed`.
    /// Returns `0.0` for a fresh, stationary, high-confidence visible object.
    pub fn object_uncertainty_margin_m(slot: &ObjectSlot, now_ns: u64, cfg: &SpatialConfig) -> f32 {
        let dt_s = now_ns.saturating_sub(slot.last_seen_ns) as f32 * 1e-9;
        let speed = (slot.vel_world[0] * slot.vel_world[0]
            + slot.vel_world[1] * slot.vel_world[1]
            + slot.vel_world[2] * slot.vel_world[2])
            .sqrt();
        // Friction stops a free object after `v^2 / (2 mu g)`, however long it stays hidden.
        let drift = (speed * dt_s).min(speed * speed / (2.0 * MIN_FRICTION * GRAVITY));
        let conf = slot.confidence.clamp(0.1, 1.0);
        let sigma_extra = 3.0 * cfg.tracking_sigma_m * (1.0 / conf - 1.0);
        let occ_extra = if slot.visibility == fulcrum_types::VisibilityState::Occluded as u8
            || slot.visibility == fulcrum_types::VisibilityState::MovedUnconfirmed as u8
        {
            cfg.voxel_size_m
        } else {
            0.0
        };
        drift + sigma_extra + occ_extra
    }

    /// Query `(distance_m, unit_gradient_away)` at a single 3D point against non-excluded voxels
    /// plus the table plane (if calibrated).
    pub fn query_distance_and_gradient(
        &self,
        p: [f32; 3],
        excluded: &[ObjectKey],
    ) -> (f32, [f32; 3]) {
        let mut best_d = self.trunc_dist;
        let mut best_g = [0.0f32, 0.0, 1.0];

        if let Some(tz) = self.table_z {
            let dz = p[2] - tz;
            if dz < best_d {
                best_d = dz;
                best_g = [0.0, 0.0, 1.0];
            }
        }

        let r_cells = (self.trunc_dist * self.inv_voxel).ceil() as i32;
        let (cx, cy, cz) = self.quantize(p);
        for dx in -r_cells..=r_cells {
            for dy in -r_cells..=r_cells {
                for dz in -r_cells..=r_cells {
                    if let Some(entry) = self.occupied.get(&(cx + dx, cy + dy, cz + dz)) {
                        if !entry.owner.is_empty() && excluded.contains(&entry.owner) {
                            continue;
                        }
                        let vx = p[0] - entry.center[0];
                        let vy = p[1] - entry.center[1];
                        let vz = p[2] - entry.center[2];
                        let d = (vx * vx + vy * vy + vz * vz).sqrt() - 0.5 * self.voxel_size;
                        if d < best_d {
                            best_d = d;
                            let norm = (vx * vx + vy * vy + vz * vz).sqrt();
                            if norm > 1e-6 {
                                best_g = [vx / norm, vy / norm, vz / norm];
                            }
                        }
                    }
                }
            }
        }
        (best_d, best_g)
    }

    #[inline]
    pub fn occupied_count(&self) -> usize {
        self.occupied.len()
    }
}

fn find_owning_slot(p: [f32; 3], slots: &[ObjectSlot], pad: f32) -> ObjectKey {
    let mut best_key = ObjectKey::EMPTY;
    let mut best_d2 = f32::MAX;
    for slot in slots {
        if !slot.is_active() {
            continue;
        }
        let slot_pad = if slot.visibility == fulcrum_types::VisibilityState::HeldByGripper as u8 {
            pad * 2.5
        } else {
            pad
        };
        let rows = crate::registry::quat_to_world_to_local_rows(slot.quat_world);
        let dx = p[0] - slot.pos_world[0];
        let dy = p[1] - slot.pos_world[1];
        let dz = p[2] - slot.pos_world[2];
        let lx = rows[0] * dx + rows[1] * dy + rows[2] * dz;
        let ly = rows[3] * dx + rows[4] * dy + rows[5] * dz;
        let lz = rows[6] * dx + rows[7] * dy + rows[8] * dz;
        if lx.abs() <= slot.half_extents[0] + slot_pad
            && ly.abs() <= slot.half_extents[1] + slot_pad
            && lz.abs() <= slot.half_extents[2] + slot_pad
        {
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best_d2 {
                best_d2 = d2;
                best_key = slot.key;
            }
        }
    }
    best_key
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map_of(points: impl IntoIterator<Item = [f32; 3]>) -> SparseEsdf {
        let cfg = SpatialConfig::derive_from_sensor(0.004, 0.001, 0.002, 0.024, 1).unwrap();
        let mut map = SparseEsdf::new(&cfg);
        map.set_table_z(0.0);
        let mut cloud = PointCloudSoA::default();
        points.into_iter().for_each(|p| cloud.push(p));
        map.update_from_cloud(&cloud, &[], 0);
        map
    }

    /// A belt 6 mm high, seen with noise: every seventh point lies `high` above the table.
    fn belt(high: f32) -> impl Iterator<Item = [f32; 3]> {
        (0..900).map(move |i| {
            let z = if i % 7 == 0 { high } else { 0.006 };
            [0.5 + 0.004 * (i % 30) as f32, 0.004 * (i / 30) as f32, z]
        })
    }

    fn highest(map: &SparseEsdf) -> f32 {
        let tops = map.occupied_entries().map(|(_, e)| e.center[2]);
        tops.fold(0.0, f32::max)
    }

    /// Each noisy point of a belt stood for a lump of 8 mm, and no hand went down to a block on it.
    #[test]
    fn noise_makes_no_lumps_on_a_belt() {
        assert!(highest(&map_of(belt(0.0085))) < 0.008);
    }

    #[test]
    fn a_low_thing_on_a_belt_is_kept() {
        assert!(highest(&map_of(belt(0.0125))) > 0.008);
    }

    #[test]
    fn a_surface_just_above_a_border_is_kept() {
        let flat = belt(0.0085).map(|[x, y, _]| [x, y, 0.0085]);
        assert!(highest(&map_of(flat)) > 0.008);
    }
}
