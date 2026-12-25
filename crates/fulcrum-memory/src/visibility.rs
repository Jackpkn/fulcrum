//! Sparse multi-view occlusion shadow map: unobserved space behind scene obstacles is an obstacle.
//!
//! Each occupied foreground surface voxel in `SparseEsdf` extrudes a shadow ray away from every
//! calibrated depth camera that directly sees it, marching down to `table_z` or the monitored
//! workspace boundary. Any candidate shadow voxel that *another* live depth camera sees through
//! (its far side, padded by voxel quantization and 3-sigma depth noise, is strictly closer than
//! the measured depth across its projected pixel footprint) is carved known-free and remembered
//! for `tracking_max_age_ns`. Voxels currently occupied by the robot body itself are skipped, and
//! robot-body points were already masked out of `SparseEsdf`, so the arm never casts false
//! self-shadows and empty air outside camera frustums never becomes an artificial wall.
//!
//! Only the reachable 6-neighbor surface shell of uncarved shadow voxels is exported to the
//! collision verifier, keeping NEON distance sweeps fast while blocking blind motion into
//! occluded box backsides and uninspected shelf interiors.

use crate::esdf::SparseEsdf;
use crate::registry::rotate_vec_by_quat;
use fulcrum_simd::{CapsuleSetSoA, DepthCameraSpec, PointCloudSoA};
use fulcrum_types::{ObjectKey, ObjectSlot};
use std::collections::{HashMap, HashSet};

/// How long a view blocked by something in front keeps what was last seen there. A person may still
/// change it unseen, so this stays short and hidden objects keep an extra clearance voxel.
pub(crate) const HIDDEN_HORIZON_NS: u64 = 4_000_000_000;

/// Whether no camera can tell that `slot` has left: a depth reading behind its place proves the
/// place empty, a reading in front only means that something blocks the view.
pub(crate) fn may_be_hidden(
    slot: &ObjectSlot,
    frames: &[(Vec<f32>, DepthCameraSpec)],
    sigma_m: f32,
) -> bool {
    const PROBE_HALF_M: f32 = 0.002;
    let [hx, hy, _] = slot.half_extents;
    let probes = [
        [0.0, 0.0],
        [0.5 * hx, 0.0],
        [-0.5 * hx, 0.0],
        [0.0, 0.5 * hy],
        [0.0, -0.5 * hy],
    ];
    !probes.iter().any(|&[x, y]| {
        let off = rotate_vec_by_quat(slot.quat_world, [x, y, 0.0]);
        let p = [0, 1, 2].map(|k| slot.pos_world[k] + off[k]);
        frames.iter().any(|(depth, cam)| {
            camera_sees_through(
                p,
                depth,
                cam,
                PROBE_HALF_M,
                PROBE_HALF_M + 3.0 * sigma_m,
                None,
            )
        })
    })
}

pub struct VisibilityGrid {
    ws_min: [f32; 3],
    ws_max: [f32; 3],
    voxel: f32,
    horizon_ns: u64,
    /// The hand is looking on purpose: what it sees to be free is kept while it leaves to act there.
    pub inspecting: bool,
    known_free_until: HashMap<(i32, i32, i32), u64>,
    /// Occluded shadow cells storing `(center, sole_caster)`. `ObjectKey::EMPTY` means cast by
    /// unowned clutter/structure OR shadowed by multiple distinct casters (always strict).
    occluded: HashMap<(i32, i32, i32), ([f32; 3], ObjectKey)>,
    frontier: PointCloudSoA,
    frontier_casters: Vec<ObjectKey>,
}

impl VisibilityGrid {
    pub fn new(
        ws_min: [f32; 3],
        ws_max: [f32; 3],
        voxel_m: f32,
        horizon_ns: u64,
    ) -> Result<Self, String> {
        if !(voxel_m.is_finite() && voxel_m > 0.0) || (0..3).any(|k| ws_max[k] <= ws_min[k]) {
            return Err(
                "visibility grid needs a positive voxel size and a non-empty workspace box".into(),
            );
        }
        Ok(Self {
            ws_min,
            ws_max,
            voxel: voxel_m,
            horizon_ns,
            inspecting: false,
            known_free_until: HashMap::with_capacity(1024),
            occluded: HashMap::with_capacity(512),
            frontier: PointCloudSoA::with_capacity(512),
            frontier_casters: Vec::with_capacity(512),
        })
    }

    #[inline]
    fn in_workspace(&self, p: [f32; 3]) -> bool {
        p[0] >= self.ws_min[0]
            && p[0] <= self.ws_max[0]
            && p[1] >= self.ws_min[1]
            && p[1] <= self.ws_max[1]
            && p[2] >= self.ws_min[2]
            && p[2] <= self.ws_max[2]
    }

    /// Rebuild occluded shadow voxels behind `esdf` foreground surfaces and carve away any region
    /// seen through by at least one calibrated depth camera in `frames`.
    pub fn update_shadows(
        &mut self,
        esdf: &SparseEsdf,
        frames: &[(&[f32], DepthCameraSpec)],
        robot_caps: &CapsuleSetSoA,
        payload: Option<([f32; 3], f32)>,
        noise_sigma_m: f32,
        now_ns: u64,
    ) {
        self.occluded.clear();
        self.frontier.clear();
        self.frontier_casters.clear();
        if frames.is_empty() || esdf.occupied_count() == 0 {
            return;
        }
        if self.known_free_until.len() > 8192 {
            self.known_free_until
                .retain(|_, &mut until| until + HIDDEN_HORIZON_NS > now_ns);
        }

        let step = esdf.voxel_size_m().max(self.voxel);
        let half_diag = 0.5 * 3.0f32.sqrt() * step;
        let carve_pad = half_diag + 2.0 * noise_sigma_m;
        let surf_tol = half_diag + 3.0 * noise_sigma_m + step;
        let table_z = esdf.table_z().unwrap_or(self.ws_min[2]);
        // The layer touching the table is indistinguishable from the table even in full view, so
        // its shadow says nothing.
        let min_z = table_z + step;
        let table = esdf.table_z().map(|z| (z, 3.0 * noise_sigma_m));
        let keep_ns = if self.inspecting {
            self.horizon_ns.max(HIDDEN_HORIZON_NS)
        } else {
            self.horizon_ns
        };
        let until = now_ns.saturating_add(keep_ns);

        let mut free_this_tick: HashSet<(i32, i32, i32)> =
            HashSet::with_capacity(esdf.occupied_count() * 4);

        for (_, entry) in esdf.occupied_entries() {
            let p = entry.center;
            let caster = entry.owner;
            if p[2] < min_z || !self.in_workspace(p) {
                continue;
            }
            for &(depth_m, cam) in frames {
                if !surface_visible_to_camera(p, depth_m, &cam, surf_tol) {
                    continue;
                }
                let raw = [
                    p[0] - cam.cam_pos[0],
                    p[1] - cam.cam_pos[1],
                    p[2] - cam.cam_pos[2],
                ];
                let norm = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
                if norm <= 1e-4 {
                    continue;
                }
                let dir = [raw[0] / norm, raw[1] / norm, raw[2] / norm];

                let mut s = 1usize;
                loop {
                    let dist = s as f32 * step;
                    let q = [
                        p[0] + dist * dir[0],
                        p[1] + dist * dir[1],
                        p[2] + dist * dir[2],
                    ];
                    if q[2] < min_z || !self.in_workspace(q) {
                        break;
                    }
                    s += 1;

                    let cell = esdf.quantize(q);
                    if esdf.has_cell(cell) || free_this_tick.contains(&cell) {
                        continue;
                    }
                    // If already occluded, merge caster conservatively (distinct casters -> EMPTY/strict).
                    if let Some((_, existing_caster)) = self.occluded.get_mut(&cell) {
                        if *existing_caster != caster {
                            *existing_caster = ObjectKey::EMPTY;
                        }
                        continue;
                    }
                    let center = esdf.cell_center_of(cell);

                    if frames.iter().any(|&(d_other, c_other)| {
                        camera_sees_through(center, d_other, &c_other, half_diag, carve_pad, table)
                    }) {
                        self.known_free_until
                            .entry(cell)
                            .and_modify(|t| *t = (*t).max(until))
                            .or_insert(until);
                        free_this_tick.insert(cell);
                        continue;
                    }
                    // The robot blocking its own view is no evidence that free space filled up.
                    if self.known_free_until.get(&cell).is_some_and(|&t| {
                        t > now_ns
                            || t + HIDDEN_HORIZON_NS > now_ns
                                && frames.iter().any(|&(d, c)| {
                                    // A coarse pixel grid can clip the robot while the ray through
                                    // the cell itself still reaches what lies behind.
                                    reading_at(center, d, &c)
                                        .is_some_and(|(m, z)| m > z + carve_pad)
                                        || blocked_by_robot(
                                            center, d, &c, robot_caps, payload, surf_tol,
                                        )
                                })
                    }) {
                        free_this_tick.insert(cell);
                        continue;
                    }
                    if point_inside_robot(center, robot_caps, half_diag) {
                        free_this_tick.insert(cell);
                        continue;
                    }
                    self.occluded.insert(cell, (center, caster));
                }
            }
        }

        // Export only the reachable surface shell of the occluded volume.
        const NB6: [(i32, i32, i32); 6] = [
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ];
        for (&(cx, cy, cz), &(center, caster)) in &self.occluded {
            let on_shell = NB6.iter().any(|&(dx, dy, dz)| {
                let nb = (cx + dx, cy + dy, cz + dz);
                if self.occluded.contains_key(&nb) || esdf.has_cell(nb) {
                    return false;
                }
                esdf.cell_center_of(nb)[2] >= table_z + 0.25 * step
            });
            if on_shell {
                self.frontier.push(center);
                self.frontier_casters.push(caster);
            }
        }
    }

    pub fn frontier(&self) -> &PointCloudSoA {
        &self.frontier
    }

    /// Parallel array to `frontier()` giving the sole `ObjectKey` that cast each shadow voxel
    /// (`ObjectKey::EMPTY` for unowned clutter/structure or multi-caster shadows).
    pub fn frontier_casters(&self) -> &[ObjectKey] {
        &self.frontier_casters
    }

    pub fn occluded_count(&self) -> usize {
        self.occluded.len()
    }

    pub fn is_occluded(&self, p: [f32; 3], esdf: &SparseEsdf) -> bool {
        self.occluded.contains_key(&esdf.quantize(p))
    }
}

/// Project world point `p` into calibrated pinhole camera `cam`, matching `geometry_neon.c`.
#[inline]
fn project_point(p: [f32; 3], cam: &DepthCameraSpec) -> Option<(f32, f32, f32)> {
    let w = cam.width;
    let h = cam.height;
    if w <= 0 || h <= 0 || cam.fx <= 1e-6 || cam.fy <= 1e-6 {
        return None;
    }
    let d = [
        p[0] - cam.cam_pos[0],
        p[1] - cam.cam_pos[1],
        p[2] - cam.cam_pos[2],
    ];
    let r = cam.cam_rot;
    let xc = r[0] * d[0] + r[3] * d[1] + r[6] * d[2];
    let yc = r[1] * d[0] + r[4] * d[1] + r[7] * d[2];
    let zc = r[2] * d[0] + r[5] * d[1] + r[8] * d[2];
    let depth = cam.z_sign * zc;
    if !(depth.is_finite() && depth > 1e-4) {
        return None;
    }
    let y_sign = if cam.z_sign < 0.0 { -1.0 } else { 1.0 };
    let u = cam.cx + (xc / depth) * cam.fx;
    let v = cam.cy + y_sign * (yc / depth) * cam.fy;
    if u < 0.0 || v < 0.0 || u >= w as f32 || v >= h as f32 {
        return None;
    }
    Some((u, v, depth))
}

/// True when `cam` directly measures a surface at `p` (within `tol_m` of projected depth).
#[inline]
fn surface_visible_to_camera(
    p: [f32; 3],
    depth_m: &[f32],
    cam: &DepthCameraSpec,
    tol_m: f32,
) -> bool {
    let Some((u, v, depth)) = project_point(p, cam) else {
        return false;
    };
    let w = cam.width as usize;
    let h = cam.height as usize;
    if depth_m.len() < w * h {
        return false;
    }
    let u0 = (u.round() as usize).min(w - 1);
    let v0 = (v.round() as usize).min(h - 1);
    let m = depth_m[v0 * w + u0];
    m.is_finite() && m > 0.0 && (depth - m).abs() <= tol_m
}

/// True when every pixel in the projected footprint of voxel `p` measures a valid depth strictly
/// beyond `depth + pad`, proving `cam` sees empty air through `p`.
///
/// Just above the table no reading can be that much deeper. There a reading that lies on the `table`
/// `(height, tolerance)`, no nearer than the cell itself, is as good: its ray met nothing on the way.
fn camera_sees_through(
    p: [f32; 3],
    depth_m: &[f32],
    cam: &DepthCameraSpec,
    half_diag: f32,
    pad: f32,
    table: Option<(f32, f32)>,
) -> bool {
    let Some((u, v, depth)) = project_point(p, cam) else {
        return false;
    };
    if depth <= pad {
        return false;
    }
    let w = cam.width as usize;
    let h = cam.height as usize;
    if depth_m.len() < w * h {
        return false;
    }
    let ru = (half_diag / depth) * cam.fx;
    let rv = (half_diag / depth) * cam.fy;
    let u_lo = (u - ru).floor() as i64;
    let u_hi = (u + ru).floor() as i64;
    let v_lo = (v - rv).floor() as i64;
    let v_hi = (v + rv).floor() as i64;
    if u_lo < 0 || v_lo < 0 || u_hi >= w as i64 || v_hi >= h as i64 {
        return false;
    }
    for vv in v_lo..=v_hi {
        let row = vv as usize * w;
        for uu in u_lo..=u_hi {
            let m = depth_m[row + uu as usize];
            let on_table = || {
                m >= depth - half_diag
                    && table.is_some_and(|(z, tol)| (height_at(uu, vv, m, cam) - z).abs() <= tol)
            };
            if !(m.is_finite() && m > 0.0) || depth + pad >= m && !on_table() {
                return false;
            }
        }
    }
    true
}

/// World height of the surface that pixel `(u, v)` measures at depth `m`.
fn height_at(u: i64, v: i64, m: f32, cam: &DepthCameraSpec) -> f32 {
    let y_sign = if cam.z_sign < 0.0 { -1.0 } else { 1.0 };
    let xc = (u as f32 - cam.cx) / cam.fx * m;
    let yc = y_sign * (v as f32 - cam.cy) / cam.fy * m;
    let r = cam.cam_rot;
    cam.cam_pos[2] + r[6] * xc + r[7] * yc + r[8] * cam.z_sign * m
}

/// Valid depth measured on the ray through `p`, and the depth of `p` itself.
fn reading_at(p: [f32; 3], depth_m: &[f32], cam: &DepthCameraSpec) -> Option<(f32, f32)> {
    let (u, v, depth) = project_point(p, cam)?;
    let (w, h) = (cam.width as usize, cam.height as usize);
    let m = *depth_m.get((v as usize).min(h - 1) * w + (u as usize).min(w - 1))?;
    (m.is_finite() && m > 0.0).then_some((m, depth))
}

/// True when `cam` would see `p` but measures the robot, or the `(centre, radius)` payload, in front.
fn blocked_by_robot(
    p: [f32; 3],
    depth_m: &[f32],
    cam: &DepthCameraSpec,
    robot_caps: &CapsuleSetSoA,
    payload: Option<([f32; 3], f32)>,
    tol_m: f32,
) -> bool {
    let Some((m, depth)) = reading_at(p, depth_m, cam).filter(|(m, z)| m + tol_m < *z) else {
        return false;
    };
    let hit = [0, 1, 2].map(|k| cam.cam_pos[k] + (p[k] - cam.cam_pos[k]) * m / depth);
    point_inside_robot(hit, robot_caps, tol_m)
        || payload.is_some_and(|(c, r)| point_segment_dist(hit, c, c) <= r + tol_m)
}

fn point_inside_robot(p: [f32; 3], caps: &CapsuleSetSoA, half_diag: f32) -> bool {
    for c in 0..caps.len() {
        let a = [caps.ax[c], caps.ay[c], caps.az[c]];
        let b = [caps.bx[c], caps.by[c], caps.bz[c]];
        if point_segment_dist(p, a, b) <= caps.rad[c] + half_diag {
            return true;
        }
    }
    false
}

fn point_segment_dist(p: [f32; 3], a: [f32; 3], b: [f32; 3]) -> f32 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let t = if ab2 > f32::EPSILON {
        ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let d = [ap[0] - t * ab[0], ap[1] - t * ab[1], ap[2] - t * ab[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use fulcrum_types::SpatialConfig;

    fn overhead_cam(w: i32, h: i32, height_m: f32) -> DepthCameraSpec {
        // OpenCV convention looking straight down (-Z world = +Z cam).
        DepthCameraSpec {
            width: w,
            height: h,
            stride_px: 1,
            fx: 120.0,
            fy: 120.0,
            cx: w as f32 * 0.5,
            cy: h as f32 * 0.5,
            z_sign: 1.0,
            cam_rot: [1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0],
            cam_pos: [0.0, 0.0, height_m],
        }
    }

    fn front_cam(w: i32, h: i32, x_pos: f32, z_pos: f32) -> DepthCameraSpec {
        // OpenCV camera at (x_pos, 0, z_pos) looking horizontally along -X:
        // cam +Z = world -X, cam +X = world +Y, cam +Y = world -Z.
        DepthCameraSpec {
            width: w,
            height: h,
            stride_px: 1,
            fx: 120.0,
            fy: 120.0,
            cx: w as f32 * 0.5,
            cy: h as f32 * 0.5,
            z_sign: 1.0,
            cam_rot: [0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0],
            cam_pos: [x_pos, 0.0, z_pos],
        }
    }

    #[test]
    fn shelf_interior_stays_occluded_from_overhead_and_carves_free_from_front_cam() {
        let cfg = SpatialConfig::derive_from_sensor(0.005, 0.001, 0.002, 0.024, 1_000).unwrap();
        let mut esdf = SparseEsdf::new(&cfg);
        esdf.set_table_z(0.0);

        // Horizontal shelf roof at z = 0.20 m over x in [-0.08, 0.08], y in [-0.08, 0.08].
        let mut cloud = PointCloudSoA::with_capacity(512);
        let mut x = -0.08f32;
        while x <= 0.081 {
            let mut y = -0.08f32;
            while y <= 0.081 {
                cloud.push([x, y, 0.20]);
                y += 0.01;
            }
            x += 0.01;
        }
        esdf.update_from_cloud(&cloud, &[], 0);

        let (w, h) = (96, 96);
        let cam_top = overhead_cam(w, h, 1.0);
        let mut depth_top = vec![1.0f32; (w * h) as usize];
        for v in 0..h {
            for u in 0..w {
                let wx = (u as f32 - cam_top.cx) / cam_top.fx * 0.8;
                let wy = -(v as f32 - cam_top.cy) / cam_top.fy * 0.8;
                if wx.abs() <= 0.085 && wy.abs() <= 0.085 {
                    depth_top[(v * w + u) as usize] = 0.80;
                }
            }
        }

        let mut vis = VisibilityGrid::new(
            [-0.25, -0.25, 0.0],
            [0.25, 0.25, 0.35],
            cfg.voxel_size_m,
            1_000,
        )
        .unwrap();
        let no_robot = CapsuleSetSoA::default();

        // Overhead view alone: interior under shelf at (0, 0, 0.08) MUST be occluded, open air beside shelf MUST NOT.
        vis.update_shadows(
            &esdf,
            &[(&depth_top, cam_top)],
            &no_robot,
            None,
            cfg.tracking_sigma_m,
            10,
        );
        assert!(
            vis.is_occluded([0.0, 0.0, 0.08], &esdf),
            "shelf interior must be occluded from overhead view alone"
        );
        assert!(
            !vis.is_occluded([0.18, 0.18, 0.08], &esdf),
            "open air outside shelf must not be occluded"
        );
        assert!(
            !vis.frontier().is_empty(),
            "occluded shelf interior must emit a reachable frontier"
        );

        // Front camera peering straight into the open shelf cavity (back wall far away at d = 1.5 m) carves it free!
        let cam_front = front_cam(w, h, 0.60, 0.08);
        let depth_front = vec![1.5f32; (w * h) as usize];
        vis.update_shadows(
            &esdf,
            &[(&depth_top, cam_top), (&depth_front, cam_front)],
            &no_robot,
            None,
            cfg.tracking_sigma_m,
            20,
        );
        assert!(
            !vis.is_occluded([0.0, 0.0, 0.08], &esdf),
            "front camera seeing through shelf must carve it free"
        );

        // After horizon expiry, removing front_cam makes the unseen interior occluded again; invalid NaN depth never carves.
        let depth_nan = vec![f32::NAN; (w * h) as usize];
        vis.update_shadows(
            &esdf,
            &[(&depth_top, cam_top), (&depth_nan, cam_front)],
            &no_robot,
            None,
            cfg.tracking_sigma_m,
            2_000,
        );
        assert!(
            vis.is_occluded([0.0, 0.0, 0.08], &esdf),
            "expired free-space memory + invalid depth must restore occlusion"
        );
    }

    /// Block on the table under an overhead camera; `depth_at` replaces the reading over the block.
    fn hidden_after_reading(depth_at: f32) -> bool {
        let slot = ObjectSlot {
            pos_world: [0.0, 0.0, 0.03],
            quat_world: [1.0, 0.0, 0.0, 0.0],
            half_extents: [0.03, 0.03, 0.03],
            ..Default::default()
        };
        let frame = (vec![depth_at; 96 * 96], overhead_cam(96, 96, 1.0));
        may_be_hidden(&slot, &[frame], 0.002)
    }

    #[test]
    fn only_a_reading_behind_the_object_proves_it_left() {
        assert!(hidden_after_reading(0.60), "an arm in front hides it");
        assert!(
            !hidden_after_reading(1.00),
            "the bare table shows it is gone"
        );
    }

    #[test]
    fn free_space_is_remembered_only_behind_the_robot_and_only_for_a_while() {
        let cfg = SpatialConfig::derive_from_sensor(0.005, 0.001, 0.002, 0.024, 1_000).unwrap();
        let mut esdf = SparseEsdf::new(&cfg);
        esdf.set_table_z(0.0);
        let mut cloud = PointCloudSoA::with_capacity(16);
        cloud.push([0.0, 0.0, 0.10]);
        esdf.update_from_cloud(&cloud, &[], 0);
        let (w, h) = (96, 96);
        let top = overhead_cam(w, h, 1.0);
        let seen = vec![0.90f32; (w * h) as usize];
        let side = front_cam(w, h, 0.60, 0.08);
        let open = vec![1.5f32; (w * h) as usize];
        let arm_in_front = vec![0.30f32; (w * h) as usize];
        let mut arm = CapsuleSetSoA::default();
        arm.push_tagged([0.30, -0.5, 0.08], [0.30, 0.5, 0.08], 0.05, 1, false);
        let below = [0.0, 0.0, 0.06];
        let hidden_at =
            |vis: &mut VisibilityGrid, side_depth: &[f32], robot: &CapsuleSetSoA, now| {
                vis.update_shadows(
                    &esdf,
                    &[(&seen, top), (side_depth, side)],
                    robot,
                    None,
                    0.002,
                    now,
                );
                vis.is_occluded(below, &esdf)
            };
        let grid = || {
            let (lo, hi) = ([-0.25, -0.25, 0.0], [0.25, 0.25, 0.35]);
            VisibilityGrid::new(lo, hi, cfg.voxel_size_m, 1_000).unwrap()
        };
        let none = CapsuleSetSoA::default();
        let mut vis = grid();
        assert!(!hidden_at(&mut vis, &open, &none, 0));
        let later = 1_000_000_000;
        assert!(!hidden_at(&mut vis, &arm_in_front, &arm, later), "own arm");
        assert!(
            hidden_at(&mut vis, &arm_in_front, &none, later),
            "a stranger"
        );
        assert!(
            hidden_at(&mut vis, &arm_in_front, &arm, 5 * later),
            "too old"
        );

        let mut vis = grid();
        vis.inspecting = true;
        assert!(!hidden_at(&mut vis, &open, &none, 0));
        vis.inspecting = false;
        assert!(
            !hidden_at(&mut vis, &arm_in_front, &none, later),
            "looked at on purpose"
        );
        assert!(
            hidden_at(&mut vis, &arm_in_front, &none, 5 * later),
            "an old look proves nothing"
        );
    }

    /// Depth of a table at z = 0 with a 3 cm wide block of height `tall` at `x`, seen from 45 degrees.
    fn table_view(x: f32, tall: f32) -> (Vec<f32>, DepthCameraSpec) {
        let r = std::f32::consts::FRAC_1_SQRT_2;
        let cam = DepthCameraSpec {
            cam_rot: [0.0, r, -r, 1.0, 0.0, 0.0, 0.0, -r, -r],
            cam_pos: [0.6, 0.0, 0.6],
            ..overhead_cam(96, 96, 1.0)
        };
        let mut depth = vec![0.0f32; 96 * 96];
        for v in 0..96 {
            for u in 0..96 {
                let c = [(u as f32 - cam.cx) / cam.fx, (v as f32 - cam.cy) / cam.fy];
                let ray = [0, 1, 2].map(|k| {
                    cam.cam_rot[3 * k] * c[0]
                        + cam.cam_rot[3 * k + 1] * c[1]
                        + cam.cam_rot[3 * k + 2]
                });
                let mut d = -cam.cam_pos[2] / ray[2];
                let (lo, hi) = ([x - 0.015, -0.015, 0.0], [x + 0.015, 0.015, tall]);
                let (mut near, mut far) = (0.0f32, f32::INFINITY);
                for k in 0..3 {
                    let (a, b) = (
                        (lo[k] - cam.cam_pos[k]) / ray[k],
                        (hi[k] - cam.cam_pos[k]) / ray[k],
                    );
                    near = near.max(a.min(b));
                    far = far.min(a.max(b));
                }
                if tall > 0.0 && near < far {
                    d = d.min(near);
                }
                depth[(v * 96 + u) as usize] = d;
            }
        }
        (depth, cam)
    }

    #[test]
    fn a_reading_on_the_table_shows_the_lowest_layer_is_empty() {
        const PAD: f32 = 0.018; // deeper than the table lies behind the lowest layer
        let low = [0.0, 0.0, 0.012];
        let free = |x: f32, tall: f32| {
            let (depth, cam) = table_view(x, tall);
            camera_sees_through(low, &depth, &cam, 0.007, PAD, Some((0.0, 0.006)))
        };
        assert!(free(0.0, 0.0), "bare table");
        for tall in [0.009, 0.012, 0.03] {
            assert!(!free(0.0, tall), "a {tall} m tall thing lies there");
        }
        assert!(!free(0.03, 0.05), "something in front hides it");
        let (depth, cam) = table_view(0.0, 0.0);
        assert!(!camera_sees_through(low, &depth, &cam, 0.007, PAD, None));
    }
}
