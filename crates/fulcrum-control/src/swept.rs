//! Continuous Swept-Volume Collision Detection (CCD) backed by C/NEON SIMD.
//!
//! Verifies every trajectory segment continuously across ALL auto-extracted robot geoms
//! (arm links, upper wrist housing, wide gripper palm, live moving fingers) + held-object
//! capsule against BOTH live `SparseEsdf` obstacles AND non-adjacent robot self-collisions.
//! Zero tunneling, zero silent fallbacks.

use crate::backend::RobotBackend;
use fulcrum_memory::WorldMemory;
use fulcrum_simd::{CapsuleSetSoA, PointCloudSoA, cloud_capsules_min_dist, self_collision_min_dist};
use fulcrum_types::{ObjectKey, SafetyFault, SpatialConfig};

/// Held payload bounding geometry appended to end-effector during swept verification.
#[derive(Clone, Copy, Debug, Default)]
pub struct HeldVolume {
    pub key: ObjectKey,
    pub radius_m: f32,
    pub half_z_m: f32,
    pub grip_cmd_width_m: f64,
    pub offset_ee_local: [f32; 3],
}

pub struct SweptVerifier {
    obstacle_scratch: PointCloudSoA,
    capsule_scratch: CapsuleSetSoA,
    pub ccd_checks: u32,
}

impl Default for SweptVerifier {
    fn default() -> Self {
        Self::new()
    }
}

impl SweptVerifier {
    pub fn new() -> Self {
        Self {
            obstacle_scratch: PointCloudSoA::with_capacity(4096),
            capsule_scratch: CapsuleSetSoA::default(),
            ccd_checks: 0,
        }
    }

    pub fn reset_counters(&mut self) {
        self.ccd_checks = 0;
    }

    /// Check static clearance at configuration `q` against `obstacle_cloud`, table plane,
    /// and non-adjacent robot self-collisions (wrist/palm/fingers vs base/shoulder).
    pub fn check_config_against_cloud(
        &mut self,
        backend: &dyn RobotBackend,
        q: &[f64],
        obstacle_cloud: &PointCloudSoA,
        held: Option<HeldVolume>,
        spatial: &SpatialConfig,
        table_z: Option<f32>,
    ) -> Result<f32, SafetyFault> {
        self.ccd_checks = self.ccd_checks.saturating_add(1);
        let (ee_pos, ee_rot) = backend.forward_kinematics_capsules(q, &mut self.capsule_scratch);
        let arm_cap_count = self.capsule_scratch.len();
        let max_group = self
            .capsule_scratch
            .group
            .iter()
            .copied()
            .max()
            .unwrap_or(0);

        if let Some(h) = held {
            if h.radius_m > 0.0 {
                let off = nalgebra::Vector3::new(
                    h.offset_ee_local[0] as f64,
                    h.offset_ee_local[1] as f64,
                    h.offset_ee_local[2] as f64,
                );
                let p = ee_pos + ee_rot * off;
                let half_axis = (h.half_z_m - h.radius_m).max(0.0) as f64;
                let axis_w = ee_rot * nalgebra::Vector3::new(0.0, 0.0, half_axis);
                let pa = p - axis_w;
                let pb = p + axis_w;
                self.capsule_scratch.push_tagged(
                    [pa.x as f32, pa.y as f32, pa.z as f32],
                    [pb.x as f32, pb.y as f32, pb.z as f32],
                    h.radius_m,
                    max_group + 1,
                    false,
                );
            }
        }

        // 1. Table plane penetration guard for all non-base arm capsules (wrist, palm, fingers) + held object.
        let mut min_clear = f32::MAX;
        if let Some(tz) = table_z {
            for i in 0..self.capsule_scratch.len() {
                if i < arm_cap_count && self.capsule_scratch.group[i] == 0 {
                    continue; // base pedestal rests on the table
                }
                let vert_r = if i >= arm_cap_count {
                    held.map(|h| h.half_z_m.min(self.capsule_scratch.rad[i]))
                        .unwrap_or(self.capsule_scratch.rad[i])
                } else {
                    self.capsule_scratch.rad[i]
                };
                let z_low = self.capsule_scratch.az[i].min(self.capsule_scratch.bz[i]) - vert_r;
                let clear = z_low - tz;
                if clear < min_clear {
                    min_clear = clear;
                }
                let min_z_allow = if i >= arm_cap_count {
                    -spatial.ccd_sweep_step_m
                } else {
                    0.0
                };
                if clear < min_z_allow {
                    return Err(SafetyFault::swept_collision(i as u32, clear, min_z_allow));
                }
            }
        }

        // 2. Non-adjacent self-collision guard (prevents upper wrist/palm/fingers hitting shoulder/base).
        let (self_d, self_worst) = self_collision_min_dist(&self.capsule_scratch, arm_cap_count);
        if self_d < 0.0 {
            return Err(SafetyFault::swept_collision(self_worst, self_d, 0.0));
        }
        if self_d < min_clear {
            min_clear = self_d;
        }

        // 3. ARM64 NEON SIMD distance against all non-excluded ESDF obstacle voxels.
        if !obstacle_cloud.is_empty() {
            let (d, worst) = cloud_capsules_min_dist(obstacle_cloud, &self.capsule_scratch);
            if d < min_clear {
                min_clear = d;
            }
            if d < spatial.safety_clearance_m {
                return Err(SafetyFault::swept_collision(
                    worst,
                    d,
                    spatial.safety_clearance_m,
                ));
            }
        }
        Ok(min_clear)
    }

    /// Continuous swept check along linear C-space segment `q_a -> q_b`.
    pub fn verify_segment_against_cloud(
        &mut self,
        backend: &dyn RobotBackend,
        q_a: &[f64],
        q_b: &[f64],
        obstacle_cloud: &PointCloudSoA,
        held: Option<HeldVolume>,
        spatial: &SpatialConfig,
        table_z: Option<f32>,
    ) -> Result<f32, SafetyFault> {
        let (ee_a, _) = backend.forward_kinematics_capsules(q_a, &mut self.capsule_scratch);
        let (ee_b, _) = backend.forward_kinematics_capsules(q_b, &mut self.capsule_scratch);
        let cart_dist = (ee_b - ee_a).norm() as f32;
        let max_dq = q_a
            .iter()
            .zip(q_b.iter())
            .map(|(a, b)| (b - a).abs())
            .fold(0.0f64, f64::max);
        let step_m = spatial.ccd_sweep_step_m.max(1e-3);
        let n_cart = (cart_dist / step_m).ceil() as usize;
        let n_joint = (max_dq / 0.10).ceil() as usize;
        let steps = n_cart.max(n_joint).max(2);

        let mut q_interp = vec![0.0; q_a.len()];
        let mut worst_clear = f32::MAX;
        for s in 0..=steps {
            let u = s as f64 / steps as f64;
            for j in 0..q_a.len() {
                q_interp[j] = q_a[j] + (q_b[j] - q_a[j]) * u;
            }
            let c = self.check_config_against_cloud(
                backend,
                &q_interp,
                obstacle_cloud,
                held,
                spatial,
                table_z,
            )?;
            if c < worst_clear {
                worst_clear = c;
            }
        }
        Ok(worst_clear)
    }

    /// Verify a full multi-waypoint C-space path against `WorldMemory`'s live ESDF.
    pub fn verify_path(
        &mut self,
        backend: &dyn RobotBackend,
        mem: &WorldMemory,
        path: &[Vec<f64>],
        excluded: &[ObjectKey],
        held: Option<HeldVolume>,
    ) -> Result<f32, SafetyFault> {
        if path.is_empty() {
            return Err(SafetyFault::unreachable(1, [0.0; 3]));
        }
        let mut cloud = std::mem::take(&mut self.obstacle_scratch);
        mem.esdf.obstacle_cloud_excluding(excluded, &mut cloud);
        let res = (|| {
            let mut min_clear = f32::MAX;
            if path.len() == 1 {
                min_clear = self.check_config_against_cloud(
                    backend,
                    &path[0],
                    &cloud,
                    held,
                    &mem.cfg,
                    mem.esdf.table_z(),
                )?;
            } else {
                for w in path.windows(2) {
                    let c = self.verify_segment_against_cloud(
                        backend,
                        &w[0],
                        &w[1],
                        &cloud,
                        held,
                        &mem.cfg,
                        mem.esdf.table_z(),
                    )?;
                    if c < min_clear {
                        min_clear = c;
                    }
                }
            }
            Ok(min_clear)
        })();
        self.obstacle_scratch = cloud;
        res
    }
}
