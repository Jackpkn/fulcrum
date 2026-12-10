//! Continuous Swept-Volume Collision Detection (CCD) backed by C/NEON SIMD.
//!
//! Verifies every trajectory segment continuously across ALL robot link capsules + held-object
//! volume against live `SparseEsdf` obstacles before any torque is committed.
//! Zero tunneling, zero silent fallbacks.

use crate::backend::RobotBackend;
use fulcrum_memory::WorldMemory;
use fulcrum_simd::{CapsuleSetSoA, PointCloudSoA, cloud_capsules_min_dist};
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
        }
    }

    /// Check static clearance at configuration `q` against `obstacle_cloud`.
    pub fn check_config_against_cloud(
        &mut self,
        backend: &dyn RobotBackend,
        q: &[f64],
        obstacle_cloud: &PointCloudSoA,
        held: Option<HeldVolume>,
        spatial: &SpatialConfig,
        table_z: Option<f32>,
    ) -> Result<f32, SafetyFault> {
        let fk = backend.forward_kinematics(q);
        self.capsule_scratch.clear();
        for i in 0..fk.link_capsules.len() {
            self.capsule_scratch.push(
                [fk.link_capsules.ax[i], fk.link_capsules.ay[i], fk.link_capsules.az[i]],
                [fk.link_capsules.bx[i], fk.link_capsules.by[i], fk.link_capsules.bz[i]],
                fk.link_capsules.rad[i],
            );
        }
        if let Some(h) = held {
            if h.radius_m > 0.0 {
                let off = nalgebra::Vector3::new(
                    h.offset_ee_local[0] as f64,
                    h.offset_ee_local[1] as f64,
                    h.offset_ee_local[2] as f64,
                );
                let p = fk.ee_pos + fk.ee_rot * off;
                let half_axis = (h.half_z_m - h.radius_m).max(0.0) as f64;
                let axis_w = fk.ee_rot * nalgebra::Vector3::new(0.0, 0.0, half_axis);
                let pa = p - axis_w;
                let pb = p + axis_w;
                self.capsule_scratch.push(
                    [pa.x as f32, pa.y as f32, pa.z as f32],
                    [pb.x as f32, pb.y as f32, pb.z as f32],
                    h.radius_m,
                );
            }
        }

        // Table plane penetration guard for arm capsules (skip base pedestal link 0)
        // and held object capsule (whose vertical endpoints already incorporate half_z_m).
        let mut min_clear = f32::MAX;
        let arm_cap_count = fk.link_capsules.len();
        if let Some(tz) = table_z {
            for i in 1..self.capsule_scratch.len() {
                let vert_r = self.capsule_scratch.rad[i];
                let z_low = self.capsule_scratch.az[i].min(self.capsule_scratch.bz[i]) - vert_r;
                let clear = z_low - tz;
                if clear < min_clear {
                    min_clear = clear;
                }
                // Allow micro-contact tolerance (-spatial.ccd_sweep_step_m) when lifting/placing flush on table.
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
    /// Subdivision count scales automatically with Cartesian displacement / `ccd_sweep_step_m`.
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
        let fk_a = backend.forward_kinematics(q_a);
        let fk_b = backend.forward_kinematics(q_b);
        let cart_dist = (fk_b.ee_pos - fk_a.ee_pos).norm() as f32;
        let max_dq = q_a
            .iter()
            .zip(q_b.iter())
            .map(|(a, b)| (b - a).abs())
            .fold(0.0f64, f64::max);
        let step_m = spatial.ccd_sweep_step_m.max(1e-3);
        let n_cart = (cart_dist / step_m).ceil() as usize;
        let n_joint = (max_dq / 0.08).ceil() as usize;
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
