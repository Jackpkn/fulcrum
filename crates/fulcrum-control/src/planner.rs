//! Fast 7-DoF C-Space RRT-Connect + cubic shortcut smoother with continuous CCD verification.
//! Zero tunneling: every tree extension and shortcut is swept-volume verified before acceptance.

use crate::backend::RobotBackend;
use crate::swept::{HeldVolume, SweptVerifier};
use fulcrum_memory::WorldMemory;
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{MotionConfig, ObjectKey, SafetyFault};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

pub struct GlobalPlanner {
    rng: SmallRng,
    obstacle_cloud: PointCloudSoA,
}

impl GlobalPlanner {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: SmallRng::seed_from_u64(seed),
            obstacle_cloud: PointCloudSoA::with_capacity(4096),
        }
    }

    /// Solve a damped-least-squares inverse kinematics target `q_goal` for `(ee_pos, ee_rot)`
    /// starting from `q_seed`, verifying joint limits cleanly (returns `UnreachablePose` on miss).
    pub fn solve_target_config(
        &self,
        backend: &dyn RobotBackend,
        q_seed: &[f64],
        target_pos: nalgebra::Vector3<f64>,
        target_rot: nalgebra::Matrix3<f64>,
        pos_tol_m: f64,
        rot_tol_rad: f64,
    ) -> Result<Vec<f64>, SafetyFault> {
        let spec = backend.spec();
        let dof = spec.dof;
        let lambda = 0.04;
        let q_mid: Vec<f64> = (0..dof)
            .map(|i| 0.5 * (spec.q_min[i] + spec.q_max[i]))
            .collect();
        let seeds: [Vec<f64>; 2] = [q_seed.to_vec(), q_mid.clone()];

        for seed in &seeds {
            let mut q = seed.clone();
            for _ in 0..140 {
                let fk = backend.forward_kinematics(&q);
                let e_pos = target_pos - fk.ee_pos;
                let r_err = target_rot * fk.ee_rot.transpose();
                let e_rot = rotation_error_vec(&r_err);
                if e_pos.norm() <= pos_tol_m && e_rot.norm() <= rot_tol_rad {
                    return Ok(q);
                }
                let mut j_full = nalgebra::DMatrix::<f64>::zeros(6, dof);
                j_full.view_mut((0, 0), (3, dof)).copy_from(&fk.jac_p);
                j_full.view_mut((3, 0), (3, dof)).copy_from(&fk.jac_r);

                let mut err6 = nalgebra::DVector::<f64>::zeros(6);
                err6[0] = e_pos.x.clamp(-0.08, 0.08);
                err6[1] = e_pos.y.clamp(-0.08, 0.08);
                err6[2] = e_pos.z.clamp(-0.08, 0.08);
                err6[3] = e_rot.x.clamp(-0.35, 0.35);
                err6[4] = e_rot.y.clamp(-0.35, 0.35);
                err6[5] = e_rot.z.clamp(-0.35, 0.35);

                // Damped pseudoinverse + null-space joint-limit avoidance for 7-DoF redundancy.
                let jjt = &j_full * j_full.transpose()
                    + nalgebra::DMatrix::<f64>::identity(6, 6) * (lambda * lambda);
                let Some(inv) = jjt.try_inverse() else {
                    break;
                };
                let j_pinv = j_full.transpose() * inv;
                let n_proj = nalgebra::DMatrix::<f64>::identity(dof, dof) - &j_pinv * &j_full;
                let mut dq_null = nalgebra::DVector::<f64>::zeros(dof);
                for i in 0..dof {
                    dq_null[i] = 0.05 * (q_mid[i] - q[i]);
                }
                let dq = &j_pinv * err6 + n_proj * dq_null;
                for i in 0..dof {
                    q[i] = (q[i] + 0.65 * dq[i]).clamp(spec.q_min[i], spec.q_max[i]);
                }
            }
        }
        Err(SafetyFault::unreachable(
            2,
            [target_pos.x as f32, target_pos.y as f32, target_pos.z as f32],
        ))
    }

    /// Plan a provably collision-free C-space path from `q_start` to `q_goal`.
    /// Tries direct swept segment first; falls back to bidirectional RRT-Connect (never unsafe!).
    pub fn plan_path(
        &mut self,
        backend: &dyn RobotBackend,
        mem: &WorldMemory,
        verifier: &mut SweptVerifier,
        motion: &MotionConfig,
        q_start: &[f64],
        q_goal: &[f64],
        excluded: &[ObjectKey],
        held: Option<HeldVolume>,
    ) -> Result<Vec<Vec<f64>>, SafetyFault> {
        mem.esdf.obstacle_cloud_excluding(excluded, &mut self.obstacle_cloud);
        let cloud = &self.obstacle_cloud;
        let tz = mem.esdf.table_z();

        // Verify endpoints strictly first (fail fast if goal itself collides!).
        verifier.check_config_against_cloud(backend, q_goal, cloud, held, &mem.cfg, tz)?;

        if verifier
            .verify_segment_against_cloud(backend, q_start, q_goal, cloud, held, &mem.cfg, tz)
            .is_ok()
        {
            return Ok(vec![q_start.to_vec(), q_goal.to_vec()]);
        }

        // Bidirectional RRT-Connect with continuous swept-volume verification on every edge.
        let spec = backend.spec();
        let mut tree_a: Vec<(Vec<f64>, Option<usize>)> = vec![(q_start.to_vec(), None)];
        let mut tree_b: Vec<(Vec<f64>, Option<usize>)> = vec![(q_goal.to_vec(), None)];
        let step = motion.rrt_step_rad.max(0.05);

        for iter in 0..motion.rrt_max_iters {
            let sample = if iter % 5 == 0 {
                q_goal.to_vec()
            } else {
                (0..spec.dof)
                    .map(|j| self.rng.random_range(spec.q_min[j]..=spec.q_max[j]))
                    .collect()
            };

            let swap = iter % 2 == 1;
            let (ta, tb) = if swap {
                (&mut tree_b, &mut tree_a)
            } else {
                (&mut tree_a, &mut tree_b)
            };

            let near_a = nearest_index(ta, &sample);
            let q_new = steer(&ta[near_a].0, &sample, step);
            if verifier
                .verify_segment_against_cloud(backend, &ta[near_a].0, &q_new, cloud, held, &mem.cfg, tz)
                .is_err()
            {
                continue;
            }
            let idx_a = ta.len();
            ta.push((q_new.clone(), Some(near_a)));

            // Greedily connect opposite tree toward `q_new`.
            let mut near_b = nearest_index(tb, &q_new);
            loop {
                let q_step = steer(&tb[near_b].0, &q_new, step);
                if verifier
                    .verify_segment_against_cloud(backend, &tb[near_b].0, &q_step, cloud, held, &mem.cfg, tz)
                    .is_err()
                {
                    break;
                }
                let next_b = tb.len();
                tb.push((q_step.clone(), Some(near_b)));
                near_b = next_b;
                if l2_dist(&q_step, &q_new) < 1e-4 {
                    let raw_path = if swap {
                        stitch_paths(tb, near_b, ta, idx_a)
                    } else {
                        stitch_paths(ta, idx_a, tb, near_b)
                    };
                    return Ok(shortcut_path(
                        raw_path,
                        backend,
                        verifier,
                        cloud,
                        held,
                        &mem.cfg,
                        tz,
                        motion.rrt_shortcut_iters,
                        &mut self.rng,
                    ));
                }
            }
        }

        // Strict fail-fast: return exact collision fault from direct segment so BlockerAnalyzer runs.
        match verifier.verify_segment_against_cloud(backend, q_start, q_goal, cloud, held, &mem.cfg, tz) {
            Err(fault) => Err(fault),
            Ok(_) => Ok(vec![q_start.to_vec(), q_goal.to_vec()]),
        }
    }
}

pub fn rotation_error_vec(r_err: &nalgebra::Matrix3<f64>) -> nalgebra::Vector3<f64> {
    let trace = (r_err[(0, 0)] + r_err[(1, 1)] + r_err[(2, 2)]).clamp(-1.0, 3.0);
    let angle = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0).acos();
    if angle < 1e-5 {
        return nalgebra::Vector3::new(
            0.5 * (r_err[(2, 1)] - r_err[(1, 2)]),
            0.5 * (r_err[(0, 2)] - r_err[(2, 0)]),
            0.5 * (r_err[(1, 0)] - r_err[(0, 1)]),
        );
    }
    let scale = angle / (2.0 * angle.sin().max(1e-6));
    nalgebra::Vector3::new(
        (r_err[(2, 1)] - r_err[(1, 2)]) * scale,
        (r_err[(0, 2)] - r_err[(2, 0)]) * scale,
        (r_err[(1, 0)] - r_err[(0, 1)]) * scale,
    )
}

fn l2_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt()
}

fn nearest_index(tree: &[(Vec<f64>, Option<usize>)], target: &[f64]) -> usize {
    let mut best_i = 0;
    let mut best_d = f64::MAX;
    for (i, (q, _)) in tree.iter().enumerate() {
        let d = l2_dist(q, target);
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    best_i
}

fn steer(from: &[f64], to: &[f64], step: f64) -> Vec<f64> {
    let d = l2_dist(from, to);
    if d <= step || d < 1e-9 {
        return to.to_vec();
    }
    let s = step / d;
    from.iter().zip(to.iter()).map(|(a, b)| a + (b - a) * s).collect()
}

fn stitch_paths(
    tree_start: &[(Vec<f64>, Option<usize>)],
    idx_start: usize,
    tree_goal: &[(Vec<f64>, Option<usize>)],
    idx_goal: usize,
) -> Vec<Vec<f64>> {
    let mut p1 = Vec::new();
    let mut cur = Some(idx_start);
    while let Some(i) = cur {
        p1.push(tree_start[i].0.clone());
        cur = tree_start[i].1;
    }
    p1.reverse();

    let mut cur = tree_goal[idx_goal].1;
    while let Some(i) = cur {
        p1.push(tree_goal[i].0.clone());
        cur = tree_goal[i].1;
    }
    p1
}

#[allow(clippy::too_many_arguments)]
fn shortcut_path(
    mut path: Vec<Vec<f64>>,
    backend: &dyn RobotBackend,
    verifier: &mut SweptVerifier,
    cloud: &PointCloudSoA,
    held: Option<HeldVolume>,
    spatial: &fulcrum_types::SpatialConfig,
    tz: Option<f32>,
    iters: usize,
    rng: &mut SmallRng,
) -> Vec<Vec<f64>> {
    for _ in 0..iters {
        if path.len() <= 2 {
            break;
        }
        let i = rng.random_range(0..path.len() - 2);
        let j = rng.random_range(i + 2..path.len());
        if verifier
            .verify_segment_against_cloud(backend, &path[i], &path[j], cloud, held, spatial, tz)
            .is_ok()
        {
            path.drain(i + 1..j);
        }
    }
    path
}
