//! C-space motion planning: multi-start damped-least-squares IK with clearance-ranked solution
//! selection, and bidirectional RRT-Connect + shortcutting where every edge is certified by the
//! conservative-advancement `SweptVerifier` (no fixed-step tunneling).

use crate::backend::RobotBackend;
use crate::swept::{HeldVolume, ObstacleScope, ObstacleSet, SweptVerifier};
use fulcrum_memory::WorldMemory;
use fulcrum_types::{MotionConfig, SafetyFault, SpatialConfig};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

#[cfg(feature = "ompl")]
mod ompl;

pub struct GlobalPlanner {
    #[cfg(feature = "ompl")]
    ompl_budget: std::time::Duration,
    rng: SmallRng,
    obstacles: ObstacleSet,
}

/// Pose tolerance and search budget for one IK query.
#[derive(Clone, Copy, Debug)]
pub struct IkQuery {
    pub target_pos: nalgebra::Vector3<f64>,
    pub target_rot: nalgebra::Matrix3<f64>,
    pub pos_tol_m: f64,
    pub rot_tol_rad: f64,
}

impl GlobalPlanner {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: SmallRng::seed_from_u64(seed),
            #[cfg(feature = "ompl")]
            ompl_budget: std::time::Duration::ZERO,
            obstacles: ObstacleSet::with_capacity(4096),
        }
    }

    /// Extra search time after native search exhaustion. Zero disables the fallback.
    #[cfg(feature = "ompl")]
    pub fn set_ompl_budget(&mut self, budget: std::time::Duration) {
        self.ompl_budget = budget;
    }

    /// Damped-least-squares IK from a single seed with configurable null-space joint-centering gain.
    fn dls_from_seed_with_null(
        backend: &dyn RobotBackend,
        seed: &[f64],
        q_mid: &[f64],
        query: &IkQuery,
        max_iters: usize,
        null_gain: f64,
    ) -> Option<Vec<f64>> {
        let spec = backend.spec();
        let dof = spec.dof;
        // Damping on the order of the requested position tolerance keeps steps well conditioned
        // near singularities without biasing converged solutions.
        let lambda = query.pos_tol_m.max(1e-4).sqrt();
        let mut q = seed.to_vec();
        for _ in 0..max_iters {
            let fk = backend.forward_kinematics(&q);
            let e_pos = query.target_pos - fk.ee_pos;
            let e_rot = rotation_error_vec(&(query.target_rot * fk.ee_rot.transpose()));
            if e_pos.norm() <= query.pos_tol_m && e_rot.norm() <= query.rot_tol_rad {
                return Some(q);
            }
            let mut j_full = nalgebra::DMatrix::<f64>::zeros(6, dof);
            j_full.view_mut((0, 0), (3, dof)).copy_from(&fk.jac_p);
            j_full.view_mut((3, 0), (3, dof)).copy_from(&fk.jac_r);
            let err6 = nalgebra::DVector::from_vec(vec![
                e_pos.x, e_pos.y, e_pos.z, e_rot.x, e_rot.y, e_rot.z,
            ]);
            let jjt = &j_full * j_full.transpose()
                + nalgebra::DMatrix::<f64>::identity(6, 6) * (lambda * lambda);
            let inv = jjt.try_inverse()?;
            let j_pinv = j_full.transpose() * inv;
            let mut dq = &j_pinv * err6;
            if null_gain > 0.0 {
                let n_proj = nalgebra::DMatrix::<f64>::identity(dof, dof) - &j_pinv * &j_full;
                let dq_null =
                    nalgebra::DVector::from_iterator(dof, (0..dof).map(|i| q_mid[i] - q[i]));
                dq += n_proj * dq_null * null_gain;
            }
            // Trust region: never step farther than the largest joint range fraction of one radian.
            let step = dq.amax();
            if step > 1.0 {
                dq /= step;
            }
            for i in 0..dof {
                q[i] = (q[i] + dq[i]).clamp(spec.q_min[i], spec.q_max[i]);
            }
        }
        None
    }

    fn dls_from_seed(
        backend: &dyn RobotBackend,
        seed: &[f64],
        q_mid: &[f64],
        query: &IkQuery,
        max_iters: usize,
    ) -> Option<Vec<f64>> {
        Self::dls_from_seed_with_null(backend, seed, q_mid, query, max_iters, 0.05)
    }

    /// Minimal-joint-motion DLS IK (`null_gain = 0`) from the current configuration, used when
    /// retreating straight out of tight obstacle proximity without nullspace elbow drift.
    pub fn solve_minimal_motion_config(
        &self,
        backend: &dyn RobotBackend,
        q_seed: &[f64],
        target_pos: nalgebra::Vector3<f64>,
        target_rot: nalgebra::Matrix3<f64>,
    ) -> Result<Vec<f64>, SafetyFault> {
        let query = IkQuery {
            target_pos,
            target_rot,
            pos_tol_m: 0.001,
            rot_tol_rad: 0.015,
        };
        Self::dls_from_seed_with_null(backend, q_seed, q_seed, &query, 160, 0.0)
            .ok_or_else(|| unreachable_fault(&query))
    }

    fn seeds(&self, backend: &dyn RobotBackend, q_seed: &[f64], restarts: usize) -> Vec<Vec<f64>> {
        let spec = backend.spec();
        let q_mid: Vec<f64> = (0..spec.dof)
            .map(|i| 0.5 * (spec.q_min[i] + spec.q_max[i]))
            .collect();
        let mut seeds = vec![q_seed.to_vec(), q_mid];
        // Halton low-discrepancy seeds: identical queries in identical worlds give identical answers.
        for k in 1..=restarts {
            seeds.push(
                (0..spec.dof)
                    .map(|j| {
                        spec.q_min[j]
                            + (spec.q_max[j] - spec.q_min[j]) * halton(k, HALTON_PRIMES[j])
                    })
                    .collect(),
            );
        }
        seeds
    }

    /// Kinematic IK only (used for feasibility dry-runs). Returns `UnreachablePose` on miss.
    pub fn solve_target_config(
        &mut self,
        backend: &dyn RobotBackend,
        q_seed: &[f64],
        target_pos: nalgebra::Vector3<f64>,
        target_rot: nalgebra::Matrix3<f64>,
        pos_tol_m: f64,
        rot_tol_rad: f64,
    ) -> Result<Vec<f64>, SafetyFault> {
        let query = IkQuery {
            target_pos,
            target_rot,
            pos_tol_m,
            rot_tol_rad,
        };
        let spec = backend.spec();
        let q_mid: Vec<f64> = (0..spec.dof)
            .map(|i| 0.5 * (spec.q_min[i] + spec.q_max[i]))
            .collect();
        for seed in self.seeds(backend, q_seed, 0) {
            if let Some(q) = Self::dls_from_seed(backend, &seed, &q_mid, &query, 160) {
                return Ok(q);
            }
        }
        Err(unreachable_fault(&query))
    }

    /// Collision-aware IK: explores `motion.ik_restarts` random seeds beyond the current and
    /// mid-range seeds and returns the clear solution minimizing joint travel, ties broken by
    /// larger clearance. Reports the clearance fault of the best colliding solution otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_clear_target_config(
        &mut self,
        backend: &dyn RobotBackend,
        verifier: &mut SweptVerifier,
        obs: &ObstacleSet,
        held: Option<HeldVolume>,
        spatial: &SpatialConfig,
        motion: &MotionConfig,
        q_seed: &[f64],
        query: &IkQuery,
    ) -> Result<Vec<f64>, SafetyFault> {
        let spec = backend.spec();
        let q_mid: Vec<f64> = (0..spec.dof)
            .map(|i| 0.5 * (spec.q_min[i] + spec.q_max[i]))
            .collect();
        let mut best: Option<(Vec<f64>, f64)> = None;
        let mut first_fault: Option<SafetyFault> = None;
        for (k, seed) in self
            .seeds(backend, q_seed, motion.ik_restarts)
            .into_iter()
            .enumerate()
        {
            let Some(q) = Self::dls_from_seed(backend, &seed, &q_mid, query, 160) else {
                continue;
            };
            match verifier.check_config(backend, &q, obs, held, spatial) {
                Ok(_) => {
                    let travel = l2_dist(&q, q_seed);
                    if best.as_ref().is_none_or(|(_, t)| travel < *t) {
                        best = Some((q, travel));
                    }
                    // The two deterministic seeds give locally consistent solutions; accept them
                    // immediately to avoid needless arm reconfiguration.
                    if k < 2 {
                        break;
                    }
                }
                Err(f) => {
                    first_fault.get_or_insert(f);
                }
            }
        }
        match (best, first_fault) {
            (Some((q, _)), _) => Ok(q),
            (None, Some(f)) => Err(f),
            (None, None) => Err(unreachable_fault(query)),
        }
    }

    /// Plan a certified collision-free C-space path from `q_start` to `q_goal` under `scope`.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_path(
        &mut self,
        backend: &dyn RobotBackend,
        mem: &WorldMemory,
        verifier: &mut SweptVerifier,
        motion: &MotionConfig,
        q_start: &[f64],
        q_goal: &[f64],
        scope: ObstacleScope<'_>,
        held: Option<HeldVolume>,
    ) -> Result<Vec<Vec<f64>>, SafetyFault> {
        let mut obs = std::mem::take(&mut self.obstacles);
        obs.rebuild(mem, scope, held);
        let res = self.plan_with_obstacles(
            backend, &obs, &mem.cfg, verifier, motion, q_start, q_goal, held,
        );
        self.obstacles = obs;
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_with_obstacles(
        &mut self,
        backend: &dyn RobotBackend,
        obs: &ObstacleSet,
        spatial: &SpatialConfig,
        verifier: &mut SweptVerifier,
        motion: &MotionConfig,
        q_start: &[f64],
        q_goal: &[f64],
        held: Option<HeldVolume>,
    ) -> Result<Vec<Vec<f64>>, SafetyFault> {
        verifier.check_config(backend, q_goal, obs, held, spatial)?;
        let direct_fault =
            match verifier.verify_segment(backend, q_start, q_goal, obs, held, spatial) {
                Ok(_) => return Ok(vec![q_start.to_vec(), q_goal.to_vec()]),
                Err(f) => f,
            };

        let spec = backend.spec();
        let mut tree_a: Vec<(Vec<f64>, Option<usize>)> = vec![(q_start.to_vec(), None)];
        let mut tree_b: Vec<(Vec<f64>, Option<usize>)> = vec![(q_goal.to_vec(), None)];
        let step = motion.rrt_step_rad;

        for iter in 0..motion.rrt_max_iters {
            let sample: Vec<f64> = (0..spec.dof)
                .map(|j| self.rng.random_range(spec.q_min[j]..=spec.q_max[j]))
                .collect();
            let swap = iter % 2 == 1;
            let (ta, tb) = if swap {
                (&mut tree_b, &mut tree_a)
            } else {
                (&mut tree_a, &mut tree_b)
            };

            let near_a = nearest_index(ta, &sample);
            let q_new = steer(&ta[near_a].0, &sample, step);
            if verifier
                .verify_segment(backend, &ta[near_a].0, &q_new, obs, held, spatial)
                .is_err()
            {
                continue;
            }
            let idx_a = ta.len();
            ta.push((q_new.clone(), Some(near_a)));

            let mut near_b = nearest_index(tb, &q_new);
            loop {
                let q_step = steer(&tb[near_b].0, &q_new, step);
                if verifier
                    .verify_segment(backend, &tb[near_b].0, &q_step, obs, held, spatial)
                    .is_err()
                {
                    break;
                }
                let next_b = tb.len();
                tb.push((q_step.clone(), Some(near_b)));
                near_b = next_b;
                if l2_dist(&q_step, &q_new) < 1e-9 {
                    let raw = if swap {
                        stitch_paths(tb, near_b, ta, idx_a)
                    } else {
                        stitch_paths(ta, idx_a, tb, near_b)
                    };
                    return Ok(self.shortcut(
                        raw,
                        backend,
                        verifier,
                        obs,
                        held,
                        spatial,
                        motion.rrt_shortcut_iters,
                    ));
                }
            }
        }
        #[cfg(feature = "ompl")]
        if !self.ompl_budget.is_zero() {
            let path = ompl::solve(
                &spec.q_min,
                &spec.q_max,
                q_start,
                q_goal,
                step,
                self.ompl_budget,
                |a, b| match b {
                    Some(end) => verifier
                        .verify_segment(backend, a, end, obs, held, spatial)
                        .is_ok(),
                    None => verifier
                        .check_config(backend, a, obs, held, spatial)
                        .is_ok(),
                },
            );
            if let Some(path) = path {
                return Ok(path);
            }
        }
        // Report the concrete blocking contact of the direct motion so BlockerAnalyzer can attribute it.
        Err(direct_fault)
    }

    #[allow(clippy::too_many_arguments)]
    fn shortcut(
        &mut self,
        mut path: Vec<Vec<f64>>,
        backend: &dyn RobotBackend,
        verifier: &mut SweptVerifier,
        obs: &ObstacleSet,
        held: Option<HeldVolume>,
        spatial: &SpatialConfig,
        iters: usize,
    ) -> Vec<Vec<f64>> {
        for _ in 0..iters {
            if path.len() <= 2 {
                break;
            }
            let i = self.rng.random_range(0..path.len() - 2);
            let j = self.rng.random_range(i + 2..path.len());
            if verifier
                .verify_segment(backend, &path[i], &path[j], obs, held, spatial)
                .is_ok()
            {
                path.drain(i + 1..j);
            }
        }
        path
    }
}

const HALTON_PRIMES: [usize; fulcrum_types::MAX_DOF] = [2, 3, 5, 7, 11, 13, 17, 19];

/// Radical-inverse of `index` in base `base` (Halton sequence element in [0, 1)).
fn halton(mut index: usize, base: usize) -> f64 {
    let mut f = 1.0;
    let mut r = 0.0;
    while index > 0 {
        f /= base as f64;
        r += f * (index % base) as f64;
        index /= base;
    }
    r
}

fn unreachable_fault(q: &IkQuery) -> SafetyFault {
    SafetyFault::unreachable(
        2,
        [
            q.target_pos.x as f32,
            q.target_pos.y as f32,
            q.target_pos.z as f32,
        ],
    )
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

pub fn l2_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn nearest_index(tree: &[(Vec<f64>, Option<usize>)], target: &[f64]) -> usize {
    tree.iter()
        .enumerate()
        .min_by(|a, b| l2_dist(&a.1.0, target).total_cmp(&l2_dist(&b.1.0, target)))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn steer(from: &[f64], to: &[f64], step: f64) -> Vec<f64> {
    let d = l2_dist(from, to);
    if d <= step || d < 1e-9 {
        return to.to_vec();
    }
    let s = step / d;
    from.iter()
        .zip(to.iter())
        .map(|(a, b)| a + (b - a) * s)
        .collect()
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
