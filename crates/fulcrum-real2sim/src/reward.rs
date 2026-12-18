use serde::{Deserialize, Serialize};

/// Snapshot of a single simulated environment passed to composable reward terms.
pub struct EnvStateView<'a> {
    pub qpos: &'a [f64],
    pub qvel: &'a [f64],
    pub body_xpos: &'a [f64],
    pub max_contact_force_n: f64,
}

impl<'a> EnvStateView<'a> {
    pub fn body_pos(&self, body_id: usize) -> Option<[f64; 3]> {
        let base = body_id.checked_mul(3)?;
        if base + 2 >= self.body_xpos.len() {
            return None;
        }
        Some([
            self.body_xpos[base],
            self.body_xpos[base + 1],
            self.body_xpos[base + 2],
        ])
    }
}

/// Output of evaluating one RL reward term.
#[derive(Debug, Clone, Copy, Default)]
pub struct TermEval {
    pub reward: f64,
    pub satisfied: bool,
}

/// Open/Closed interface for RL reward & termination shaping.
pub trait RewardTerm: Send + Sync {
    fn evaluate(&self, state: &EnvStateView<'_>) -> TermEval;
}

/// Dense shaped reward encouraging `moving_body_id` to approach `target_xyz`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReachBodyReward {
    pub moving_body_id: usize,
    pub target_xyz: [f64; 3],
    pub success_radius_m: f64,
    pub scale: f64,
}

impl RewardTerm for ReachBodyReward {
    fn evaluate(&self, state: &EnvStateView<'_>) -> TermEval {
        let Some(pos) = state.body_pos(self.moving_body_id) else {
            return TermEval::default();
        };
        let dist = dist3(pos, self.target_xyz);
        let satisfied = dist <= self.success_radius_m;
        let reward = self.scale * (-dist + if satisfied { 1.0 } else { 0.0 });
        TermEval { reward, satisfied }
    }
}

/// Reward for moving an object (`object_body_id`) to a target location (`goal_xyz`).
#[derive(Debug, Clone)]
pub struct ObjectToGoalReward {
    pub object_body_id: usize,
    pub goal_xyz: [f64; 3],
    pub tol_m: f64,
    pub scale: f64,
}

impl RewardTerm for ObjectToGoalReward {
    fn evaluate(&self, state: &EnvStateView<'_>) -> TermEval {
        let Some(pos) = state.body_pos(self.object_body_id) else {
            return TermEval::default();
        };
        let dist = dist3(pos, self.goal_xyz);
        let satisfied = dist <= self.tol_m;
        let reward = self.scale * (-dist + if satisfied { 2.0 } else { 0.0 });
        TermEval { reward, satisfied }
    }
}

/// Reward for opening or closing an articulated joint (hinge or drawer slide) toward `target_qpos`.
#[derive(Debug, Clone)]
pub struct JointTargetReward {
    pub qpos_adr: usize,
    pub target_qpos: f64,
    pub tol: f64,
    pub scale: f64,
}

impl RewardTerm for JointTargetReward {
    fn evaluate(&self, state: &EnvStateView<'_>) -> TermEval {
        let Some(&q) = state.qpos.get(self.qpos_adr) else {
            return TermEval::default();
        };
        let err = (q - self.target_qpos).abs();
        let satisfied = err <= self.tol;
        let reward = self.scale * (-err + if satisfied { 1.5 } else { 0.0 });
        TermEval { reward, satisfied }
    }
}

/// Penalize excessive contact force spikes above `threshold_n` (safety regularization for RL).
#[derive(Debug, Clone)]
pub struct ContactForcePenalty {
    pub threshold_n: f64,
    pub penalty_per_newton: f64,
}

impl RewardTerm for ContactForcePenalty {
    fn evaluate(&self, state: &EnvStateView<'_>) -> TermEval {
        let excess = (state.max_contact_force_n - self.threshold_n).max(0.0);
        TermEval {
            reward: -self.penalty_per_newton * excess,
            satisfied: true,
        }
    }
}

/// Strict fragility constraint for glass or delicate items (fails `satisfied` when exceeding `max_safe_force_n`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FragileForcePenalty {
    pub max_safe_force_n: f64,
    pub penalty_per_newton: f64,
}

impl RewardTerm for FragileForcePenalty {
    fn evaluate(&self, state: &EnvStateView<'_>) -> TermEval {
        let excess = (state.max_contact_force_n - self.max_safe_force_n).max(0.0);
        TermEval {
            reward: -self.penalty_per_newton * excess,
            satisfied: state.max_contact_force_n <= self.max_safe_force_n,
        }
    }
}

/// Combines multiple `RewardTerm` implementations cleanly (Composite pattern).
pub struct CompositeReward {
    terms: Vec<Box<dyn RewardTerm>>,
}

impl CompositeReward {
    pub fn new(terms: Vec<Box<dyn RewardTerm>>) -> Self {
        Self { terms }
    }

    pub fn evaluate(&self, state: &EnvStateView<'_>) -> TermEval {
        let mut total = 0.0;
        let mut all_ok = !self.terms.is_empty();
        for term in &self.terms {
            let out = term.evaluate(state);
            total += out.reward;
            all_ok &= out.satisfied;
        }
        TermEval {
            reward: total,
            satisfied: all_ok,
        }
    }
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}
