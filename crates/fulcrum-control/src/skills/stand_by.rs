//! Out of the way and still, while somebody else looks or decides.

use crate::backend::RobotBackend;
use crate::skills::SkillContext;
use crate::skills::look_again::LOOK_S;
use crate::swept::ObstacleScope;
use fulcrum_types::{ObjectKey, SafetyFault};

impl SkillContext<'_> {
    /// Go to `q_rest` with an empty hand, first straight up if there is no direct way.
    pub(crate) fn step_back(
        &mut self,
        backend: &mut dyn RobotBackend,
        q_rest: &[f64],
        touching: &[ObjectKey],
    ) -> Result<(), SafetyFault> {
        if self.go_to_rest(backend, q_rest, touching).is_ok() {
            return Ok(());
        }
        self.retreat_up(backend, touching)?;
        self.go_to_rest(backend, q_rest, touching)
    }

    fn go_to_rest(
        &mut self,
        backend: &mut dyn RobotBackend,
        q_rest: &[f64],
        touching: &[ObjectKey],
    ) -> Result<(), SafetyFault> {
        let path = self.planner.plan_path(
            backend,
            self.mem,
            self.verifier,
            &self.cfg.motion,
            &backend.state().q,
            q_rest,
            ObstacleScope::contact(touching),
            self.held,
        )?;
        let (open_m, limit_n) = (
            self.cfg.robot.gripper_max_width_m,
            self.cfg.safety.default_force_limit_n,
        );
        self.execute_verified_path(backend, &path, open_m, touching, None, false, limit_n)
            .map(|_| ())
    }

    pub(crate) fn wait_at(&mut self, backend: &mut dyn RobotBackend, q_hold: &[f64], seconds: f64) {
        for _ in 0..(seconds / LOOK_S).ceil().max(0.0) as usize {
            self.look_from(backend, q_hold);
        }
    }
}
