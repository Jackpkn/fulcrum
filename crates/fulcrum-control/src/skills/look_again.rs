//! What to do about things that may or may not be there: look again, go round, or go slowly.
//!
//! A path is imagined twice, without and with the things in doubt (`fulcrum_memory::doubt`). If both agree the arm
//! simply goes. If they disagree it holds still for some pictures, which settles nearly every question. What cannot
//! be settled, because the arm hides it, is gone round, or approached slowly under the usual force limits.

use crate::backend::RobotBackend;
use crate::skills::SkillContext;
use fulcrum_types::{ObjectKey, VisibilityState};

/// Speed of a motion through something in doubt (m/s).
pub(crate) const CAREFUL_M_S: f64 = 0.08;
/// Ways round tried in one motion.
pub(crate) const MOST_DETOURS: usize = 2;
/// One look, and how many of them at most.
pub(crate) const LOOK_S: f64 = 0.1;
const MOST_LOOKS: usize = 8;

impl SkillContext<'_> {
    /// The motion that follows reports it.
    fn is_cancelled(&self) -> bool {
        self.shm.is_some_and(|b| b.is_cancelled(self.cmd_id))
    }

    fn is_clear(
        &mut self,
        backend: &dyn RobotBackend,
        path: &[Vec<f64>],
        contact: &[ObjectKey],
        heeding_doubts: bool,
    ) -> bool {
        self.mem.doubts.heeded = heeding_doubts;
        let scope = self.scope(contact);
        let clear = self
            .verifier
            .verify_path(backend, self.mem, path, scope, self.held)
            .is_ok();
        self.mem.doubts.heeded = false;
        clear
    }

    fn other_way(
        &mut self,
        backend: &dyn RobotBackend,
        goal: &[f64],
        contact: &[ObjectKey],
        heeding_doubts: bool,
    ) -> Option<Vec<Vec<f64>>> {
        self.mem.doubts.heeded = heeding_doubts;
        let found = self.planner.plan_path(
            backend,
            self.mem,
            self.verifier,
            &self.cfg.motion,
            &backend.state().q,
            goal,
            self.scope(contact),
            self.held,
        );
        self.mem.doubts.heeded = false;
        found.ok()
    }

    /// Look at things until their sizes can be trusted, if they are in view at all.
    pub(crate) fn get_to_know(&mut self, backend: &mut dyn RobotBackend, keys: &[ObjectKey]) {
        for _ in 0..MOST_LOOKS {
            let unsure = |k: &&ObjectKey| {
                let slot = self.mem.objects.get(**k);
                slot.is_some_and(|s| s.visibility == VisibilityState::Visible as u8)
                    && !self.mem.settled.knows(**k)
            };
            if !keys.iter().any(|k| unsure(&k)) || self.is_cancelled() {
                return;
            }
            self.look(backend);
        }
    }

    /// Look until a thing that left the hand is seen again, or for as long as it is worth it.
    pub(crate) fn find_again(&mut self, backend: &mut dyn RobotBackend, key: ObjectKey) {
        for _ in 0..MOST_LOOKS {
            let slot = self.mem.objects.get(key);
            if slot.is_some_and(|s| s.visibility == VisibilityState::Visible as u8)
                || self.is_cancelled()
            {
                return;
            }
            self.look(backend);
        }
    }

    /// Hold still for a moment and take in the new pictures.
    pub(crate) fn look(&mut self, backend: &mut dyn RobotBackend) {
        let q_hold = backend.state().q;
        self.look_from(backend, &q_hold);
    }

    /// Hold the arm at `q_hold` for a moment and take in the new pictures.
    pub(crate) fn look_from(&mut self, backend: &mut dyn RobotBackend, q_hold: &[f64]) {
        let jaw = match self.held {
            Some(h) => h.grip_cmd_width_m,
            None => backend.state().jaw_width_m,
        };
        let steps = (LOOK_S / self.cfg.robot.control_dt_s) as usize;
        self.settle_gripper_at(backend, q_hold, jaw, steps, steps, false);
        self.sync_held_slot_pose(backend);
        backend.perceive_into_memory(self.mem, self.cloud_scratch);
        self.claim_payload_voxels(backend);
    }

    /// The path to follow, and whether to go slowly because a question on it stays open.
    pub(crate) fn settle_doubts(
        &mut self,
        backend: &mut dyn RobotBackend,
        path: &[Vec<f64>],
        contact: &[ObjectKey],
    ) -> (Vec<Vec<f64>>, bool) {
        let as_planned = path.to_vec();
        let Some(goal) = path.last() else {
            return (as_planned, false);
        };
        for _ in 0..MOST_LOOKS {
            if !self.mem.doubts.any_open()
                || self.is_cancelled()
                || self.is_clear(backend, path, contact, true)
            {
                return (as_planned, false);
            }
            self.look(backend);
            if !self.is_clear(backend, path, contact, false) {
                // It is really there. The motion itself reports it if there is no way round.
                let other = self.other_way(backend, goal, contact, false);
                return (other.unwrap_or(as_planned), false);
            }
        }
        match self.other_way(backend, goal, contact, true) {
            Some(other) => (other, false),
            None => (as_planned, true),
        }
    }

    /// Another path to the same place after an obstacle stopped the arm.
    pub(crate) fn way_round(
        &mut self,
        backend: &mut dyn RobotBackend,
        path: &[Vec<f64>],
        contact: &[ObjectKey],
    ) -> Option<Vec<Vec<f64>>> {
        self.look(backend);
        self.look(backend);
        self.other_way(backend, path.last()?, contact, false)
    }
}
