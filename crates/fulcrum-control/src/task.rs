//! Long tasks: run a list of steps, check each result with the camera, repair what went wrong.
//!
//! Small per-step failure rates multiply over a long task, so a step only counts once perception
//! confirms it. Finished work is watched too: if a person undoes an earlier result that is still
//! part of the goal, that step runs again. The supervisor sees only `WorldMemory`.

use crate::backend::RobotBackend;
use crate::kernel::ManipulationKernel;
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{CommandOp, CommandPacket, FaultKind, ObjectKey, SafetyFault};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Goal {
    /// Object center at this table position.
    At([f32; 3]),
    /// Object resting on another one.
    On(ObjectKey),
}

#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub op: CommandOp,
    pub object: ObjectKey,
    pub goal: Goal,
}

/// What the camera says about a goal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Check {
    Holds,
    Violated,
    /// Object hidden or lost: neither confirmed nor refuted.
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// Run each step once and stop at the first fault.
    Once,
    /// Verify, retry and restore undone steps.
    CheckAndRepair,
}

#[derive(Clone, Copy, Debug)]
pub enum Event {
    Start {
        step: usize,
        attempt: u32,
    },
    Fault {
        step: usize,
        fault: SafetyFault,
    },
    /// The skill reported success but the camera disagrees.
    NotConfirmed {
        step: usize,
    },
    Undone {
        step: usize,
    },
    Done {
        step: usize,
    },
}

#[derive(Clone, Debug)]
pub struct TaskReport {
    pub finished: bool,
    /// Step that ended the task early.
    pub stuck_at: Option<usize>,
    pub last_fault: SafetyFault,
    pub commands: u32,
    pub repairs: u32,
}

const TRIES_PER_STEP: u32 = 4;
/// Total commands allowed per planned step, so repairs always terminate.
const COMMANDS_PER_STEP: u32 = 3;
const AT_TOL_M: f32 = 0.035;

/// Steps whose result must still hold after `done` steps: the latest one for each object, except the
/// object the next step moves anyway (it is picked up from wherever it is now).
fn standing(steps: &[Step], done: usize) -> impl Iterator<Item = usize> + '_ {
    (0..done).filter(move |&i| {
        steps[i + 1..steps.len().min(done + 1)]
            .iter()
            .all(|later| later.object != steps[i].object)
    })
}

pub struct TaskRunner<'a> {
    pub kernel: &'a mut ManipulationKernel,
    pub policy: Policy,
    cloud: PointCloudSoA,
    next_cmd: u64,
}

impl<'a> TaskRunner<'a> {
    pub fn new(kernel: &'a mut ManipulationKernel, policy: Policy) -> Self {
        Self {
            kernel,
            policy,
            cloud: PointCloudSoA::with_capacity(8192),
            next_cmd: 1_000,
        }
    }

    pub fn check(&mut self, backend: &dyn RobotBackend, step: &Step) -> Check {
        backend.perceive_into_memory(&mut self.kernel.mem, &mut self.cloud);
        if self.kernel.held.is_some_and(|h| h.key == step.object) {
            return Check::Violated;
        }
        let now = backend.state().timestamp_ns;
        let age = self.kernel.cfg.spatial.tracking_max_age_ns;
        let objects = &self.kernel.mem.objects;
        let Ok(o) = objects.require_observed(step.object, now, age) else {
            return Check::Unknown;
        };
        let near =
            |xy: [f32; 3], tol: f32| (o.pos_world[0] - xy[0]).hypot(o.pos_world[1] - xy[1]) <= tol;
        let holds = match step.goal {
            Goal::At(p) => {
                near(p, AT_TOL_M) && (o.pos_world[2] - p[2]).abs() < o.half_extents[2] + 0.01
            }
            Goal::On(base) => {
                let Some(b) = objects.get(base) else {
                    return Check::Unknown;
                };
                let top = b.pos_world[2] + b.half_extents[2];
                near(b.pos_world, b.half_extents[0].min(b.half_extents[1])) && o.pos_world[2] > top
            }
        };
        if holds { Check::Holds } else { Check::Violated }
    }

    fn command(&mut self, backend: &mut dyn RobotBackend, step: &Step) -> Result<(), SafetyFault> {
        self.next_cmd += 1;
        let mut cmd = CommandPacket {
            cmd_id: self.next_cmd,
            op: step.op as u32,
            primary: step.object,
            allow_auto_clear_blocker: 1,
            ..Default::default()
        };
        match step.goal {
            Goal::At(p) => cmd.target_pos = p,
            Goal::On(base) => cmd.secondary = base,
        }
        let rec = self.kernel.execute_command(backend, cmd, None);
        if rec.ok == 1 { Ok(()) } else { Err(rec.fault) }
    }

    /// Run the whole task. `log` receives every event for reports and videos.
    pub fn run(
        &mut self,
        backend: &mut dyn RobotBackend,
        steps: &[Step],
        log: &mut dyn FnMut(u64, Event),
    ) -> TaskReport {
        let mut report = TaskReport {
            finished: false,
            stuck_at: None,
            last_fault: SafetyFault::NONE,
            commands: 0,
            repairs: 0,
        };
        let budget = COMMANDS_PER_STEP * steps.len() as u32;
        let mut tries = vec![0u32; steps.len()];
        let mut done = 0;
        loop {
            let undone = match self.policy {
                Policy::Once => None,
                Policy::CheckAndRepair => {
                    let kept: Vec<usize> = standing(steps, done).collect();
                    kept.into_iter()
                        .find(|&i| self.check(backend, &steps[i]) == Check::Violated)
                }
            };
            let current = match undone {
                Some(i) => {
                    log(backend.state().timestamp_ns, Event::Undone { step: i });
                    report.repairs += 1;
                    i
                }
                None if done == steps.len() => {
                    report.finished = true;
                    return report;
                }
                None => done,
            };
            if tries[current] >= TRIES_PER_STEP || report.commands >= budget {
                report.stuck_at = Some(current);
                return report;
            }
            tries[current] += 1;
            report.commands += 1;
            log(
                backend.state().timestamp_ns,
                Event::Start {
                    step: current,
                    attempt: tries[current],
                },
            );
            let result = self.command(backend, &steps[current]);
            let now = backend.state().timestamp_ns;
            if let Err(fault) = result {
                report.last_fault = fault;
                log(
                    now,
                    Event::Fault {
                        step: current,
                        fault,
                    },
                );
                let fatal = matches!(fault.kind, FaultKind::Cancelled | FaultKind::EmergencyStop);
                if fatal || self.policy == Policy::Once {
                    report.stuck_at = Some(current);
                    return report;
                }
                // Clear the view and leave contact before deciding again.
                let _ = self.kernel.retreat(backend, steps[current].object);
            }
            let confirmed = match self.policy {
                Policy::Once => true,
                // An unseen result is accepted only if the skill itself reported success.
                Policy::CheckAndRepair => match self.check(backend, &steps[current]) {
                    Check::Holds => true,
                    Check::Unknown => result.is_ok(),
                    Check::Violated => false,
                },
            };
            if confirmed {
                log(now, Event::Done { step: current });
                if current == done {
                    done += 1;
                }
                tries[current] = 0;
            } else if result.is_ok() {
                log(now, Event::NotConfirmed { step: current });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_latest_result_for_each_object_must_still_hold() {
        let (a, b) = (ObjectKey::from_label("a", 1), ObjectKey::from_label("b", 1));
        let s = |object| Step {
            op: CommandOp::Carry,
            object,
            goal: Goal::At([0.0; 3]),
        };
        let steps = [s(a), s(b), s(a), s(b)];
        assert_eq!(standing(&steps, 2).collect::<Vec<_>>(), [1]);
        assert_eq!(standing(&steps, 3).collect::<Vec<_>>(), [2]);
        assert_eq!(standing(&steps, 4).collect::<Vec<_>>(), [2, 3]);
    }
}
