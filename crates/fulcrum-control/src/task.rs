//! Long tasks: run a list of steps, check each result with the camera, repair what went wrong.
//!
//! Small per-step failure rates multiply over a long task, so a step only counts once perception
//! confirms it. Finished work is watched too: if a person undoes an earlier result that is still
//! part of the goal, that step runs again. The supervisor sees only `WorldMemory`.

use crate::backend::RobotBackend;
use crate::kernel::ManipulationKernel;
use fulcrum_memory::{WorldMemory, rotate_vec_by_quat};
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{
    CommandOp, CommandPacket, DeltaEvent, DeltaEventKind, FaultKind, ObjectKey, ObjectSlot,
    SafetyFault,
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Goal {
    /// Object center at this table position.
    At([f32; 3]),
    /// Object resting on another one.
    On(ObjectKey),
    /// Object inside an open container.
    In(ObjectKey),
}

/// Centre inside the container's outline, and lower than something merely standing on its rim.
fn is_inside(o: &ObjectSlot, box_: &ObjectSlot) -> bool {
    let q = box_.quat_world;
    let d = [0, 1, 2].map(|i| o.pos_world[i] - box_.pos_world[i]);
    let local = rotate_vec_by_quat([q[0], -q[1], -q[2], -q[3]], d);
    let bottom = d[2] - o.half_extents[2];
    (0..2).all(|i| local[i].abs() < box_.half_extents[i]) && bottom < 0.9 * box_.half_extents[2]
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
/// Times the hand moves out of the way for a last look before the task counts as unconfirmed.
const FINAL_LOOKS: u32 = 3;

/// Steps whose result must still hold after `done` steps: the latest one for each object, except the
/// object the next step moves anyway (it is picked up from wherever it is now).
fn standing(steps: &[Step], done: usize) -> impl Iterator<Item = usize> + '_ {
    (0..done).filter(move |&i| {
        steps[i + 1..steps.len().min(done + 1)]
            .iter()
            .all(|later| later.object != steps[i].object)
    })
}

/// Faults after which nothing may move again without a new order.
fn is_fatal(kind: FaultKind) -> bool {
    matches!(kind, FaultKind::Cancelled | FaultKind::EmergencyStop)
}

/// Whether a thing is where it is believed to be although the skill failed: the hand let it go there after event
/// `since_seq`, or the cameras have shown that very thing, whole and by itself, since `since_ns`. A belief alone may
/// be about another thing.
fn is_proven(mem: &WorldMemory, object: ObjectKey, since_seq: u64, since_ns: u64) -> bool {
    let placed =
        |e: &DeltaEvent| e.subject == object && e.kind == DeltaEventKind::PlaceSucceeded as u32;
    let shown_ns = mem.tracker.clearly_seen_ns(object);
    mem.deltas.since(since_seq).iter().any(placed) || shown_ns.is_some_and(|t| t > since_ns)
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
                let [bx, by, _] = b.half_extents;
                if step.op == CommandOp::Insert {
                    // The skill measured the depth. A thing in its receptacle hides it, and both may be seen as one
                    // body, so from here on only a thing that has clearly left counts as undone.
                    near(
                        b.pos_world,
                        bx.max(by) + o.half_extents[0].min(o.half_extents[1]),
                    )
                } else {
                    near(b.pos_world, bx.min(by)) && o.pos_world[2] > top
                }
            }
            Goal::In(container) => {
                let Some(b) = objects.get(container) else {
                    return Check::Unknown;
                };
                is_inside(o, b)
            }
        };
        if holds { Check::Holds } else { Check::Violated }
    }

    /// First final result the camera does not confirm.
    fn unconfirmed(&mut self, backend: &dyn RobotBackend, steps: &[Step]) -> Option<usize> {
        if self.policy == Policy::Once {
            return None;
        }
        standing(steps, steps.len()).find(|&i| self.check(backend, &steps[i]) != Check::Holds)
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
            Goal::On(other) | Goal::In(other) => cmd.secondary = other,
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
        let mut looks = 0;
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
                    // "Not seen to be wrong" is not "seen to be right".
                    let unseen = self.unconfirmed(backend, steps);
                    if unseen.is_some() && looks < FINAL_LOOKS {
                        looks += 1;
                        if let Err(f) = self.kernel.retreat(backend, steps[done - 1].object)
                            && is_fatal(f.kind)
                        {
                            report.last_fault = f;
                            report.stuck_at = unseen;
                            return report;
                        }
                        continue;
                    }
                    report.finished = unseen.is_none();
                    report.stuck_at = unseen;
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
            // A hand still full from an interrupted step cannot serve another object.
            if self.policy == Policy::CheckAndRepair
                && self
                    .kernel
                    .held
                    .is_some_and(|h| h.key != steps[current].object)
                && let Err(fault) = self.kernel.set_down(backend)
                && is_fatal(fault.kind)
            {
                report.last_fault = fault;
                report.stuck_at = Some(current);
                return report;
            }
            let log_seq = self.kernel.mem.deltas.last_seq();
            let result = self.command(backend, &steps[current]);
            let now = backend.state().timestamp_ns;
            let mut put_down = false;
            if let Err(fault) = result {
                report.last_fault = fault;
                log(
                    now,
                    Event::Fault {
                        step: current,
                        fault,
                    },
                );
                if is_fatal(fault.kind) || self.policy == Policy::Once {
                    report.stuck_at = Some(current);
                    return report;
                }
                // The same refused placement would be refused again: free the hand, then clear the
                // view and leave contact before deciding again. If this fails, the next attempt
                // reports why.
                let in_hand = self
                    .kernel
                    .held
                    .is_some_and(|h| h.key == steps[current].object);
                let freed = self.kernel.set_down(backend);
                put_down = in_hand && freed.is_ok();
                let recovered = match freed {
                    Err(f) if is_fatal(f.kind) => Err(f),
                    _ => self.kernel.retreat(backend, steps[current].object),
                };
                if let Err(f) = recovered
                    && is_fatal(f.kind)
                {
                    report.last_fault = f;
                    report.stuck_at = Some(current);
                    return report;
                }
            }
            let confirmed = match self.policy {
                Policy::Once => true,
                // An unseen result is accepted only if the skill itself reported success.
                // Whether a tip is really inside only the skill can tell; from above it looks the same.
                Policy::CheckAndRepair if steps[current].op == CommandOp::Insert => result.is_ok(),
                Policy::CheckAndRepair => match self.check(backend, &steps[current]) {
                    Check::Holds => {
                        result.is_ok()
                            || put_down
                            || is_proven(&self.kernel.mem, steps[current].object, log_seq, now)
                    }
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
    use fulcrum_types::SpatialConfig;

    #[test]
    fn inside_means_within_the_walls_of_a_turned_box() {
        let slot = |pos_world, half_extents, yaw: f32| ObjectSlot {
            pos_world,
            half_extents,
            quat_world: [(0.5 * yaw).cos(), 0.0, 0.0, (0.5 * yaw).sin()],
            ..Default::default()
        };
        let open_box = slot(
            [0.5, 0.0, 0.03],
            [0.05, 0.15, 0.03],
            std::f32::consts::FRAC_PI_2,
        );
        let thing = |x, y, z| slot([x, y, z], [0.02, 0.02, 0.02], 0.0);
        assert!(is_inside(&thing(0.62, 0.0, 0.03), &open_box));
        assert!(!is_inside(&thing(0.5, 0.1, 0.03), &open_box));
        assert!(!is_inside(&thing(0.5, 0.0, 0.085), &open_box), "on the rim");
    }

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

    /// A block was believed to lie in the box although the hand had never held it.
    #[test]
    fn after_a_failed_try_a_belief_alone_proves_nothing() {
        let cfg = SpatialConfig::derive_from_sensor(0.004, 0.001, 0.002, 0.024, 400_000_000);
        let mut mem = WorldMemory::new(cfg.expect("valid"));
        let [block, other] = ["block", "other"].map(|n| ObjectKey::from_label(n, 1));
        let placed = |mem: &mut WorldMemory, key| {
            let kind = DeltaEventKind::PlaceSucceeded;
            let none = ObjectKey::EMPTY;
            mem.deltas
                .push(5, kind, key, none, [0.0; 3], 0.0, FaultKind::None)
        };
        let before = placed(&mut mem, block);
        placed(&mut mem, other);
        assert!(!is_proven(&mem, block, before, 4));
        placed(&mut mem, block);
        assert!(is_proven(&mem, block, before, 4));
    }
}
