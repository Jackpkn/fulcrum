//! Long tasks: run a list of steps, check each result with the camera, repair what went wrong.
//!
//! Small per-step failure rates multiply over a long task, so a step only counts once perception
//! confirms it. Finished work is watched too: if a person undoes an earlier result that is still
//! part of the goal, that step runs again. The supervisor sees only `WorldMemory`.

use crate::backend::RobotBackend;
use crate::kernel::ManipulationKernel;
use fulcrum_memory::one_place::shared_with;
use fulcrum_memory::{WorldMemory, rotate_vec_by_quat};
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{
    CommandOp, CommandPacket, DeltaEvent, DeltaEventKind, FaultKind, ObjectKey, ObjectSlot,
    SafetyFault, VisibilityState,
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
    /// So many steps were finished at the end.
    pub done: usize,
    /// That step failed, but it can wait: another one does not need it and may go first.
    pub can_wait: bool,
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
/// So long the robot goes on looking after its last motion before it says that the work is done (ns). What it saw as
/// the hand let go may be over: people take a thing as soon as the hand is out of the way.
const WATCH_NS: u64 = 500_000_000;
/// So long it goes on looking at most if a thing itself has not been seen meanwhile (ns).
const LONGEST_WATCH_NS: u64 = 3_000_000_000;

/// A try that ends sooner than this ended before the hand did anything, and the next one would end the same way (ns).
const AT_ONCE_NS: u64 = 1_500_000_000;
/// So long in all the robot waits during one step for something to change (ns). People take a thing away and bring it
/// back.
const PATIENCE_NS: u64 = 12_000_000_000;
/// A thing that is this much farther along or larger may be taken in another way (m).
const NEWS_M: f32 = 0.01;

/// Things and what was believed about them.
type Beliefs = [Option<(ObjectKey, Option<ObjectSlot>)>; 2];

/// Whether a try may go better than the last one, when the thing was believed to be `before` and now is `now`.
fn is_news(before: Option<ObjectSlot>, now: Option<ObjectSlot>) -> bool {
    let seen = |o: Option<ObjectSlot>| o.filter(|o| o.visibility == VisibilityState::Visible as u8);
    let moves = |o: &ObjectSlot| o.vel_world[0].hypot(o.vel_world[1]) > MOVING_M_S;
    let Some(now) = seen(now) else {
        return false;
    };
    let Some(before) = seen(before) else {
        return !moves(&now);
    };
    let changed = |a: [f32; 3], b: [f32; 3]| (0..3).any(|k| (a[k] - b[k]).abs() > NEWS_M);
    let differs =
        changed(before.pos_world, now.pos_world) || changed(before.half_extents, now.half_extents);
    // On a belt a thing never comes to rest; one that somebody moves by hand soon does.
    moves(&before) || (differs && !moves(&now))
}

/// Steps whose result must still hold after `done` steps: the latest one for each object, except the
/// object the next step moves anyway (it is picked up from wherever it is now).
fn standing(steps: &[Step], done: usize) -> impl Iterator<Item = usize> + '_ {
    (0..done).filter(move |&i| {
        steps[i + 1..steps.len().min(done + 1)]
            .iter()
            .all(|later| later.object != steps[i].object)
    })
}

/// Faster than this a thing is on its way somewhere, for example on a belt (m/s).
const MOVING_M_S: f32 = 0.01;
/// Tries in a row for a thing on the move before another step goes first.
const TRIES_ON_THE_MOVE: u32 = 2;

impl Step {
    /// Whether it makes no difference which of the two is done first.
    pub fn is_independent_of(&self, other: &Self) -> bool {
        let needs = |s: &Self, key| match s.goal {
            Goal::On(o) | Goal::In(o) => o == key,
            Goal::At(_) => false,
        };
        // Two things that go onto the same one may be a stack.
        let same_base = matches!((self.goal, other.goal), (Goal::On(x), Goal::On(y)) if x == y);
        self.object != other.object
            && !needs(self, other.object)
            && !needs(other, self.object)
            && !same_base
    }
}

/// Whether `step` goes before the repair of `undone`: its thing is on the way out of reach, and what lies still waits.
fn is_urgent(
    step: &Step,
    undone: &Step,
    believed: impl Fn(ObjectKey) -> Option<ObjectSlot>,
) -> bool {
    let moves =
        |key| believed(key).is_some_and(|o| o.vel_world[0].hypot(o.vel_world[1]) > MOVING_M_S);
    moves(step.object) && !moves(undone.object) && step.is_independent_of(undone)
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

/// Whether the cameras showed the thing of step `i` itself since `since_ns`. What fills its place may be
/// something else: a person took a block from the one below it, and the robot saw that one and said that it was done.
/// What is plugged in or has another thing on it cannot be seen whole; then it is enough that nothing speaks against it.
fn is_shown(mem: &WorldMemory, steps: &[Step], i: usize, since_ns: u64) -> bool {
    let key = steps[i].object;
    let covered = steps[i + 1..]
        .iter()
        .any(|s| s.goal == Goal::On(key) || s.goal == Goal::In(key));
    let shown_ns = mem.tracker.shown_ns(key);
    covered || steps[i].op == CommandOp::Insert || shown_ns.is_some_and(|t| t >= since_ns)
}

pub struct TaskRunner<'a> {
    pub kernel: &'a mut ManipulationKernel,
    pub policy: Policy,
    /// Return when a step fails that can wait, instead of trying it again at once.
    pub others_first: bool,
    cloud: PointCloudSoA,
    next_cmd: u64,
}

impl<'a> TaskRunner<'a> {
    pub fn new(kernel: &'a mut ManipulationKernel, policy: Policy) -> Self {
        Self {
            kernel,
            policy,
            others_first: false,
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
        let base = match step.goal {
            Goal::On(b) | Goal::In(b) => b,
            Goal::At(_) => ObjectKey::EMPTY,
        };
        if shared_with(o, base, objects.active_slots()).is_some() {
            return Check::Unknown; // Two names for one body: who knows which one is right?
        }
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

    /// First final result the camera does not confirm. The thing itself must have been seen since `since_ns`.
    fn unconfirmed(
        &mut self,
        backend: &dyn RobotBackend,
        steps: &[Step],
        since_ns: u64,
    ) -> Option<usize> {
        if self.policy == Policy::Once {
            return None;
        }
        standing(steps, steps.len()).find(|&i| {
            self.check(backend, &steps[i]) != Check::Holds
                || !is_shown(&self.kernel.mem, steps, i, since_ns)
        })
    }

    /// Whether the first of these steps, which just failed, is better tried again after the next one. A thing at rest
    /// stays where it is, and the other step may even make room for it. A thing on the move may soon be out of reach.
    fn can_wait(&self, open: &[Step], tries: u32) -> bool {
        let [failed, next, ..] = open else {
            return false;
        };
        if self.kernel.held.is_some() {
            return false;
        }
        let slot = self.kernel.mem.objects.get(failed.object);
        let in_the_way = slot.is_some_and(|o| match next.goal {
            Goal::At(p) => {
                let reach = 2.0 * o.half_extents[0].hypot(o.half_extents[1]) + AT_TOL_M;
                (o.pos_world[0] - p[0]).hypot(o.pos_world[1] - p[1]) < reach
            }
            _ => false,
        });
        let moves = slot.is_some_and(|o| o.vel_world[0].hypot(o.vel_world[1]) > MOVING_M_S);
        self.others_first
            && failed.is_independent_of(next)
            && !in_the_way
            && (!moves || tries >= TRIES_ON_THE_MOVE)
    }

    /// Hold still and look for a while, and longer if a thing of the steps does not show.
    fn watch(&mut self, backend: &mut dyn RobotBackend, steps: &[Step]) {
        let start_ns = backend.state().timestamp_ns;
        loop {
            let before = backend.state().timestamp_ns;
            let shown = |i| is_shown(&self.kernel.mem, steps, i, start_ns);
            let enough = before >= start_ns + WATCH_NS && standing(steps, steps.len()).all(shown);
            if enough || before >= start_ns + LONGEST_WATCH_NS {
                return;
            }
            self.kernel.look(backend);
            if backend.state().timestamp_ns == before {
                return; // Time stands still: nothing new can be seen.
            }
        }
    }

    /// What is believed about the things that decide whether a step is possible. A thing in the hand is not one.
    fn beliefs(&self, step: &Step) -> Beliefs {
        let held = self.kernel.held.map(|h| h.key);
        let base = match step.goal {
            Goal::On(o) | Goal::In(o) => Some(o),
            Goal::At(_) => None,
        };
        let believed = |key: ObjectKey| (key, self.kernel.mem.objects.get(key).copied());
        let object = (held != Some(step.object)).then_some(step.object);
        [object.map(believed), base.map(believed)]
    }

    /// Hold still and look until something is new about one of the things, which were believed to be `before`. Returns
    /// the time that is left of `patience_ns`.
    fn wait_for_news(
        &mut self,
        backend: &mut dyn RobotBackend,
        before: &Beliefs,
        patience_ns: u64,
    ) -> u64 {
        let start_ns = backend.state().timestamp_ns;
        loop {
            let now_ns = backend.state().timestamp_ns;
            let left = patience_ns.saturating_sub(now_ns - start_ns);
            let objects = &self.kernel.mem.objects;
            let is_new = |(key, was): &(ObjectKey, Option<ObjectSlot>)| {
                is_news(*was, objects.get(*key).copied())
            };
            let nothing = before.iter().all(Option::is_none);
            if left == 0 || nothing || before.iter().flatten().any(is_new) {
                return left;
            }
            self.kernel.look(backend);
            if backend.state().timestamp_ns == now_ns {
                return left; // Time stands still: nothing new can be seen.
            }
        }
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
        self.run_from(backend, steps, 0, log)
    }

    /// The same if the first `done` steps are finished already. They are watched like all finished work.
    pub fn run_from(
        &mut self,
        backend: &mut dyn RobotBackend,
        steps: &[Step],
        mut done: usize,
        log: &mut dyn FnMut(u64, Event),
    ) -> TaskReport {
        let mut report = TaskReport {
            finished: false,
            stuck_at: None,
            done,
            can_wait: false,
            last_fault: SafetyFault::NONE,
            commands: 0,
            repairs: 0,
        };
        let budget = COMMANDS_PER_STEP * steps.len() as u32;
        let mut tries = vec![0u32; steps.len()];
        let mut looks = 0;
        let mut watched_ns = 0;
        // What was believed when the last try of a step was refused, and the patience that is left for each step.
        let mut refused: Option<(usize, Beliefs)> = None;
        let mut patience = vec![PATIENCE_NS; steps.len()];
        let mut watched = steps.is_empty() || self.policy == Policy::Once;
        loop {
            let undone = match self.policy {
                Policy::Once => None,
                Policy::CheckAndRepair => {
                    let kept: Vec<usize> = standing(steps, done).collect();
                    kept.into_iter()
                        .find(|&i| self.check(backend, &steps[i]) == Check::Violated)
                        .filter(|&i| {
                            let objects = &self.kernel.mem.objects;
                            !steps.get(done).is_some_and(|s| {
                                is_urgent(s, &steps[i], |key| objects.get(key).copied())
                            })
                        })
                }
            };
            let current = match undone {
                Some(i) => {
                    log(backend.state().timestamp_ns, Event::Undone { step: i });
                    report.repairs += 1;
                    i
                }
                None if done == steps.len() && !watched => {
                    watched_ns = backend.state().timestamp_ns;
                    self.watch(backend, steps);
                    watched = true;
                    continue;
                }
                None if done == steps.len() => {
                    // "Not seen to be wrong" is not "seen to be right".
                    let unseen = self.unconfirmed(backend, steps, watched_ns);
                    if unseen.is_some() && looks < FINAL_LOOKS {
                        looks += 1;
                        if let Err(f) = self.kernel.retreat(backend, steps[done - 1].object)
                            && is_fatal(f.kind)
                        {
                            report.last_fault = f;
                            report.stuck_at = unseen;
                            return report;
                        }
                        watched = false;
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
            if let Some((step, before)) = refused.take()
                && step == current
            {
                patience[current] = self.wait_for_news(backend, &before, patience[current]);
            }
            tries[current] += 1;
            report.commands += 1;
            watched = false;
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
            let started = backend.state().timestamp_ns;
            let result = self.command(backend, &steps[current]);
            let now = backend.state().timestamp_ns;
            // What was lost must first be seen again, however long the hand was under way.
            let lost = matches!(result, Err(f) if f.kind == FaultKind::TrackingLost);
            let at_once = result.is_err() && now - started < AT_ONCE_NS;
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
                // What missed its opening may not be able to stand by itself. It is tried again from the hand.
                let keep = in_hand
                    && steps[current].op == CommandOp::Insert
                    && tries[current] < TRIES_PER_STEP
                    && report.commands < budget;
                let freed = match keep {
                    true => Ok(()),
                    false => self.kernel.set_down(backend),
                };
                put_down = in_hand && !keep && freed.is_ok();
                if (lost || at_once) && !put_down {
                    refused = Some((current, self.beliefs(&steps[current])));
                }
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
                    report.done = done;
                }
                tries[current] = 0;
                continue;
            }
            if result.is_ok() {
                log(now, Event::NotConfirmed { step: current });
            }
            if current == done && self.can_wait(&steps[done..], tries[current]) {
                report.stuck_at = Some(current);
                report.can_wait = true;
                return report;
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

    #[test]
    fn only_steps_that_do_not_need_each_other_change_places() {
        let [a, b, tray] = ["a", "b", "tray"].map(|n| ObjectKey::from_label(n, 1));
        let step = |object, goal| Step {
            op: CommandOp::Carry,
            object,
            goal,
        };
        let swaps = |x: Step, y: Step| x.is_independent_of(&y) && y.is_independent_of(&x);
        let into = |o| step(o, Goal::In(tray));
        let away = |o| step(o, Goal::At([0.0; 3]));
        assert!(swaps(into(a), into(b)), "two things for one box");
        assert!(!swaps(into(a), away(a)), "one thing");
        assert!(!swaps(away(a), step(b, Goal::On(a))), "a stack");
        assert!(!swaps(away(tray), into(a)), "the box first");
    }

    #[test]
    fn what_rides_away_goes_before_the_repair_of_what_lies_still() {
        let [rides, rides_too, lies, tray] =
            ["a", "b", "c", "tray"].map(|n| ObjectKey::from_label(n, 1));
        let into = |object| Step {
            op: CommandOp::Carry,
            object,
            goal: Goal::In(tray),
        };
        let believed = |key| {
            let speed = if key == lies { 0.0 } else { 0.02 };
            Some(ObjectSlot {
                vel_world: [0.0, -speed, 0.0],
                ..Default::default()
            })
        };
        assert!(is_urgent(&into(rides), &into(lies), believed));
        assert!(!is_urgent(&into(lies), &into(rides), believed));
        assert!(!is_urgent(&into(rides), &into(rides_too), believed));
        let onto_it = Step {
            goal: Goal::On(lies),
            ..into(rides)
        };
        assert!(!is_urgent(&onto_it, &into(lies), believed), "it needs it");
    }

    #[test]
    fn a_refused_step_is_tried_again_only_when_something_changed() {
        let slot = |x: f32, visibility: VisibilityState, speed: f32| {
            Some(ObjectSlot {
                pos_world: [x, 0.0, 0.02],
                half_extents: [0.02; 3],
                vel_world: [speed, 0.0, 0.0],
                visibility: visibility as u8,
                ..Default::default()
            })
        };
        let (seen, lost) = (VisibilityState::Visible, VisibilityState::TrackingLost);
        let still = slot(0.5, seen, 0.0);
        assert!(!is_news(still, still));
        assert!(!is_news(still, slot(0.5, lost, 0.0)));
        assert!(is_news(still, slot(0.6, seen, 0.0)), "it was moved");
        assert!(!is_news(still, slot(0.6, seen, 0.1)), "it is being moved");
        assert!(is_news(slot(0.5, lost, 0.0), still), "it came back");
        let belt = slot(0.5, seen, 0.05);
        assert!(is_news(belt, belt), "it never waits");
    }

    /// Something else may fill the place of a thing: only a picture of the thing itself shows that the work is done.
    #[test]
    fn a_result_counts_only_if_the_thing_itself_was_seen() {
        let cfg = SpatialConfig::derive_from_sensor(0.004, 0.001, 0.002, 0.024, 400_000_000);
        let mem = WorldMemory::new(cfg.expect("valid"));
        let [block, other] = ["block", "other"].map(|n| ObjectKey::from_label(n, 1));
        let step = |op, object, goal| Step { op, object, goal };
        let put = step(CommandOp::Carry, block, Goal::At([0.0; 3]));
        assert!(!is_shown(&mem, &[put], 0, 0), "never seen");
        let onto_it = step(CommandOp::Carry, other, Goal::On(block));
        assert!(is_shown(&mem, &[put, onto_it], 0, 0), "covered on purpose");
        let plugged = step(CommandOp::Insert, block, Goal::On(other));
        assert!(is_shown(&mem, &[plugged], 0, 0), "the hand felt it");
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
