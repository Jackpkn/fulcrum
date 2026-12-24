//! Today's system: a planner's request carried out by the existing kernel and task runner.

use crate::task::{Order, Pointed, Request, SortOrder, To};
use crate::world::Workcell;
use fulcrum_control::ManipulationKernel;
use fulcrum_control::task::{Check, Event, Goal, Policy, Step, TaskRunner};
use fulcrum_memory::WorldMemory;
use fulcrum_mujoco::default_kernel_config;
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{CommandOp, CommandPacket, ObjectKey};
use serde::Serialize;

/// Somebody points at the middle of a thing. What is seen of it may have its middle this far away, and farther by this
/// share of its half length, since a part may be hidden. Farther off it is a neighbour, or several things in one.
const POINT_TOL_M: f64 = 0.012;
const POINT_SHARE: f64 = 0.25;
/// Pictures taken before a thing that was pointed at counts as not there.
const LOOKS: usize = 6;
const RUN_SEED: u64 = 7;
const WALL_EDGE_M: f64 = 0.015;

#[derive(Clone, Debug, Default, Serialize)]
pub struct Report {
    /// The system believes it is finished.
    pub claimed: bool,
    pub commands: u32,
    pub notes: Vec<(f64, String)>,
}

impl Report {
    fn note(&mut self, world: &dyn Workcell, text: impl Into<String>) {
        self.notes.push((world.time_s(), text.into()));
    }
}

/// Something that can be asked to do a request.
pub trait Solver: Sync {
    fn name(&self) -> &'static str;
    fn solve(&self, world: &mut dyn Workcell, request: &Request) -> Result<Report, String>;
}

pub struct Baseline;

impl Solver for Baseline {
    fn name(&self) -> &'static str {
        "baseline"
    }

    fn solve(&self, world: &mut dyn Workcell, request: &Request) -> Result<Report, String> {
        let cfg = default_kernel_config(world.spec().clone())?;
        let mut hands = Hands {
            kernel: ManipulationKernel::new(cfg, RUN_SEED)?,
            cloud: PointCloudSoA::with_capacity(8192),
            report: Report::default(),
        };
        match request {
            Request::Unsupported(why) => hands.report.note(world, *why),
            Request::Steps { things, steps } => hands.steps(world, things, steps),
            Request::Sort(order) => hands.sort(world, order),
        }
        Ok(hands.report)
    }
}

struct Hands {
    kernel: ManipulationKernel,
    cloud: PointCloudSoA,
    report: Report,
}

/// A cluster nobody has named yet.
struct Seen {
    id: u32,
    at: [f64; 2],
    top_m: f64,
    half: [f64; 3],
}

impl Seen {
    /// Whether the pointed-at place is the middle of this thing.
    fn is_at(&self, p: [f64; 2]) -> bool {
        gap(self.at, p) <= POINT_SHARE * self.half[0].max(self.half[1]) + POINT_TOL_M
    }

    /// Wider than an open hand: for a thing that is to be carried this is it together with a neighbour, and what is
    /// named now might turn out to be the neighbour.
    fn is_too_wide(&self, widest_m: f64) -> bool {
        2.0 * self.half[0].min(self.half[1]) >= widest_m
    }

    /// A thing in the box that a hand can take. The box's own walls are long or lie at its edge.
    fn is_thing_in(&self, (centre, half): ([f64; 2], [f64; 2]), widest_m: f64) -> bool {
        let inner = half.map(|h| h - WALL_EDGE_M);
        within(self.at, (centre, inner))
            && 2.0 * self.half[0].min(self.half[1]) < widest_m
            && self.half[0].max(self.half[1]) < widest_m
    }
}

fn unnamed(mem: &WorldMemory) -> Vec<Seen> {
    mem.clusters
        .iter()
        .filter(|c| c.tagged_key.is_empty())
        .map(|c| Seen {
            id: c.cluster_id,
            at: [c.centroid[0].into(), c.centroid[1].into()],
            top_m: f64::from(c.centroid[2] + c.half_extents[2]),
            half: c.half_extents.map(f64::from),
        })
        .collect()
}

fn gap(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn within(p: [f64; 2], (c, h): ([f64; 2], [f64; 2])) -> bool {
    (0..2).all(|i| (p[i] - c[i]).abs() <= h[i])
}

impl Hands {
    fn look(&mut self, world: &dyn Workcell) -> Vec<Seen> {
        world.perceive_into_memory(&mut self.kernel.mem, &mut self.cloud);
        unnamed(&self.kernel.mem)
    }

    fn name_cluster(
        &mut self,
        world: &mut dyn Workcell,
        id: u32,
        label: &str,
        container: bool,
    ) -> Option<ObjectKey> {
        let key = ObjectKey::from_label(label, 1);
        let mut tag = CommandPacket {
            op: CommandOp::TagObject as u32,
            primary: key,
            secondary: ObjectKey::new(0, id),
            is_container: container.into(),
            ..Default::default()
        };
        let bytes = label.as_bytes();
        let n = bytes.len().min(tag.label.len());
        tag.label[..n].copy_from_slice(&bytes[..n]);
        (self.kernel.execute_command(world, tag, None).ok == 1).then_some(key)
    }

    fn find(&mut self, world: &mut dyn Workcell, thing: &Pointed) -> Option<ObjectKey> {
        let widest = world.spec().gripper_max_width_m;
        for _ in 0..LOOKS {
            let seen = self.look(world);
            let best = seen
                .iter()
                .min_by(|a, b| gap(a.at, thing.at).total_cmp(&gap(b.at, thing.at)))
                .filter(|s| s.is_at(thing.at))
                .filter(|s| thing.container || !s.is_too_wide(widest));
            let named =
                best.and_then(|b| self.name_cluster(world, b.id, &thing.name, thing.container));
            if named.is_some() {
                return named;
            }
            // One picture may miss it: noise, or two things seen as one.
            self.kernel.look(world);
        }
        None
    }

    fn steps(&mut self, world: &mut dyn Workcell, things: &[Pointed], orders: &[Order]) {
        let mut keys = Vec::new();
        for t in things {
            match self.find(world, t) {
                Some(k) => keys.push((t.name.as_str(), k)),
                None => self.report.note(world, format!("cannot see {}", t.name)),
            }
        }
        let key = |n: &str| keys.iter().find(|k| k.0 == n).map(|k| k.1);
        let steps: Vec<Step> = orders
            .iter()
            .filter_map(|o| {
                let goal = match &o.to {
                    To::Spot(p) => Goal::At(p.map(|v| v as f32)),
                    To::Thing(t) => Goal::On(key(t)?),
                    To::Into(t) => Goal::In(key(t)?),
                };
                Some(Step {
                    op: o.op,
                    object: key(&o.thing)?,
                    goal,
                })
            })
            .collect();
        let mut all_done = !steps.is_empty() && steps.len() == orders.len();
        // A step that keeps failing is left out and the rest of the work goes on.
        let mut rest = &steps[..];
        let mut left_out = Vec::new();
        while !rest.is_empty() && !world.out_of_time() {
            let stuck = self.run(world, rest, steps.len() - rest.len());
            all_done &= stuck.is_none();
            rest = stuck.map_or(&[], |i| {
                left_out.push(steps.len() - rest.len() + i);
                &rest[i + 1..]
            });
        }
        if !left_out.is_empty() {
            self.restore(world, &steps, &left_out);
        }
        self.report.claimed = all_done && !world.out_of_time();
    }

    /// Leaving a step out makes the runner forget what was finished before it: look at that once more.
    fn restore(&mut self, world: &mut dyn Workcell, steps: &[Step], left_out: &[usize]) {
        for (i, step) in steps.iter().enumerate() {
            let replaced = steps[i + 1..].iter().any(|s| s.object == step.object);
            if replaced || left_out.contains(&i) || world.out_of_time() {
                continue;
            }
            let mut runner = TaskRunner::new(&mut self.kernel, Policy::CheckAndRepair);
            if runner.check(world, step) == Check::Violated {
                self.report
                    .note(world, format!("step {} was undone", i + 1));
                self.run(world, &[*step], i);
            }
        }
    }

    /// Returns the step that could not be finished. `before` steps of the job came earlier.
    fn run(&mut self, world: &mut dyn Workcell, steps: &[Step], before: usize) -> Option<usize> {
        let start = world.time_s();
        let t0 = world.state().timestamp_ns;
        let mut notes = Vec::new();
        let result = TaskRunner::new(&mut self.kernel, Policy::CheckAndRepair).run(
            world,
            steps,
            &mut |t, e| {
                let s = start + t.saturating_sub(t0) as f64 / 1e9;
                notes.push((s, describe(&e, before)));
            },
        );
        self.report.notes.extend(notes);
        self.report.commands += result.commands;
        if result.finished {
            None
        } else {
            Some(result.stuck_at.unwrap_or(steps.len() - 1))
        }
    }

    /// Look, take any thing out of the box, put it where its thickness says, look again.
    fn sort(&mut self, world: &mut dyn Workcell, order: &SortOrder) {
        let trays = [&order.thin, &order.thick].map(|t| self.find(world, t));
        let [Some(thin_tray), Some(thick_tray)] = trays else {
            self.report.note(world, "cannot see both trays");
            return;
        };
        let widest = world.spec().gripper_max_width_m;
        let mut left = Vec::new();
        for i in 0..order.at_most {
            if world.out_of_time() {
                return;
            }
            let seen = self.look(world);
            let takeable = seen.iter().filter(|s| s.is_thing_in(order.from, widest));
            let Some(thing) = takeable.max_by(|a, b| a.top_m.total_cmp(&b.top_m)) else {
                break;
            };
            let thin = thing.half.iter().fold(f64::MAX, |a, b| a.min(*b));
            let thick = 2.0 * thin > order.thickness_m;
            let tray = if thick { thick_tray } else { thin_tray };
            let label = format!("found_{i}");
            let Some(object) = self.name_cluster(world, thing.id, &label, false) else {
                continue;
            };
            let step = Step {
                op: CommandOp::Carry,
                object,
                goal: Goal::In(tray),
            };
            if self.run(world, &[step], i).is_some() {
                left.push((i, step));
            }
        }
        // Things that were stuck may be free now that others are gone.
        left.retain(|(i, step)| world.out_of_time() || self.run(world, &[*step], *i).is_some());
        let still_full = self
            .look(world)
            .iter()
            .any(|s| s.is_thing_in(order.from, widest));
        self.report.claimed = left.is_empty() && !still_full && !world.out_of_time();
        if still_full {
            self.report.note(world, "something is left in the box");
        }
    }
}

fn describe(e: &Event, before: usize) -> String {
    match e {
        Event::Start { step, attempt } => format!("step {} try {attempt}", before + step + 1),
        Event::Fault { step, fault } => {
            format!(
                "step {} fault {:?} (code {}, {:.3} against {:.3})",
                before + step + 1,
                fault.kind,
                fault.link_or_code,
                fault.metric_a,
                fault.metric_b
            )
        }
        Event::NotConfirmed { step } => format!("step {} not confirmed", before + step + 1),
        Event::Undone { step } => format!("step {} undone", before + step + 1),
        Event::Done { step } => format!("step {} done", before + step + 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_neighbour_is_not_the_thing_that_was_pointed_at() {
        let can = Seen {
            id: 1,
            at: [0.540, 0.100],
            top_m: 0.078,
            half: [0.022, 0.022, 0.009],
        };
        assert!(can.is_at([0.552, 0.110]), "pointed at it, a little off");
        assert!(!can.is_at([0.554, 0.061]), "pointed at what lies beside it");
        // A cube seen as one with the ball beside it: the hand once brought the ball.
        let both = Seen {
            at: [0.4966, 0.0240],
            half: [0.060, 0.032, 0.028],
            ..can
        };
        assert!(!both.is_at([0.469, 0.042]), "pointed at one end of it");
    }
}
