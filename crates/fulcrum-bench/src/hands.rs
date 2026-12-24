//! The hands of every planner: they name what is pointed at and carry out its steps with today's kernel.

use crate::baseline::Report;
use crate::task::{Order, Pointed, To};
use crate::world::Workcell;
use fulcrum_control::ManipulationKernel;
use fulcrum_control::task::{Check, Event, Goal, Policy, Step, TaskRunner};
use fulcrum_memory::WorldMemory;
use fulcrum_mujoco::default_kernel_config;
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{CommandOp, CommandPacket, ObjectKey};

/// A pointed-at place and the found thing may differ by this much.
const POINT_TOL_M: f64 = 0.06;
/// Pictures taken before a thing that was pointed at counts as not there.
const LOOKS: usize = 6;
const RUN_SEED: u64 = 7;
const WALL_EDGE_M: f64 = 0.015;

/// Looks, names what was pointed at, and carries out steps with checks and repairs.
pub struct Hands {
    pub kernel: ManipulationKernel,
    cloud: PointCloudSoA,
    names: Vec<(String, ObjectKey)>,
    pub report: Report,
}

/// A cluster nobody has named yet.
pub struct Seen {
    pub id: u32,
    pub at: [f64; 2],
    pub top_m: f64,
    pub half: [f64; 3],
}

impl Seen {
    /// A thing in the box that a hand can take. The box's own walls are long or lie at its edge.
    pub fn is_thing_in(&self, (centre, half): ([f64; 2], [f64; 2]), widest_m: f64) -> bool {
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

pub fn gap(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn within(p: [f64; 2], (c, h): ([f64; 2], [f64; 2])) -> bool {
    (0..2).all(|i| (p[i] - c[i]).abs() <= h[i])
}

impl Hands {
    pub fn new(world: &dyn Workcell) -> Result<Self, String> {
        let cfg = default_kernel_config(world.spec().clone())?;
        Ok(Self {
            kernel: ManipulationKernel::new(cfg, RUN_SEED)?,
            cloud: PointCloudSoA::with_capacity(8192),
            names: Vec::new(),
            report: Report::default(),
        })
    }

    pub fn look(&mut self, world: &dyn Workcell) -> Vec<Seen> {
        world.perceive_into_memory(&mut self.kernel.mem, &mut self.cloud);
        unnamed(&self.kernel.mem)
    }

    pub fn name_cluster(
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

    /// Things without a name in the last picture.
    pub fn seen(&self) -> Vec<Seen> {
        unnamed(&self.kernel.mem)
    }

    pub fn known(&self, name: &str) -> Option<ObjectKey> {
        self.names.iter().find(|k| k.0 == name).map(|k| k.1)
    }

    /// The name given to an object earlier.
    pub fn name_of(&self, key: ObjectKey) -> Option<&str> {
        self.names.iter().find(|k| k.1 == key).map(|k| k.0.as_str())
    }

    pub fn find(&mut self, world: &mut dyn Workcell, thing: &Pointed) -> Option<ObjectKey> {
        if let Some(key) = self.known(&thing.name) {
            if let Some(slot) = self.kernel.mem.objects.get_mut(key)
                && thing.container
            {
                slot.is_container = 1;
            }
            return Some(key);
        }
        for _ in 0..LOOKS {
            let seen = self.look(world);
            let best = seen
                .iter()
                .min_by(|a, b| gap(a.at, thing.at).total_cmp(&gap(b.at, thing.at)))
                .filter(|s| gap(s.at, thing.at) <= POINT_TOL_M);
            let named =
                best.and_then(|b| self.name_cluster(world, b.id, &thing.name, thing.container));
            if let Some(key) = named {
                self.names.push((thing.name.clone(), key));
                return named;
            }
            // One picture may miss it: noise, or two things seen as one.
            self.kernel.look(world);
        }
        None
    }

    pub fn steps(&mut self, world: &mut dyn Workcell, things: &[Pointed], orders: &[Order]) {
        let mut keys = Vec::new();
        for t in things {
            match self.find(world, t) {
                Some(k) => keys.push((t.name.as_str(), k)),
                None => self.report.note(world, format!("cannot see {}", t.name)),
            }
        }
        let key = |n: &str| keys.iter().find(|k| k.0 == n).map(|k| k.1);
        // Steps whose things are not found are left out; the others keep their number.
        let (numbers, steps): (Vec<usize>, Vec<Step>) = orders
            .iter()
            .zip(1..)
            .filter_map(|(o, number)| {
                let goal = match &o.to {
                    To::Spot(p) => Goal::At(p.map(|v| v as f32)),
                    To::Thing(t) => Goal::On(key(t)?),
                    To::Into(t) => Goal::In(key(t)?),
                };
                let step = Step {
                    op: o.op,
                    object: key(&o.thing)?,
                    goal,
                };
                Some((number, step))
            })
            .unzip();
        let mut all_done = !steps.is_empty() && steps.len() == orders.len();
        // A step that keeps failing is left out and the rest of the work goes on.
        let mut rest = &steps[..];
        let mut left_out = Vec::new();
        while !rest.is_empty() && !world.out_of_time() {
            let stuck = self.run(world, rest, &numbers[steps.len() - rest.len()..]);
            all_done &= stuck.is_none();
            rest = stuck.map_or(&[], |i| {
                left_out.push(steps.len() - rest.len() + i);
                &rest[i + 1..]
            });
        }
        if !left_out.is_empty() {
            self.restore(world, &steps, &numbers, &left_out);
        }
        self.report.claimed = all_done && !world.out_of_time();
    }

    /// Leaving a step out makes the runner forget what was finished before it: look at that once more.
    fn restore(
        &mut self,
        world: &mut dyn Workcell,
        steps: &[Step],
        numbers: &[usize],
        left_out: &[usize],
    ) {
        for (i, step) in steps.iter().enumerate() {
            let replaced = steps[i + 1..].iter().any(|s| s.object == step.object);
            if replaced || left_out.contains(&i) || world.out_of_time() {
                continue;
            }
            let mut runner = TaskRunner::new(&mut self.kernel, Policy::CheckAndRepair);
            if runner.check(world, step) == Check::Violated {
                self.report
                    .note(world, format!("step {} was undone", numbers[i]));
                self.run(world, &[*step], &numbers[i..]);
            }
        }
    }

    /// Returns the step that could not be finished. `numbers` are what the steps are called in reports.
    pub fn run(
        &mut self,
        world: &mut dyn Workcell,
        steps: &[Step],
        numbers: &[usize],
    ) -> Option<usize> {
        let start = world.time_s();
        let t0 = world.state().timestamp_ns;
        let mut notes = Vec::new();
        let result = TaskRunner::new(&mut self.kernel, Policy::CheckAndRepair).run(
            world,
            steps,
            &mut |t, e| {
                let s = start + t.saturating_sub(t0) as f64 / 1e9;
                notes.push((s, describe(&e, numbers)));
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
}

fn describe(e: &Event, numbers: &[usize]) -> String {
    match e {
        Event::Start { step, attempt } => format!("step {} try {attempt}", numbers[*step]),
        Event::Fault { step, fault } => {
            format!(
                "step {} fault {:?} (code {}, {:.3} against {:.3})",
                numbers[*step], fault.kind, fault.link_or_code, fault.metric_a, fault.metric_b
            )
        }
        Event::NotConfirmed { step } => format!("step {} not confirmed", numbers[*step]),
        Event::Undone { step } => format!("step {} undone", numbers[*step]),
        Event::Done { step } => format!("step {} done", numbers[*step]),
    }
}
