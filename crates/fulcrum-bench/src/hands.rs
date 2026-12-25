//! The hands of every planner: they name what is pointed at and carry out its steps with today's kernel.

use crate::baseline::Report;
use crate::pointing::{self, CAMERA, PICTURE};
use crate::task::{Order, Pointed, To};
use crate::world::Workcell;
use fulcrum_control::ManipulationKernel;
use fulcrum_control::task::{Check, Event, Goal, Policy, Step, TaskRunner};
use fulcrum_memory::WorldMemory;
use fulcrum_memory::tracker::ObservedCluster;
use fulcrum_mujoco::default_kernel_config;
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{CommandOp, CommandPacket, ObjectKey, ObjectSlot, UnlabeledCluster};

/// Somebody points at the middle of a thing. What is seen of it may have its middle this far away, and farther by this
/// share of its half length, since a part may be hidden. Farther off it is a neighbour, or several things in one.
const POINT_TOL_M: f64 = 0.012;
const POINT_SHARE: f64 = 0.25;
/// Pictures taken before a thing that was pointed at counts as not there.
const LOOKS: usize = 6;
const RUN_SEED: u64 = 7;
const SAME_PLACE_M: f64 = 0.012;
const SAME_SIZE_M: f64 = 0.02;
/// One camera sees this much less of a side than all together.
const SAME_BODY_M: f64 = 0.007;
const WALL_EDGE_M: f64 = 0.015;

/// Looks, names what was pointed at, and carries out steps with checks and repairs.
pub struct Hands {
    pub kernel: ManipulationKernel,
    cloud: PointCloudSoA,
    names: Vec<(String, ObjectKey)>,
    pub report: Report,
}

/// What to do when an order failed and the hands go on with others. Returns whether somebody else takes care of it;
/// otherwise the hands try it again after the others.
pub type OnStuck<'a> = &'a mut dyn FnMut(&mut Hands, &mut dyn Workcell, &Order) -> bool;

/// The step that failed, counted from 0, and how many were finished.
pub struct Stuck {
    pub at: usize,
    pub done: usize,
    /// It may be tried again after others.
    pub can_wait: bool,
}

/// Place in `order` for a step that has to wait: after all that follow and do not need it. The first `done` are finished.
fn after_others(steps: &[Step], order: &[usize], waiting: usize, done: usize) -> usize {
    let free = |i: &&usize| steps[**i].is_independent_of(&steps[waiting]);
    done + order[done..].iter().take_while(free).count()
}

/// A cluster nobody has named yet.
pub struct Seen {
    pub id: u32,
    pub at: [f64; 2],
    pub top_m: f64,
    pub half: [f64; 3],
    quat: [f32; 4],
}

impl Seen {
    fn new(c: &UnlabeledCluster) -> Self {
        Self {
            id: c.cluster_id,
            at: [c.centroid[0].into(), c.centroid[1].into()],
            top_m: f64::from(c.centroid[2] + c.half_extents[2]),
            half: c.half_extents.map(f64::from),
            quat: c.quat_world,
        }
    }

    pub fn cluster(c: &ObservedCluster) -> Self {
        let half = c.half_extents.map(f64::from);
        Self {
            id: 0,
            at: [c.centroid[0].into(), c.centroid[1].into()],
            top_m: f64::from(c.centroid[2]) + half[2],
            half,
            quat: c.quat.unwrap_or([1.0, 0.0, 0.0, 0.0]),
        }
    }

    /// A named thing as the memory has it.
    pub fn slot(o: &ObjectSlot) -> Self {
        let half = o.half_extents.map(f64::from);
        Self {
            id: 0,
            at: [o.pos_world[0].into(), o.pos_world[1].into()],
            top_m: f64::from(o.pos_world[2]) + half[2],
            half,
            quat: o.quat_world,
        }
    }

    #[cfg(test)]
    pub fn cube(id: u32, at: [f64; 2]) -> Self {
        Self {
            id,
            at,
            top_m: 0.04,
            half: [0.02; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
        }
    }

    /// About the same size.
    pub fn is_like(&self, other: &Self) -> bool {
        (0..3).all(|i| (self.half[i] - other.half[i]).abs() < SAME_SIZE_M)
    }

    /// In about the same place.
    pub fn is_at(&self, other: &Self) -> bool {
        gap(self.at, other.at) < SAME_PLACE_M && (self.top_m - other.top_m).abs() < SAME_PLACE_M
    }

    /// Whether the pointed-at place is the middle of this thing.
    fn has_middle_at(&self, p: [f64; 2]) -> bool {
        gap(self.at, p) <= POINT_SHARE * self.half[0].max(self.half[1]) + POINT_TOL_M
    }

    /// Wider than an open hand: for a thing that is to be carried this is it together with a neighbour, and what is
    /// named now might turn out to be the neighbour.
    fn is_too_wide(&self, widest_m: f64) -> bool {
        2.0 * self.half[0].min(self.half[1]) >= widest_m
    }

    /// Whether both are measurements of one thing and nothing else.
    pub fn is_same_body(&self, other: &Self) -> bool {
        self.is_at(other) && (0..3).all(|i| (self.half[i] - other.half[i]).abs() < SAME_BODY_M)
    }

    fn measured(&self) -> ObservedCluster {
        let [x, y] = self.at;
        ObservedCluster {
            centroid: [x, y, self.top_m - self.half[2]].map(|v| v as f32),
            half_extents: self.half.map(|h| h as f32),
            quat: Some(self.quat),
            point_count: 0,
            mean_rgb: None,
        }
    }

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
        .map(Seen::new)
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

    /// Things that no name belongs to. A name belongs to the nearest thing only, so what stands close to a named
    /// thing is not forgotten.
    pub fn nameless(&self) -> Vec<Seen> {
        let mem = &self.kernel.mem;
        let away = |c: &UnlabeledCluster, o: &ObjectSlot| {
            let d = [0, 1, 2].map(|i| c.centroid[i] - o.pos_world[i]);
            d[0].hypot(d[1]).hypot(d[2])
        };
        let owned: Vec<u32> = mem
            .objects
            .active_slots()
            .iter()
            .filter_map(|o| {
                let own = mem.clusters.iter().filter(|c| c.tagged_key == o.key);
                let nearest = own.min_by(|a, b| away(a, o).total_cmp(&away(b, o)));
                nearest.map(|c| c.cluster_id)
            })
            .collect();
        let free = |c: &&UnlabeledCluster| !owned.contains(&c.cluster_id);
        mem.clusters.iter().filter(free).map(Seen::new).collect()
    }

    /// Name a thing measured by somebody else.
    pub fn name_measured(
        &mut self,
        world: &dyn Workcell,
        name: &str,
        thing: &ObservedCluster,
    ) -> bool {
        let now = world.state().timestamp_ns;
        let key = self.kernel.mem.tag_thing(name, thing, now);
        if let Ok(key) = key {
            self.adopt(name, key);
        }
        key.is_ok()
    }

    /// Name a body that somebody pointed at in a picture. That shows one side of it, in its own light. If the body stands
    /// by itself, what all cameras together measured is better.
    pub fn name_pointed(
        &mut self,
        world: &mut dyn Workcell,
        name: &str,
        body: &ObservedCluster,
    ) -> bool {
        let pointed = Seen::cluster(body);
        let seen = self.seen();
        let same = seen.iter().find(|s| s.is_same_body(&pointed));
        if let Some(key) = same.and_then(|s| self.name_cluster(world, s.id, name, false)) {
            self.adopt(name, key);
            return true;
        }
        self.name_measured(world, name, body)
    }

    /// Give a name to a thing that was watched for a while, even if the last picture missed it.
    pub fn name_seen(&mut self, world: &mut dyn Workcell, name: &str, seen: &Seen, tol_m: f64) {
        let nameless = self.nameless();
        let same = nameless
            .iter()
            .filter(|s| gap(s.at, seen.at) < tol_m && s.is_like(seen))
            .min_by(|a, b| gap(a.at, seen.at).total_cmp(&gap(b.at, seen.at)));
        if let Some(key) = same.and_then(|s| self.name_cluster(world, s.id, name, false)) {
            self.adopt(name, key);
        } else if !self.name_measured(world, name, &seen.measured()) {
            self.report
                .note(world, format!("no room to remember {name}"));
        }
    }

    /// Everything the depth cameras measured in the last picture.
    pub fn cloud(&self) -> &PointCloudSoA {
        &self.cloud
    }

    /// Use `key` for `name` from now on.
    pub fn adopt(&mut self, name: &str, key: ObjectKey) {
        self.names.push((name.into(), key));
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
        let widest = world.spec().gripper_max_width_m;
        for _ in 0..LOOKS {
            let seen = self.look(world);
            if !thing.container
                && let Some(key) = self.find_in_picture(world, thing, widest)
            {
                return Some(key);
            }
            let best = seen
                .iter()
                .min_by(|a, b| gap(a.at, thing.at).total_cmp(&gap(b.at, thing.at)))
                .filter(|s| s.has_middle_at(thing.at))
                .filter(|s| thing.container || !s.is_too_wide(widest));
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

    /// Name what the picture shows as one thing at that place, like a planner that points into the picture.
    fn find_in_picture(
        &mut self,
        world: &mut dyn Workcell,
        thing: &Pointed,
        widest_m: f64,
    ) -> Option<ObjectKey> {
        let photo = world.photo(CAMERA, PICTURE).ok()?;
        let body = pointing::at_place(self, &photo, thing.at)?;
        let seen = Seen::cluster(&body);
        let has_name = |(_, key): &(String, ObjectKey)| {
            let slot = self.kernel.mem.objects.get(*key).map(Seen::slot);
            slot.is_some_and(|s| s.is_at(&seen) && s.is_like(&seen))
        };
        let is_it = seen.has_middle_at(thing.at)
            && !seen.is_too_wide(widest_m)
            && !self.names.iter().any(has_name);
        let named = is_it && self.name_pointed(world, &thing.name, &body);
        named.then(|| self.known(&thing.name)).flatten()
    }

    pub fn steps(&mut self, world: &mut dyn Workcell, things: &[Pointed], orders: &[Order]) {
        self.steps_with(world, things, orders, &mut |_, _, _| false);
    }

    /// `on_stuck` is called whenever a step failed while others are still to be done.
    pub fn steps_with(
        &mut self,
        world: &mut dyn Workcell,
        things: &[Pointed],
        orders: &[Order],
        on_stuck: OnStuck<'_>,
    ) {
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
        // A step that fails lets others go first. One that keeps failing is left out.
        let mut order: Vec<usize> = (0..steps.len()).collect();
        let (mut done, mut waited, mut left_out) = (0, Vec::new(), Vec::new());
        while done < order.len() && !world.out_of_time() {
            let now: Vec<Step> = order.iter().map(|&i| steps[i]).collect();
            let called: Vec<usize> = order.iter().map(|&i| numbers[i]).collect();
            let may_wait = !waited.contains(&order[done]);
            let Some(stuck) = self.run(world, &now, &called, done, may_wait) else {
                break;
            };
            let step = order.remove(stuck.at);
            // Finished work that was undone and could not be repaired is no longer finished.
            done = stuck.done - usize::from(stuck.at < stuck.done);
            let others_left = done < order.len() && !world.out_of_time();
            let taken_over = others_left && on_stuck(self, world, &orders[numbers[step] - 1]);
            if stuck.can_wait && !taken_over {
                waited.push(step);
                order.insert(after_others(&steps, &order, step, done), step);
            } else {
                all_done = false;
                left_out.push(step);
            }
        }
        all_done &= !world.out_of_time();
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
                self.run(world, &[*step], &numbers[i..], 0, false);
            }
        }
    }

    /// Carry out steps of which the first `done` are finished. With `may_wait` a failed step that others can go before
    /// ends the run. Returns where the work ended if it could not be finished. `numbers` are what the steps are called in reports.
    pub fn run(
        &mut self,
        world: &mut dyn Workcell,
        steps: &[Step],
        numbers: &[usize],
        done: usize,
        may_wait: bool,
    ) -> Option<Stuck> {
        let start = world.time_s();
        let t0 = world.state().timestamp_ns;
        let mut notes = Vec::new();
        let mut runner = TaskRunner::new(&mut self.kernel, Policy::CheckAndRepair);
        runner.others_first = may_wait;
        let result = runner.run_from(world, steps, done, &mut |t, e| {
            let s = start + t.saturating_sub(t0) as f64 / 1e9;
            notes.push((s, describe(&e, numbers)));
        });
        self.report.notes.extend(notes);
        self.report.commands += result.commands;
        (!result.finished).then(|| Stuck {
            at: result.stuck_at.unwrap_or(steps.len() - 1),
            done: result.done,
            can_wait: result.can_wait,
        })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thing_is_named_only_by_its_middle() {
        let can = Seen {
            half: [0.03, 0.03, 0.05],
            ..Seen::cube(1, [0.55, 0.112])
        };
        assert!(can.has_middle_at([0.552, 0.110]), "a little off");
        assert!(!can.has_middle_at([0.554, 0.061]), "what lies beside it");
        // A cube seen as one with the ball beside it: the hand once brought the ball.
        let both = Seen {
            half: [0.060, 0.032, 0.028],
            ..Seen::cube(2, [0.4966, 0.0240])
        };
        assert!(!both.has_middle_at([0.469, 0.042]), "one end of it");
    }

    #[test]
    fn a_step_waits_for_all_that_do_not_need_it() {
        let [a, b, c, tray] = ["a", "b", "c", "tray"].map(|n| ObjectKey::from_label(n, 1));
        let into = |object, goal| Step {
            op: CommandOp::Carry,
            object,
            goal,
        };
        let steps = [
            into(a, Goal::In(tray)),
            into(b, Goal::In(tray)),
            into(c, Goal::In(tray)),
            into(c, Goal::On(a)),
        ];
        // `a` failed first: `b` and `c` go before it, but what is to lie on it does not.
        assert_eq!(after_others(&steps, &[1, 2, 3], 0, 0), 2);
        // `b` failed after `a` was finished.
        assert_eq!(after_others(&steps, &[0, 2, 3], 1, 1), 3);
    }

    #[test]
    fn two_things_in_one_are_wider_than_the_hand() {
        let cube = Seen::cube(1, [0.5, 0.0]);
        assert!(!cube.is_too_wide(0.08));
        let both = Seen {
            half: [0.06, 0.045, 0.02],
            ..cube
        };
        assert!(both.is_too_wide(0.08));
    }
}
