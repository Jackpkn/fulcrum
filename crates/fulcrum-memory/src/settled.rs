//! Where a thing is, from many pictures instead of the last one.
//!
//! Every picture gives a slightly different place, turn and size, and a hand in the way gives a wrong one. The last
//! looks at each thing are kept. While they show no motion the middle one of them (the median) is believed, so noise
//! averages out and a few bad looks change nothing. A thing that moves is where it was seen last, with the speed
//! that the looks show together.
//!
//! Sizes do not change, so they are learned from the first good looks, whatever the thing does meanwhile. The
//! single picture in which it was named may have shown half of it, or a piece of its neighbour as well.

use crate::registry::rotate_vec_by_quat;
use crate::tracker::partial::{MAX_MISSED_M, completed, toppled};
use crate::tracker::{ObservedCluster, sort3_extents_desc};
use fulcrum_types::{ObjectKey, ObjectSlot, VisibilityState};
use std::collections::VecDeque;
use std::f32::consts::{FRAC_PI_2, PI};

const MOST_LOOKS: usize = 24;
const LONGEST_NS: u64 = 2_000_000_000;
/// Looks needed before anything is concluded from them.
const FEWEST_LOOKS: usize = 4;
/// Two looks in a row farther than this from the rest: the thing was moved (m).
const MOVED_M: f32 = 0.008;
/// Drift over all looks that is certainly motion: this many standard errors, and at least this much.
const SIGMAS: f32 = 4.0;
const DRIFT_M: f32 = 0.002;
const DRIFT_RAD: f32 = 0.05;
/// Speed is remembered for the time out of view if so many whole looks show it, over at least this way (m).
const FEWEST_FOR_SPEED: usize = 6;
const WAY_M: f32 = 0.004;
/// A thing not seen whole is taken to move on for so long (ns), and so far (m).
const MOVES_ON_NS: u64 = 4_000_000_000;
const MOVES_ON_M: f32 = 0.12;
/// A body this much longer than wide shows which way it points.
const LONG: f32 = 1.2;

#[derive(Clone, Copy, Debug)]
struct Look {
    at_ns: u64,
    pos: [f32; 3],
    yaw: f32,
    half: [f32; 3],
    /// All of the thing was in view.
    whole: bool,
}

fn yaw_of(slot: &ObjectSlot) -> Option<f32> {
    let up = rotate_vec_by_quat(slot.quat_world, [0.0, 0.0, 1.0]);
    let x = rotate_vec_by_quat(slot.quat_world, [1.0, 0.0, 0.0]);
    (up[2] > 0.995).then(|| x[1].atan2(x[0]))
}

/// The same box, described with the turn nearest to `yaw`.
fn turned_towards(look: Look, yaw: f32, half: [f32; 3]) -> Look {
    let long = |h: [f32; 3]| h[0].max(h[1]) > LONG * h[0].min(h[1]);
    let quarter = if long(look.half) && long(half) {
        (look.half[0] > look.half[1]) != (half[0] > half[1])
    } else {
        let off = (look.yaw - yaw).rem_euclid(PI);
        off.min(PI - off) > 0.25 * PI
    };
    let (y, h) = if quarter {
        let [a, b, c] = look.half;
        (look.yaw + FRAC_PI_2, [b, a, c])
    } else {
        (look.yaw, look.half)
    };
    let off = (y - yaw + FRAC_PI_2).rem_euclid(PI) - FRAC_PI_2;
    Look {
        yaw: yaw + off,
        half: h,
        ..look
    }
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    let n = v.len();
    0.5 * (v[(n - 1) / 2] + v[n / 2])
}

/// The value that a quarter of all lie below. For sides: a fringe or a neighbour makes them longer, little makes them
/// shorter, since pictures in which a part may be hidden are not used.
fn lower_quarter(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v[(v.len() - 1) / 4]
}

/// Speed (per second) if the values drift more than their scatter explains.
fn drift(points: &[(f32, f32)], least: f32) -> Option<f32> {
    let n = points.len() as f32;
    let mean = |f: &dyn Fn(&(f32, f32)) -> f32| points.iter().map(f).sum::<f32>() / n;
    let (t0, v0) = (mean(&|p| p.0), mean(&|p| p.1));
    let tt = mean(&|p| (p.0 - t0).powi(2)).max(1e-9);
    let slope = mean(&|p| (p.0 - t0) * (p.1 - v0)) / tt;
    let scatter = mean(&|p| (p.1 - v0 - slope * (p.0 - t0)).powi(2)).sqrt();
    let span = points[points.len() - 1].0 - points[0].0;
    let error = scatter * span / (tt * n).sqrt();
    (slope.abs() * span > least.max(SIGMAS * error)).then_some(slope)
}

/// Looks at the size: this many are enough to use it, and after this many it is final.
const ENOUGH_SIZES: usize = 5;
const MOST_SIZES: usize = 30;
/// A thing is at most this many times as large as what was known of it: whoever named it saw a good part of it.
/// Larger clusters are several things, or the box they lie in. Nor is it that many times thinner: what hides a
/// part of a thing leaves a sliver in view, but does not make it one.
const MOST_GROWTH: f32 = 2.5;
/// Nor does one side of it grow by more than this share of itself and an edge that was missed: a slab on a block has
/// the same outline as both together, and was once believed as high as both.
const MOST_SIDE_GROWTH: f32 = 0.5;
/// Looks that differ by less than this are as good as many (m).
const SAME_M: f32 = 0.0015;
/// To believe that a thing is smaller than this share of what was known, half of the looks must agree on it (m).
const SHRUNK: f32 = 0.8;
const AGREE_M: f32 = 0.002;

/// The learned value of one side, unless it is much shorter than what was known and the looks do not agree on it:
/// then they are slivers of different width, seen past whatever hides the rest.
fn unless_slivers(known: f32, learned: f32, looks: &[f32]) -> f32 {
    let agree = looks.iter().filter(|l| (*l - learned).abs() < AGREE_M);
    let is_sure = learned >= SHRUNK * known || 2 * agree.count() >= looks.len();
    if is_sure { learned } else { known }
}

/// Narrow half, wide half and half height.
type Size = [f32; 3];

fn size_of(half: [f32; 3]) -> Size {
    [half[0].min(half[1]), half[0].max(half[1]), half[2]]
}

/// What one picture shows of a thing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum View {
    /// Not all of it, or not by itself.
    Part,
    /// All of it, but its sides are not where they should be, so its middle is not exact.
    Whole,
    /// All of it, with its middle here.
    Exact([f32; 3]),
}

#[derive(Default)]
pub struct Settled {
    /// Where each thing was believed to be after the last picture.
    believed: Vec<(ObjectKey, [f32; 3])>,
    things: Vec<(ObjectKey, VecDeque<Look>)>,
    sizes: Vec<(ObjectKey, Vec<Size>)>,
    speeds: Vec<(ObjectKey, Motion)>,
}

/// How a thing moved when it was last seen whole.
#[derive(Clone, Copy, Debug)]
struct Motion {
    /// Horizontal (m/s).
    speed: [f32; 2],
    pos: [f32; 3],
    at_ns: u64,
}

impl Motion {
    /// Whether it can still be trusted: the thing may have stopped since.
    fn goes_on(&self, now_ns: u64) -> bool {
        let gone_for = now_ns.saturating_sub(self.at_ns);
        let way = self.speed[0].hypot(self.speed[1]) * gone_for as f32 * 1e-9;
        gone_for <= MOVES_ON_NS && way <= MOVES_ON_M
    }
}

impl Settled {
    /// Things keep moving while nobody sees them whole. Put them where they should be at `now_ns`, `dt_s` later.
    pub fn move_on(&self, slots: &mut [ObjectSlot], now_ns: u64, dt_s: f32) {
        for slot in slots {
            if slot.visibility == VisibilityState::HeldByGripper as u8 {
                continue;
            }
            let motion = self.motion(slot.key).filter(|m| m.goes_on(now_ns));
            if let Some(m) = motion {
                slot.pos_world[0] += m.speed[0] * dt_s;
                slot.pos_world[1] += m.speed[1] * dt_s;
            }
        }
    }

    fn motion(&self, key: ObjectKey) -> Option<Motion> {
        let found = self.speeds.iter().find(|(k, _)| *k == key);
        found.map(|(_, m)| *m)
    }

    /// Where a thing that is only believed to have moved on was really seen last. It may have stopped there.
    pub fn last_seen_at(&self, key: ObjectKey) -> Option<[f32; 3]> {
        self.motion(key).map(|m| m.pos)
    }

    /// Take in what was seen in the picture of `taken_ns` and put the belief in its place. If a thing was not seen
    /// whole, the place of a moving thing is only where it was expected, and proves nothing. Nor does a place that is
    /// still the belief itself: taken for a look, it once outvoted every real one, and a can on a belt stood still.
    pub fn settle(
        &mut self,
        slots: &mut [ObjectSlot],
        taken_ns: u64,
        view: impl Fn(ObjectKey) -> View,
    ) {
        let known = |k: &ObjectKey| slots.iter().any(|s| s.key == *k);
        self.things.retain(|(k, _)| known(k));
        self.speeds.retain(|(k, _)| known(k));
        let before = std::mem::take(&mut self.believed);
        for slot in slots.iter_mut() {
            let held = slot.visibility == VisibilityState::HeldByGripper as u8;
            let seen =
                slot.visibility == VisibilityState::Visible as u8 && slot.last_seen_ns == taken_ns;
            let i = self.things.iter().position(|(k, _)| *k == slot.key);
            if held {
                if let Some(i) = i {
                    self.things.swap_remove(i);
                }
                self.speeds.retain(|(k, _)| *k != slot.key);
                continue;
            }
            let view = view(slot.key);
            let whole = view != View::Part;
            let is_new = match view {
                View::Exact(at) => {
                    slot.pos_world = at;
                    true
                }
                _ => !before.contains(&(slot.key, slot.pos_world)),
            };
            let lost = slot.visibility == VisibilityState::TrackingLost as u8;
            let mut motion = self
                .motion(slot.key)
                .filter(|m| !lost && m.goes_on(taken_ns));
            let measured = seen && is_new && (whole || motion.is_none());
            let i = i.unwrap_or_else(|| {
                self.things.push((slot.key, VecDeque::new()));
                self.things.len() - 1
            });
            let looks = &mut self.things[i].1;
            if measured && let Some(yaw) = yaw_of(slot) {
                if note(looks, slot, yaw, taken_ns, whole) {
                    motion = None;
                }
                let shown = if whole { seen_speed(looks) } else { None };
                let speed = shown.unwrap_or(motion.map(|m| m.speed));
                motion = speed.map(|speed| Motion {
                    speed,
                    pos: slot.pos_world,
                    at_ns: taken_ns,
                });
            }
            if looks.len() >= FEWEST_LOOKS && measured {
                believe(looks, slot);
            }
            self.speeds.retain(|(k, _)| *k != slot.key);
            if let Some(m) = motion {
                slot.vel_world = [m.speed[0], m.speed[1], 0.0];
                self.speeds.push((slot.key, m));
            } else if !measured {
                slot.vel_world = [0.0; 3];
            }
        }
        self.believed = slots.iter().map(|s| (s.key, s.pos_world)).collect();
    }
}

impl Settled {
    /// A thing was named anew: what was believed about its size may have been another thing's.
    pub fn forget(&mut self, key: ObjectKey) {
        self.things.retain(|(k, _)| *k != key);
        self.sizes.retain(|(k, _)| *k != key);
        self.speeds.retain(|(k, _)| *k != key);
    }

    /// Whether enough was seen of a thing to trust its size.
    pub fn knows(&self, key: ObjectKey) -> bool {
        let Some((_, sizes)) = self.sizes.iter().find(|(k, _)| *k == key) else {
            return false;
        };
        let alike = |a: &Size, b: &Size| (0..3).all(|i| (a[i] - b[i]).abs() < SAME_M);
        sizes.len() >= ENOUGH_SIZES
            || (sizes.len() >= 2 && sizes.iter().all(|s| alike(s, &sizes[0])))
    }

    /// Learn sizes from the clusters of a new picture. A cluster counts for a thing if it covers the thing's middle
    /// and no other known thing's, and if nothing may hide a part of it.
    pub fn learn_sizes(
        &mut self,
        slots: &mut [ObjectSlot],
        clusters: &[ObservedCluster],
        hidden: &[ObjectKey],
    ) {
        let known: Vec<(ObjectKey, [f32; 3])> =
            slots.iter().map(|s| (s.key, s.pos_world)).collect();
        let covers = |c: &ObservedCluster, p: [f32; 3]| {
            let reach = c.half_extents[0].max(c.half_extents[1]);
            (c.centroid[0] - p[0]).hypot(c.centroid[1] - p[1]) < reach
        };
        for slot in slots {
            if slot.visibility != VisibilityState::Visible as u8
                || hidden.contains(&slot.key)
                || yaw_of(slot).is_none()
            {
                continue;
            }
            let known_size = sort3_extents_desc(slot.half_extents);
            let is_its_size = |c: &ObservedCluster| {
                let size = sort3_extents_desc(c.half_extents);
                let (seen, known) = (size_of(c.half_extents), size_of(slot.half_extents));
                let most = |k: usize| (1.0 + MOST_SIDE_GROWTH) * known[k] + MAX_MISSED_M;
                size[0] <= MOST_GROWTH * known_size[0]
                    && MOST_GROWTH * size[2] >= known_size[2]
                    && (0..3).all(|k| seen[k] <= most(k))
            };
            let alone = clusters.iter().find(|c| {
                covers(c, slot.pos_world)
                    && is_its_size(c)
                    && known.iter().all(|(k, p)| *k == slot.key || !covers(c, *p))
            });
            let Some(c) = alone.map(|c| completed(slot, c)) else {
                continue;
            };
            let i = self.sizes.iter().position(|(k, _)| *k == slot.key);
            let i = i.unwrap_or_else(|| {
                self.sizes.push((slot.key, Vec::new()));
                self.sizes.len() - 1
            });
            let sizes = &mut self.sizes[i].1;
            if sizes.last().is_some_and(|s| toppled(*s, slot.half_extents)) {
                // It lies on another side now, so its sizes have changed their meaning.
                sizes.clear();
            }
            if sizes.len() >= MOST_SIZES {
                continue;
            }
            sizes.push(size_of(c.half_extents));
            if sizes.len() >= ENOUGH_SIZES {
                let all = |k: usize| sizes.iter().map(|s| s[k]).collect::<Vec<_>>();
                let was = size_of(slot.half_extents);
                let learned = [lower_quarter(all(0)), lower_quarter(all(1)), median(all(2))];
                let [a, b, h] = [0, 1, 2].map(|k| unless_slivers(was[k], learned[k], &all(k)));
                let along_x = slot.half_extents[0] > slot.half_extents[1];
                slot.half_extents = if along_x { [b, a, h] } else { [a, b, h] };
            }
        }
    }

    /// Where a thing lies still, once enough looks agree on it since `since_ns`.
    pub fn at_rest(&self, slot: &ObjectSlot, since_ns: u64) -> Option<[f32; 2]> {
        let (_, looks) = self.things.iter().find(|(k, _)| *k == slot.key)?;
        let new = looks.iter().filter(|l| l.at_ns > since_ns).count();
        (new >= FEWEST_LOOKS && new == looks.len() && slot.vel_world == [0.0; 3])
            .then_some([slot.pos_world[0], slot.pos_world[1]])
    }

    /// Everything is really this much further than it was seen.
    pub fn shift(&mut self, by: [f32; 2]) {
        for l in self.things.iter_mut().flat_map(|(_, looks)| looks) {
            l.pos = [l.pos[0] + by[0], l.pos[1] + by[1], l.pos[2]];
        }
    }
}

/// Where the earlier looks put the thing at the time of a later one.
fn expected(earlier: &[(f32, f32)], at_s: f32) -> f32 {
    let n = earlier.len() as f32;
    let mean = |f: &dyn Fn(&(f32, f32)) -> f32| earlier.iter().map(f).sum::<f32>() / n;
    let slope = (earlier.len() >= FEWEST_LOOKS).then(|| drift(earlier, DRIFT_M));
    match slope.flatten() {
        Some(v) => mean(&|p| p.1) + v * (at_s - mean(&|p| p.0)),
        None => median(earlier.iter().map(|p| p.1).collect()),
    }
}

/// The speed that whole looks show, `Some(None)` if they show rest, or `None` if there are too few.
fn seen_speed(looks: &VecDeque<Look>) -> Option<Option<[f32; 2]>> {
    let whole: Vec<&Look> = looks.iter().filter(|l| l.whole).collect();
    if whole.len() < FEWEST_FOR_SPEED {
        return None;
    }
    let t = |l: &Look| (l.at_ns - whole[0].at_ns) as f32 * 1e-9;
    let track = |k: usize| whole.iter().map(|l| (t(l), l.pos[k])).collect::<Vec<_>>();
    let v = [0, 1].map(|k| drift(&track(k), DRIFT_M).unwrap_or(0.0));
    let way = v[0].hypot(v[1]) * t(whole[whole.len() - 1]);
    if way > WAY_M {
        Some(Some(v))
    } else {
        // Slow motion takes more looks to show.
        (way == 0.0 || looks.len() >= MOST_LOOKS).then_some(None)
    }
}

/// Add a look. Returns whether it shows that the thing was moved since the earlier ones.
fn note(looks: &mut VecDeque<Look>, slot: &ObjectSlot, yaw: f32, at_ns: u64, whole: bool) -> bool {
    if looks.back().is_some_and(|l| l.at_ns >= at_ns) {
        return false;
    }
    let look = Look {
        at_ns,
        pos: slot.pos_world,
        yaw,
        half: slot.half_extents,
        whole,
    };
    let look = looks
        .front()
        .map_or(look, |first| turned_towards(look, first.yaw, first.half));
    looks.push_back(look);
    while looks.len() > MOST_LOOKS || looks[0].at_ns + LONGEST_NS < at_ns {
        looks.pop_front();
    }
    let n = looks.len();
    if n >= FEWEST_LOOKS {
        let t = |l: &Look| (l.at_ns - looks[0].at_ns) as f32 * 1e-9;
        let track = [0, 1].map(|k| {
            let earlier = looks.iter().take(n - 2);
            earlier.map(|l| (t(l), l.pos[k])).collect::<Vec<_>>()
        });
        let off = |l: &Look, k: usize| l.pos[k] - expected(&track[k], t(l));
        let far = |l: &Look| off(l, 0).hypot(off(l, 1)) > MOVED_M;
        if looks.iter().skip(n - 2).all(far) {
            looks.drain(..n - 2);
            return true;
        }
    }
    false
}

fn believe(looks: &VecDeque<Look>, slot: &mut ObjectSlot) {
    let t0 = looks[0].at_ns;
    let track = |f: &dyn Fn(&Look) -> f32| -> Vec<(f32, f32)> {
        looks
            .iter()
            .map(|l| ((l.at_ns - t0) as f32 * 1e-9, f(l)))
            .collect()
    };
    let middle = |f: &dyn Fn(&Look) -> f32| median(looks.iter().map(f).collect());
    let speed = [0, 1].map(|k| drift(&track(&|l| l.pos[k]), DRIFT_M));
    if speed == [None, None] {
        slot.pos_world = [0, 1, 2].map(|k| middle(&|l| l.pos[k]));
        slot.vel_world = [0.0; 3];
    } else {
        slot.vel_world = [speed[0].unwrap_or(0.0), speed[1].unwrap_or(0.0), 0.0];
    }
    if drift(&track(&|l| l.yaw), DRIFT_RAD).is_none() {
        let half_yaw = 0.5 * middle(&|l| l.yaw);
        slot.quat_world = [half_yaw.cos(), 0.0, 0.0, half_yaw.sin()];
        // The sizes belong to the axes of the middle look, in whatever order they were learned.
        let last = looks[looks.len() - 1].half;
        let [a, b, h] = slot.half_extents;
        let same = (a > b) == (last[0] > last[1]);
        slot.half_extents = if same { [a, b, h] } else { [b, a, h] };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME_NS: u64 = 66_000_000;
    const HALF: [f32; 3] = [0.023, 0.015, 0.036];

    fn seen(pos: [f32; 3], yaw: f32, half: [f32; 3], at_ns: u64) -> ObjectSlot {
        ObjectSlot {
            key: ObjectKey::from_label("thing", 1),
            pos_world: pos,
            quat_world: [(0.5 * yaw).cos(), 0.0, 0.0, (0.5 * yaw).sin()],
            half_extents: half,
            visibility: VisibilityState::Visible as u8,
            last_seen_ns: at_ns,
            ..Default::default()
        }
    }

    /// Repeatable noise between -1 and 1.
    fn noise(i: u64) -> f32 {
        ((i.wrapping_mul(2_654_435_761) >> 7) % 2001) as f32 / 1000.0 - 1.0
    }

    fn whole_if(all: bool) -> View {
        if all { View::Whole } else { View::Part }
    }

    fn run(n: u64, look: impl Fn(u64) -> ObjectSlot) -> ObjectSlot {
        let mut s = Settled::default();
        let mut last = [look(1)];
        for i in 1..=n {
            last = [ObjectSlot {
                last_seen_ns: i * FRAME_NS,
                ..look(i)
            }];
            let at = last[0].pos_world;
            s.settle(&mut last, i * FRAME_NS, |_| View::Exact(at));
        }
        last[0]
    }

    fn yaw_error(slot: &ObjectSlot, yaw: f32) -> f32 {
        let d = (yaw_of(slot).unwrap() - yaw).rem_euclid(PI);
        d.min(PI - d)
    }

    #[test]
    fn many_noisy_looks_give_one_good_pose() {
        let s = run(24, |i| {
            let p = [0.5 + 0.002 * noise(i), 0.1 + 0.002 * noise(i + 99), 0.036];
            seen(p, 1.4 + 0.15 * noise(i + 7), HALF, 0)
        });
        assert!((s.pos_world[0] - 0.5).abs() < 0.0008, "{:?}", s.pos_world);
        assert!(yaw_error(&s, 1.4) < 0.05);
        assert_eq!(s.vel_world, [0.0; 3]);
    }

    #[test]
    fn a_hand_in_the_way_changes_nothing() {
        let s = run(20, |i| match i {
            19.. => seen([0.506, 0.1, 0.036], 0.4, HALF, 0),
            _ => seen([0.5, 0.1, 0.036], 0.0, HALF, 0),
        });
        assert!((s.pos_world[0] - 0.5).abs() < 1e-4 && yaw_error(&s, 0.0) < 1e-3);
    }

    #[test]
    fn the_same_box_described_a_quarter_turn_off_is_the_same_box() {
        let s = run(9, |i| {
            let [a, b, c] = HALF;
            match i % 2 {
                0 => seen([0.5, 0.1, 0.036], 0.2, HALF, 0),
                _ => seen([0.5, 0.1, 0.036], 0.2 - FRAC_PI_2, [b, a, c], 0),
            }
        });
        let long_axis = yaw_of(&s).unwrap()
            + if s.half_extents[0] > s.half_extents[1] {
                0.0
            } else {
                FRAC_PI_2
            };
        let d = (long_axis - 0.2).rem_euclid(PI);
        assert!(d.min(PI - d) < 1e-3, "{long_axis}");
    }

    #[test]
    fn a_thing_that_was_moved_is_believed_at_the_second_look() {
        let at = |i| if i > 10 { 0.55 } else { 0.5 };
        assert_eq!(
            run(12, |i| seen([at(i), 0.1, 0.036], 0.0, HALF, 0)).pos_world[0],
            0.55
        );
    }

    #[test]
    fn the_size_of_the_first_picture_is_not_kept_if_later_ones_differ() {
        let cluster = |half| ObservedCluster {
            centroid: [0.5, 0.1, 0.03],
            half_extents: half,
            quat: None,
            point_count: 50,
            mean_rgb: None,
        };
        let mut s = Settled::default();
        let wrong = [0.066, 0.029, 0.026];
        let mut slot = [seen([0.5, 0.1, 0.03], 0.0, wrong, 0)];
        s.learn_sizes(&mut slot, &[cluster(wrong)], &[]);
        assert!(!s.knows(slot[0].key));
        for i in 0..7 {
            let half = [0.021 + 0.001 * noise(i), 0.022, 0.024];
            s.learn_sizes(&mut slot, &[cluster(half)], &[]);
        }
        assert!(s.knows(slot[0].key));
        assert!(
            slot[0].half_extents[0] < 0.024,
            "{:?}",
            slot[0].half_extents
        );
        // Partly hidden, or one with its neighbour: neither shows its size.
        let before = slot[0].half_extents;
        s.learn_sizes(
            &mut slot,
            &[cluster([0.01; 3])],
            &[ObjectKey::from_label("thing", 1)],
        );
        let other = ObjectSlot {
            key: ObjectKey::from_label("other", 1),
            ..slot[0]
        };
        s.learn_sizes(&mut [slot[0], other], &[cluster([0.09; 3])], &[]);
        assert_eq!(slot[0].half_extents, before);
    }

    /// Noise and shadows at the foot of a thing make it look longer in many pictures, hardly ever shorter.
    #[test]
    fn a_fringe_in_most_pictures_does_not_make_a_thing_longer() {
        let mut s = Settled::default();
        let mut slot = [seen([0.5, 0.1, 0.03], 0.0, HALF, 0)];
        for i in 0..20 {
            let long = if i % 3 == 0 { 0.022 } else { 0.034 };
            let c = ObservedCluster {
                centroid: [0.5, 0.1, 0.03],
                half_extents: [0.021, long, 0.026],
                quat: None,
                point_count: 50,
                mean_rgb: None,
            };
            s.learn_sizes(&mut slot, &[c], &[]);
        }
        let [a, b, _] = slot[0].half_extents;
        assert!(a.max(b) < 0.024, "{a} {b}");
    }

    #[test]
    fn a_thing_on_a_belt_keeps_its_place_and_speed() {
        let x = |i: u64| 0.3 + 0.012 * i as f32 * 0.066;
        let s = run(20, |i| {
            seen([x(i) + 0.0005 * noise(i), 0.1, 0.036], 0.0, HALF, 0)
        });
        assert!((s.pos_world[0] - x(20)).abs() < 0.001);
        assert!((s.vel_world[0] - 0.012).abs() < 0.002, "{:?}", s.vel_world);
    }

    /// A thing on a belt that is seen whole for a while, then only guessed at, then lost from view.
    #[test]
    fn a_belt_thing_out_of_view_moves_on_at_its_speed() {
        const V: f32 = -0.022;
        let y = |i: u64| 0.1 + V * i as f32 * 0.066;
        let mut s = Settled::default();
        let mut slot = [seen([0.5, y(1), 0.036], 0.0, HALF, FRAME_NS)];
        for i in 1..=60 {
            let now = i * FRAME_NS;
            s.move_on(&mut slot, now, 0.066);
            if i <= 30 {
                slot[0] = seen([0.5, y(i) + 0.0005 * noise(i), 0.036], 0.0, HALF, now);
            }
            s.settle(&mut slot, now, |_| whole_if(i <= 30));
        }
        assert!(
            (slot[0].pos_world[1] - y(60)).abs() < 0.004,
            "{:?}",
            slot[0].pos_world
        );
        assert!(
            (slot[0].vel_world[1] - V).abs() < 0.002,
            "{:?}",
            slot[0].vel_world
        );
    }

    /// Every other picture showed a can together with a bit of belt, and the tracker left it where it was believed to
    /// be. The belief stood still for a second and a half, and the hand closed behind the can.
    #[test]
    fn a_belief_is_no_proof_of_itself() {
        const V: f32 = -0.010;
        let y = |i: u64| 0.1 + V * i as f32 * 0.066;
        let mut s = Settled::default();
        let mut slot = [seen([0.5, y(1), 0.036], 0.0, HALF, FRAME_NS)];
        for i in 1..=30 {
            let now = i * FRAME_NS;
            s.move_on(&mut slot, now, 0.066);
            slot[0].last_seen_ns = now;
            let clear = i < 4 || i % 2 == 0;
            let at = [0.5, y(i) + 0.0007 * noise(i), 0.036];
            let view = if clear { View::Exact(at) } else { View::Part };
            s.settle(&mut slot, now, |_| view);
        }
        let [_, at, _] = slot[0].pos_world;
        assert!((at - y(30)).abs() < 0.002, "{at} instead of {}", y(30));
        assert!((slot[0].vel_world[1] - V).abs() < 0.002);
    }

    #[test]
    fn a_thing_taken_off_the_belt_stays_where_it_was_put() {
        let mut s = Settled::default();
        let mut slot = [seen([0.5, 0.1, 0.036], 0.0, HALF, FRAME_NS)];
        for i in 1..=40 {
            let now = i * FRAME_NS;
            s.move_on(&mut slot, now, 0.066);
            let at = if i <= 20 {
                0.1 - 0.0015 * i as f32
            } else {
                0.3
            };
            if i <= 23 {
                slot[0] = seen([0.5, at, 0.036], 0.0, HALF, now);
            }
            s.settle(&mut slot, now, |_| whole_if(i <= 23));
        }
        assert!(
            (slot[0].pos_world[1] - 0.3).abs() < 1e-3,
            "{:?}",
            slot[0].pos_world
        );
    }

    #[test]
    fn a_plug_that_fell_over_is_measured_anew() {
        let mut s = Settled::default();
        let look = |half| ObservedCluster {
            centroid: [0.5, 0.1, 0.03],
            half_extents: half,
            quat: None,
            point_count: 50,
            mean_rgb: None,
        };
        let mut slot = [seen([0.5, 0.1, 0.036], 0.0, HALF, 0)];
        for _ in 0..40 {
            s.learn_sizes(&mut slot, &[look(HALF)], &[]);
        }
        let lying = [0.036, 0.015, 0.023];
        slot[0].half_extents = lying;
        for _ in 0..10 {
            s.learn_sizes(&mut slot, &[look(lying)], &[]);
        }
        assert_eq!(slot[0].half_extents, lying);
    }

    #[test]
    fn a_thing_never_grows_to_the_size_of_its_box() {
        let mut s = Settled::default();
        let mut slot = [seen([0.5, 0.1, 0.036], 0.0, HALF, 0)];
        let blob = ObservedCluster {
            centroid: [0.5, 0.1, 0.04],
            half_extents: [0.115, 0.155, 0.048],
            quat: None,
            point_count: 900,
            mean_rgb: None,
        };
        for _ in 0..40 {
            s.learn_sizes(&mut slot, &[blob], &[]);
        }
        assert_eq!(slot[0].half_extents, HALF);
    }

    /// Slivers of a block between others once made it 12 mm thin, and then a patch of belt had its size.
    #[test]
    fn a_thing_never_shrinks_to_a_sliver() {
        let mut s = Settled::default();
        let mut slot = [seen([0.5, 0.1, 0.022], 0.0, [0.022; 3], 0)];
        for half in [[0.020, 0.006, 0.021], [0.022, 0.014, 0.006]] {
            let sliver = ObservedCluster {
                centroid: [0.5, 0.1, half[2]],
                half_extents: half,
                quat: None,
                point_count: 30,
                mean_rgb: None,
            };
            for _ in 0..40 {
                s.learn_sizes(&mut slot, &[sliver], &[]);
            }
            assert_eq!(slot[0].half_extents, [0.022; 3], "{half:?}");
        }
    }

    #[test]
    fn a_slab_on_a_block_is_not_as_high_as_both() {
        let mut s = Settled::default();
        let mut slot = [seen([0.5, 0.1, 0.080], 0.0, [0.032, 0.026, 0.007], 0)];
        let both = ObservedCluster {
            centroid: [0.5, 0.1, 0.051],
            half_extents: [0.031, 0.026, 0.049],
            quat: None,
            point_count: 90,
            mean_rgb: None,
        };
        for _ in 0..10 {
            s.learn_sizes(&mut slot, &[both], &[]);
        }
        assert_eq!(slot[0].half_extents, [0.032, 0.026, 0.007]);
    }

    /// Beside the open hand five pictures showed five different parts of a can, and it was believed half as wide.
    #[test]
    fn slivers_of_different_width_teach_nothing() {
        let mut s = Settled::default();
        let mut slot = [seen([0.5, 0.1, 0.022], 0.0, [0.021, 0.021, 0.022], 0)];
        for wide in [0.021, 0.010, 0.013, 0.012, 0.016] {
            let part = ObservedCluster {
                centroid: [0.5, 0.1, 0.022],
                half_extents: [0.021, wide, 0.022],
                quat: None,
                point_count: 40,
                mean_rgb: None,
            };
            s.learn_sizes(&mut slot, &[part], &[]);
        }
        let [a, b, _] = slot[0].half_extents;
        assert!(a.min(b) > 0.020, "{a} {b}");
    }

    /// A person pushes a thing quickly, and the arm hides it for good while its place is still "seen" now and then.
    #[test]
    fn a_thing_does_not_move_on_for_ever() {
        let mut s = Settled::default();
        let y = |i: u64| 0.05 * i as f32 * 0.066;
        let mut slot = [seen([0.5, 0.0, 0.036], 0.0, HALF, FRAME_NS)];
        for i in 1..=200 {
            let now = i * FRAME_NS;
            s.move_on(&mut slot, now, 0.066);
            if i <= 12 {
                slot[0] = seen([0.5, y(i), 0.036], 0.0, HALF, now);
            }
            slot[0].last_seen_ns = now;
            s.settle(&mut slot, now, |_| whole_if(i <= 12));
            if i == 20 {
                let at = s.last_seen_at(slot[0].key).unwrap();
                assert!((at[1] - y(12)).abs() < 0.002, "{at:?}");
            }
        }
        assert!(slot[0].pos_world[1] < y(12) + MOVES_ON_M + 0.01);
        assert_eq!(slot[0].vel_world, [0.0; 3]);
    }

    #[test]
    fn a_lost_thing_has_no_speed() {
        let mut s = Settled::default();
        let mut slot = [seen([0.5, 0.0, 0.036], 0.0, HALF, FRAME_NS)];
        for i in 1..=12 {
            slot[0] = seen([0.5, 0.0015 * i as f32, 0.036], 0.0, HALF, i * FRAME_NS);
            s.settle(&mut slot, i * FRAME_NS, |_| View::Whole);
        }
        assert!(slot[0].vel_world[1] > 0.01);
        slot[0].visibility = VisibilityState::TrackingLost as u8;
        s.settle(&mut slot, 13 * FRAME_NS, |_| View::Part);
        assert_eq!(slot[0].vel_world, [0.0; 3]);
    }
}
