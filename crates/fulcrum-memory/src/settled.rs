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
use crate::tracker::ObservedCluster;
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
/// A body this much longer than wide shows which way it points.
const LONG: f32 = 1.2;

#[derive(Clone, Copy, Debug)]
struct Look {
    at_ns: u64,
    pos: [f32; 3],
    yaw: f32,
    half: [f32; 3],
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
/// Looks that differ by less than this are as good as many (m).
const SAME_M: f32 = 0.0015;

/// Narrow half, wide half and half height.
type Size = [f32; 3];

fn size_of(half: [f32; 3]) -> Size {
    [half[0].min(half[1]), half[0].max(half[1]), half[2]]
}

#[derive(Default)]
pub struct Settled {
    things: Vec<(ObjectKey, VecDeque<Look>)>,
    sizes: Vec<(ObjectKey, Vec<Size>)>,
}

impl Settled {
    /// Take in what was seen in the picture of `taken_ns` and put the belief in its place.
    pub fn settle(&mut self, slots: &mut [ObjectSlot], taken_ns: u64) {
        self.things
            .retain(|(k, _)| slots.iter().any(|s| s.key == *k));
        for slot in slots {
            let held = slot.visibility == VisibilityState::HeldByGripper as u8;
            let seen =
                slot.visibility == VisibilityState::Visible as u8 && slot.last_seen_ns == taken_ns;
            let i = self.things.iter().position(|(k, _)| *k == slot.key);
            if held {
                if let Some(i) = i {
                    self.things.swap_remove(i);
                }
                continue;
            }
            let i = i.unwrap_or_else(|| {
                self.things.push((slot.key, VecDeque::new()));
                self.things.len() - 1
            });
            let looks = &mut self.things[i].1;
            if seen && let Some(yaw) = yaw_of(slot) {
                note(looks, slot, yaw, taken_ns);
            }
            if looks.len() >= FEWEST_LOOKS && seen {
                believe(looks, slot);
            }
        }
    }
}

impl Settled {
    /// A thing was named anew: what was believed about its size may have been another thing's.
    pub fn forget(&mut self, key: ObjectKey) {
        self.things.retain(|(k, _)| *k != key);
        self.sizes.retain(|(k, _)| *k != key);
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
            let alone = clusters.iter().find(|c| {
                covers(c, slot.pos_world)
                    && known.iter().all(|(k, p)| *k == slot.key || !covers(c, *p))
            });
            let Some(c) = alone else { continue };
            let i = self.sizes.iter().position(|(k, _)| *k == slot.key);
            let i = i.unwrap_or_else(|| {
                self.sizes.push((slot.key, Vec::new()));
                self.sizes.len() - 1
            });
            let sizes = &mut self.sizes[i].1;
            if sizes.len() >= MOST_SIZES {
                continue;
            }
            sizes.push(size_of(c.half_extents));
            if sizes.len() >= ENOUGH_SIZES {
                let all = |k: usize| sizes.iter().map(|s| s[k]).collect::<Vec<_>>();
                let ([a, b], h) = ([0, 1].map(|k| lower_quarter(all(k))), median(all(2)));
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

fn note(looks: &mut VecDeque<Look>, slot: &ObjectSlot, yaw: f32, at_ns: u64) {
    if looks.back().is_some_and(|l| l.at_ns >= at_ns) {
        return;
    }
    let look = Look {
        at_ns,
        pos: slot.pos_world,
        yaw,
        half: slot.half_extents,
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
        let middle = [0, 1].map(|k| median(looks.iter().take(n - 2).map(|l| l.pos[k]).collect()));
        let far = |l: &Look| (l.pos[0] - middle[0]).hypot(l.pos[1] - middle[1]) > MOVED_M;
        if looks.iter().skip(n - 2).all(far) {
            looks.drain(..n - 2);
        }
    }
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

    fn run(n: u64, look: impl Fn(u64) -> ObjectSlot) -> ObjectSlot {
        let mut s = Settled::default();
        let mut last = [look(1)];
        for i in 1..=n {
            last = [ObjectSlot {
                last_seen_ns: i * FRAME_NS,
                ..look(i)
            }];
            s.settle(&mut last, i * FRAME_NS);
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
}
