//! Where a thing may really be, given what closing the hand on it has shown.
//!
//! After a failed grasp the seen pose alone would lead to the same grasp again. So several versions of the thing are
//! kept: a little to each side, a little lower, each with a weight. An attempt that found nothing speaks against
//! every version in which it should have found something, and the next grasp is the one that works in most of what
//! is left. Only pictures and touch are used; new pictures that show the thing elsewhere start it afresh.

use fulcrum_types::ObjectKey;

type V2 = [f64; 2];

/// Error of the cameras (m) and share of the half size by which a seen middle may be wrong.
const SEEN_M: f64 = 0.004;
const SEEN_SHARE: f64 = 0.8;
const DROPS_M: [f64; 3] = [0.0, 0.010, 0.020];
const DROP_WEIGHTS: [f64; 3] = [1.0, 0.5, 0.25];
/// What is left of a version's weight when an attempt speaks against it.
const DOUBT: f64 = 0.1;
/// Seen farther away than this from where it was, everything learned about its place is void (m).
const MOVED_M: f64 = 0.010;
/// The tips reach at least this far below the top, and the open fingers keep this distance to the sides (m).
const GRIP_DEPTH_M: f64 = 0.008;
const SIDE_M: f64 = 0.003;
/// Overlap of pad and thing that still holds (m).
const OVERLAP_M: f64 = 0.004;

/// The thing as it is seen.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub key: ObjectKey,
    pub at: V2,
    pub yaw: f64,
    pub half: V2,
    pub top: f64,
}

/// A hand that closes: where, how it is turned, and how wide it was open.
#[derive(Clone, Copy, Debug)]
pub struct Close {
    pub at: V2,
    /// Direction in which the fingers move.
    pub across: V2,
    pub tip_z: f64,
    pub open: f64,
}

/// One version of the thing: this far from where it is seen, along its own sides, and this much lower.
#[derive(Clone, Copy, Debug)]
struct Version {
    off: V2,
    drop: f64,
    weight: f64,
}

struct Belief {
    seen: Seen,
    versions: Vec<Version>,
}

fn versions(half: V2) -> Vec<Version> {
    let sigma = half.map(|h| SEEN_M + SEEN_SHARE * h);
    let steps = [-2.0, -1.0, 0.0, 1.0, 2.0];
    let mut out = Vec::with_capacity(75);
    for i in steps {
        for j in steps {
            for (drop, w) in DROPS_M.into_iter().zip(DROP_WEIGHTS) {
                let (a, b) = (0.75 * i, 0.75 * j);
                out.push(Version {
                    off: [a * sigma[0], b * sigma[1]],
                    drop,
                    weight: w * (-0.5 * (a * a + b * b)).exp(),
                });
            }
        }
    }
    out
}

/// Whether the closing hand gets hold of this version.
fn holds(seen: &Seen, v: &Version, hand: &Close) -> bool {
    let (s, c) = seen.yaw.sin_cos();
    let sides = [[c, s], [-s, c]];
    let dot = |a: V2, b: V2| a[0] * b[0] + a[1] * b[1];
    let along = [-hand.across[1], hand.across[0]];
    let middle =
        [0, 1].map(|k| seen.at[k] + sides[0][k] * v.off[0] + sides[1][k] * v.off[1] - hand.at[k]);
    let reach = |axis: V2| {
        (0..2)
            .map(|i| dot(sides[i], axis).abs() * seen.half[i])
            .sum::<f64>()
    };
    dot(middle, hand.across).abs() + reach(hand.across) + SIDE_M < 0.5 * hand.open
        && dot(middle, along).abs() + OVERLAP_M < reach(along)
        && hand.tip_z + GRIP_DEPTH_M < seen.top - v.drop
}

#[derive(Default)]
pub struct GraspBeliefs {
    things: Vec<Belief>,
}

impl GraspBeliefs {
    fn find(&self, seen: &Seen) -> Option<&Belief> {
        self.things.iter().find(|b| {
            let d = [0, 1].map(|k| b.seen.at[k] - seen.at[k]);
            b.seen.key == seen.key && d[0].hypot(d[1]) < MOVED_M
        })
    }

    /// Whether an attempt has failed on the thing where it is seen now.
    pub fn has_failed(&self, seen: &Seen) -> bool {
        self.find(seen).is_some()
    }

    /// Nothing was between the fingers.
    pub fn found_nothing(&mut self, seen: Seen, hand: &Close) {
        let mut versions = self
            .find(&seen)
            .map_or_else(|| versions(seen.half), |b| b.versions.clone());
        for v in &mut versions {
            if holds(&seen, v, hand) {
                v.weight *= DOUBT;
            }
        }
        self.forget(seen.key);
        self.things.push(Belief { seen, versions });
    }

    pub fn forget(&mut self, key: ObjectKey) {
        self.things.retain(|b| b.seen.key != key);
    }

    /// Share of the versions, by weight, that this grasp gets hold of.
    pub fn chance(&self, seen: &Seen, hand: &Close) -> f64 {
        let fresh;
        let all = match self.find(seen) {
            Some(b) => &b.versions,
            None => {
                fresh = versions(seen.half);
                &fresh
            }
        };
        let total: f64 = all.iter().map(|v| v.weight).sum();
        let good: f64 = all
            .iter()
            .filter(|v| holds(seen, v, hand))
            .map(|v| v.weight)
            .sum();
        good / total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block() -> Seen {
        Seen {
            key: ObjectKey::from_label("block", 1),
            at: [0.5, 0.1],
            yaw: 0.0,
            half: [0.03, 0.02],
            top: 0.05,
        }
    }

    fn hand(dx: f64, dy: f64, tip_z: f64) -> Close {
        Close {
            at: [0.5 + dx, 0.1 + dy],
            across: [0.0, 1.0],
            tip_z,
            open: 0.08,
        }
    }

    #[test]
    fn at_first_the_middle_is_the_best_place() {
        let b = GraspBeliefs::default();
        let middle = b.chance(&block(), &hand(0.0, 0.0, 0.02));
        for (dx, dy) in [(0.02, 0.0), (-0.02, 0.0), (0.0, 0.012), (0.0, -0.012)] {
            assert!(b.chance(&block(), &hand(dx, dy, 0.02)) < middle);
        }
        assert!(b.chance(&block(), &hand(0.0, 0.0, 0.045)) < 0.1, "too high");
    }

    #[test]
    fn after_an_empty_hand_another_grasp_is_better_than_the_same() {
        let mut b = GraspBeliefs::default();
        let first = hand(0.0, 0.0, 0.03);
        b.found_nothing(block(), &first);
        assert!(b.has_failed(&block()));
        let again = b.chance(&block(), &first);
        let other = [(0.02, 0.0, 0.03), (0.0, 0.0, 0.015), (0.0, 0.015, 0.015)]
            .map(|(x, y, z)| b.chance(&block(), &hand(x, y, z)))
            .into_iter()
            .fold(0.0, f64::max);
        assert!(other > 1.3 * again, "{other} {again}");
    }

    /// The tips were low enough for every height, so only another place is left.
    #[test]
    fn after_a_low_empty_grasp_the_hand_goes_elsewhere() {
        let mut b = GraspBeliefs::default();
        let first = hand(0.0, 0.0, 0.01);
        b.found_nothing(block(), &first);
        let again = b.chance(&block(), &first);
        let beside = b.chance(&block(), &hand(0.03, 0.008, 0.01));
        assert!(beside > again, "{beside} {again}");
    }

    #[test]
    fn a_thing_seen_elsewhere_is_tried_afresh() {
        let mut b = GraspBeliefs::default();
        b.found_nothing(block(), &hand(0.0, 0.0, 0.02));
        let moved = Seen {
            at: [0.53, 0.1],
            ..block()
        };
        assert!(!b.has_failed(&moved));
    }
}
