//! How fast the hand goes along a free path.
//!
//! The controller goes as fast as its target is far. A path is a row of points close together, so a hand that only
//! looks at the next point always believes that it has nearly arrived. Here it looks along the path to where that
//! bends or ends, gets faster and slower smoothly, and never turns a joint faster than it should.

use nalgebra::Vector3;

/// The share of its top speed that a joint is asked for: the rest is left for corrections.
const JOINT_SHARE: f64 = 0.6;
/// Gets faster and slower by this much (m/s²) with an empty hand, and with something in it.
const EMPTY_M_S2: f64 = 2.5;
const FULL_M_S2: f64 = 1.2;
/// The path bends where its direction changes by more than this (cosine of 25 degrees).
const STRAIGHT: f64 = 0.906;
/// Steps shorter than this have no direction (m).
const STEP_M: f64 = 1e-3;

/// One point of the path: where the hand is there, and the joints.
pub(super) struct Knot<'a> {
    pub at: Vector3<f64>,
    pub q: &'a [f64],
}

pub(super) struct Pace {
    /// Way of the hand beyond each point, until the path bends or ends. Nothing if it bends there (m).
    ahead_m: Vec<f64>,
    /// Fastest the hand may go on the way to each point (m/s).
    most_m_s: Vec<f64>,
    /// How far away a target has to be for a speed of 1 m/s (s).
    lag_s: f64,
    accel: f64,
    dt: f64,
    speed: f64,
}

impl Pace {
    /// `joints_rad_s` are the top speeds of the joints.
    pub fn along(
        path: &[Knot<'_>],
        most_m_s: f64,
        joints_rad_s: &[f64],
        lag_s: f64,
        dt: f64,
        is_full: bool,
    ) -> Self {
        Self {
            ahead_m: ahead(path),
            most_m_s: (0..path.len())
                .map(|i| match i.checked_sub(1) {
                    Some(before) => fastest(&path[before], &path[i], joints_rad_s).min(most_m_s),
                    None => most_m_s,
                })
                .collect(),
            lag_s,
            accel: if is_full { FULL_M_S2 } else { EMPTY_M_S2 },
            dt,
            speed: 0.0,
        }
    }

    /// Where the hand should aim now, on its way from `from` to the point `next` of the path, which is at `to`.
    /// Always in that direction, and never nearer than it.
    pub fn aim(&mut self, next: usize, from: Vector3<f64>, to: Vector3<f64>) -> Vector3<f64> {
        let way = to - from;
        let near_m = way.norm();
        if near_m < 1e-9 {
            return to;
        }
        let left_m = near_m + self.ahead_m[next];
        let can_stop = (2.0 * self.accel * left_m).sqrt();
        let want = self.most_m_s[next].min(can_stop).min(left_m / self.lag_s);
        self.speed = want.min(self.speed + self.accel * self.dt);
        from + way * (self.speed * self.lag_s / near_m).max(1.0)
    }
}

fn ahead(path: &[Knot<'_>]) -> Vec<f64> {
    let mut ahead_m = vec![0.0; path.len()];
    // Direction of the way that follows, if it has one.
    let mut onward: Option<Vector3<f64>> = None;
    for i in (0..path.len().saturating_sub(1)).rev() {
        let step = path[i + 1].at - path[i].at;
        if step.norm() >= STEP_M {
            let dir = step.normalize();
            if onward.is_some_and(|d| d.dot(&dir) < STRAIGHT) {
                ahead_m[i + 1] = 0.0;
            }
            onward = Some(dir);
        }
        ahead_m[i] = step.norm() + ahead_m[i + 1];
    }
    ahead_m
}

/// Fastest the hand can go from `a` to `b` without turning a joint too fast.
fn fastest(a: &Knot<'_>, b: &Knot<'_>, joints_rad_s: &[f64]) -> f64 {
    let least_s = (a.q.iter().zip(b.q).zip(joints_rad_s))
        .map(|((x, y), top)| (x - y).abs() / (JOINT_SHARE * top))
        .fold(0.0, f64::max);
    if least_s < 1e-6 {
        return f64::MAX;
    }
    (b.at - a.at).norm() / least_s
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAG_S: f64 = 125.0 / 950.0;
    const MOST: f64 = 0.56;

    fn pace(at: &[[f64; 3]], turn: f64) -> Pace {
        let q: Vec<[f64; 1]> = (0..at.len()).map(|i| [turn * i as f64]).collect();
        let path: Vec<Knot> = at
            .iter()
            .zip(&q)
            .map(|(p, q)| Knot { at: (*p).into(), q })
            .collect();
        Pace::along(&path, MOST, &[2.0], LAG_S, 0.001, false)
    }

    fn line(n: usize) -> Vec<[f64; 3]> {
        (0..n).map(|i| [0.02 * i as f64, 0.0, 0.0]).collect()
    }

    /// Speed the controller makes of the aim after it had a second to get there.
    fn speed(p: &mut Pace, next: usize, from: [f64; 3], to: [f64; 3]) -> f64 {
        let from: Vector3<f64> = from.into();
        for _ in 0..1000 {
            p.aim(next, from, to.into());
        }
        (p.aim(next, from, to.into()) - from).norm() / LAG_S
    }

    #[test]
    fn on_a_long_straight_way_the_hand_gets_as_fast_as_it_may() {
        let at = line(30);
        assert!((speed(&mut pace(&at, 0.0), 1, at[0], at[1]) - MOST).abs() < 1e-6);
    }

    #[test]
    fn it_slows_down_before_the_end_and_before_a_bend() {
        let at = line(4);
        let end = speed(&mut pace(&at, 0.0), 3, [0.05, 0.0, 0.0], at[3]);
        assert!((end * LAG_S - 0.01).abs() < 1e-6, "as near as it is: {end}");
        let mut bent = line(3);
        bent.extend((1..20).map(|i| [0.04, 0.02 * f64::from(i), 0.0]));
        let bend = speed(&mut pace(&bent, 0.0), 2, [0.03, 0.0, 0.0], bent[2]);
        assert!(bend < 0.1, "{bend}");
    }

    #[test]
    fn it_starts_smoothly_but_never_slower_than_without_looking_ahead() {
        let at = line(30);
        let mut p = pace(&at, 0.0);
        let first = p.aim(1, at[0].into(), at[1].into());
        assert!((first - Vector3::from(at[1])).norm() < 1e-9);
        for _ in 0..100 {
            p.aim(1, at[0].into(), at[1].into());
        }
        assert!((p.speed - EMPTY_M_S2 * 0.101).abs() < 1e-6);
    }

    #[test]
    fn a_way_on_which_the_joints_turn_far_is_gone_slowly() {
        let at = line(30);
        // 0.1 rad for every 2 cm.
        let v = speed(&mut pace(&at, 0.1), 1, at[0], at[1]);
        assert!((v - 0.02 * JOINT_SHARE * 2.0 / 0.1).abs() < 1e-6, "{v}");
    }
}
