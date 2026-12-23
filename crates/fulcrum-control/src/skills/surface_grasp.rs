//! Where two parallel fingers can hold a body, from the surface points that were seen.
//!
//! The hand comes from above. For every angle and every place along the body the points between the pads are
//! split where a finger fits; each part that is narrow enough can be held there. One rule covers a block, the
//! handle of a pan and the rim of a bowl, without knowing which of them it is.

use std::f64::consts::PI;

const ANGLES: usize = 18;
const STEP_M: f64 = 0.008;
/// Pad length along which the two contact lines are compared.
const LINES: usize = 3;
/// Points cut off at each end of a line: single wrong depth values must not decide.
const TRIM: f64 = 0.04;
/// Room left between an open finger and the part (m).
const SIDE_ROOM_M: f64 = 0.004;
/// Holding away from the middle makes the body swing; this many metres of it cost as much as one metre of
/// uneven contact.
const SWING_COST: f64 = 0.15;
/// The same for width: a narrow part leaves more room for error when the hand comes down.
const WIDTH_COST: f64 = 0.05;
/// Cost of a pad line that touches nothing (m).
const EMPTY_LINE_COST_M: f64 = 0.006;
const FEWEST_POINTS: usize = 6;
/// Fingers slide off a side that leans more than this against the pad (tangent; dry plastic or wood).
const FRICTION: f64 = 0.4;

/// The parts of the gripper that matter here (m).
#[derive(Clone, Copy, Debug)]
pub struct Fingers {
    pub widest: f64,
    pub pad_half_width: f64,
    pub thickness: f64,
    /// How far the tips reach below the top of what they hold.
    pub depth: f64,
}

/// One way to hold the body.
#[derive(Clone, Copy, Debug)]
pub struct Hold {
    /// Angle of the pads' width about the vertical (rad); the fingers close at right angles to it.
    pub yaw: f64,
    /// Middle between the fingers.
    pub xy: [f64; 2],
    /// Top of the held part.
    pub top: f64,
    pub width: f64,
    /// Lower is better.
    pub cost: f64,
}

impl Hold {
    pub fn is_near(&self, other: &Hold, dist: f64, angle: f64) -> bool {
        let turn = (self.yaw - other.yaw).rem_euclid(PI);
        (self.xy[0] - other.xy[0]).hypot(self.xy[1] - other.xy[1]) < dist
            && turn.min(PI - turn) < angle
    }
}

/// Holds in order of cost.
pub fn holds(points: &[[f32; 3]], fingers: &Fingers) -> Vec<Hold> {
    if points.len() < FEWEST_POINTS {
        return Vec::new();
    }
    let middle = middle_of(points);
    let mut out: Vec<Hold> = (0..ANGLES)
        .flat_map(|a| at_angle(points, middle, PI * a as f64 / ANGLES as f64, fingers))
        .collect();
    out.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    out
}

fn middle_of(points: &[[f32; 3]]) -> [f64; 2] {
    [0, 1].map(|k| {
        let ends = points.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| {
            (lo.min(p[k]), hi.max(p[k]))
        });
        0.5 * f64::from(ends.0 + ends.1)
    })
}

/// (along the pads, across them, height) of every point.
fn turned(points: &[[f32; 3]], middle: [f64; 2], yaw: f64) -> Vec<[f64; 3]> {
    let (s, c) = yaw.sin_cos();
    points
        .iter()
        .map(|p| {
            let d = [f64::from(p[0]) - middle[0], f64::from(p[1]) - middle[1]];
            [d[0] * c + d[1] * s, d[1] * c - d[0] * s, p[2].into()]
        })
        .collect()
}

fn at_angle(points: &[[f32; 3]], middle: [f64; 2], yaw: f64, f: &Fingers) -> Vec<Hold> {
    let mut local = turned(points, middle, yaw);
    local.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let (first, last) = (local[0][0], local[local.len() - 1][0]);
    let steps = ((last - first) / STEP_M).ceil() as usize;
    let (s, c) = yaw.sin_cos();
    let mut out = Vec::new();
    for i in 0..=steps {
        let x = first + (last - first) * i as f64 / steps.max(1) as f64;
        let from = local.partition_point(|p| p[0] < x - f.pad_half_width);
        let to = local.partition_point(|p| p[0] <= x + f.pad_half_width);
        for part in parts(&local[from..to], f) {
            let Some((y, width, uneven)) = squeeze(&part, x, f) else {
                continue;
            };
            let top = part.iter().fold(f64::MIN, |m, p| m.max(p[2]));
            out.push(Hold {
                yaw,
                xy: [middle[0] + x * c - y * s, middle[1] + x * s + y * c],
                top,
                width,
                cost: uneven + SWING_COST * x.hypot(y) + WIDTH_COST * width,
            });
        }
    }
    out
}

/// Split the points between the pads where an open finger fits, counting only what the fingers can reach.
fn parts(slab: &[[f64; 3]], f: &Fingers) -> Vec<Vec<[f64; 3]>> {
    let top = slab.iter().fold(f64::MIN, |m, p| m.max(p[2]));
    let mut reach: Vec<[f64; 3]> = slab
        .iter()
        .filter(|p| p[2] > top - f.depth)
        .copied()
        .collect();
    reach.sort_by(|a, b| a[1].total_cmp(&b[1]));
    let gap = f.thickness + 2.0 * SIDE_ROOM_M;
    let mut out: Vec<Vec<[f64; 3]>> = Vec::new();
    for p in reach {
        match out.last_mut() {
            Some(part) if p[1] - part[part.len() - 1][1] <= gap => part.push(p),
            _ => out.push(vec![p]),
        }
    }
    out
}

/// Middle, width and unevenness of the two contact lines, or `None` if the hand cannot close around it.
fn squeeze(part: &[[f64; 3]], x: f64, f: &Fingers) -> Option<(f64, f64, f64)> {
    if part.len() < FEWEST_POINTS {
        return None;
    }
    let ends = |pts: &mut dyn Iterator<Item = f64>| {
        let mut y: Vec<f64> = pts.collect();
        y.sort_by(f64::total_cmp);
        let cut = (y.len() as f64 * TRIM) as usize;
        (!y.is_empty()).then(|| (y[cut], y[y.len() - 1 - cut]))
    };
    let (lo, hi) = ends(&mut part.iter().map(|p| p[1]))?;
    if hi - lo > f.widest - 2.0 * SIDE_ROOM_M {
        return None;
    }
    let line = 2.0 * f.pad_half_width / LINES as f64;
    let mut empty = 0;
    let (mut near, mut far) = (Vec::new(), Vec::new());
    for k in 0..LINES {
        let start = x - f.pad_half_width + k as f64 * line;
        let mut on = part
            .iter()
            .filter(|p| (start..start + line).contains(&p[0]))
            .map(|p| p[1]);
        match ends(&mut on) {
            Some((a, b)) => {
                near.push(a);
                far.push(b);
            }
            None => empty += 1,
        }
    }
    let spread = |v: &[f64]| {
        let (a, b) = v
            .iter()
            .fold((f64::MAX, f64::MIN), |(a, b), x| (a.min(*x), b.max(*x)));
        (b - a).max(0.0)
    };
    // The outer pad lines are this far apart; a steeper side is a corner, not a face.
    let steepest = FRICTION * line * (LINES - 1) as f64;
    if near.len() < 2 || spread(&near) > steepest || spread(&far) > steepest {
        return None;
    }
    let uneven = spread(&near) + spread(&far) + EMPTY_LINE_COST_M * f64::from(empty);
    Some((0.5 * (lo + hi), hi - lo, uneven))
}

#[cfg(test)]
mod tests {
    use super::*;

    const F: Fingers = Fingers {
        widest: 0.08,
        pad_half_width: 0.011,
        thickness: 0.010,
        depth: 0.03,
    };

    /// Points on the top of a turned box.
    fn slab(centre: [f64; 2], half: [f64; 2], yaw: f64, z: f64) -> Vec<[f32; 3]> {
        let (s, c) = yaw.sin_cos();
        let n = |h: f64| (2.0 * h / 0.003).round() as i32;
        (0..=n(half[0]))
            .flat_map(|i| (0..=n(half[1])).map(move |j| (i, j)))
            .map(|(i, j)| {
                let x = -half[0] + 0.003 * f64::from(i);
                let y = -half[1] + 0.003 * f64::from(j);
                let at = [centre[0] + x * c - y * s, centre[1] + x * s + y * c, z];
                at.map(|v| v as f32)
            })
            .collect()
    }

    fn angle_between(a: f64, b: f64) -> f64 {
        let d = (a - b).rem_euclid(PI);
        d.min(PI - d)
    }

    #[test]
    fn a_turned_bar_is_held_across_its_middle() {
        let best = holds(&slab([0.5, 0.1], [0.05, 0.015], 0.6, 0.04), &F)[0];
        assert!(angle_between(best.yaw, 0.6) < 0.1, "{best:?}");
        assert!(
            (best.xy[0] - 0.5).hypot(best.xy[1] - 0.1) < 0.008,
            "{best:?}"
        );
        assert!((best.width - 0.03).abs() < 0.006, "{best:?}");
    }

    #[test]
    fn a_pan_wider_than_the_hand_is_held_by_its_handle() {
        let mut pan = Vec::new();
        for i in 0..240 {
            let a = f64::from(i) * PI / 120.0;
            for r in [0.0, 0.02, 0.04, 0.06, 0.08] {
                let z = if r > 0.07 { 0.04 } else { 0.005 };
                pan.push([0.5 + r * a.cos(), r * a.sin(), z].map(|v| v as f32));
            }
        }
        // The handle is longer than the rim is wide, so its middle is nearer than any other hold.
        pan.extend(slab([0.63, 0.0], [0.05, 0.010], 0.0, 0.04));
        let on_handle = |h: &Hold| h.xy[0] > 0.575 && h.xy[1].abs() < 0.01;
        let all = holds(&pan, &F);
        assert!(all.iter().all(|h| h.width < 0.073));
        let handle = all
            .iter()
            .find(|h| on_handle(h))
            .expect("a hold on the handle");
        assert!((handle.width - 0.02).abs() < 0.008, "{handle:?}");
        // The rim itself can be held too: one finger inside.
        assert!(all.iter().any(|h| !on_handle(h) && h.width < 0.02));
    }

    #[test]
    fn a_wide_closed_box_cannot_be_held() {
        assert!(holds(&slab([0.5, 0.0], [0.06, 0.05], 0.3, 0.05), &F).is_empty());
    }

    #[test]
    fn stray_points_do_not_widen_a_hold() {
        let mut bar = slab([0.5, 0.0], [0.03, 0.012], 0.0, 0.04);
        bar.push([0.5, 0.02, 0.04]);
        let best = holds(&bar, &F)[0];
        assert!((best.width - 0.024).abs() < 0.006, "{best:?}");
        assert!(holds(&bar[..3], &F).is_empty());
    }
}
