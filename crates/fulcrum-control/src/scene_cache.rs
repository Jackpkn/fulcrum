//! Local grasp alternatives in a calibrated task frame. A cell identifies
//! geometry, never an object's identity. Missing surfaces cannot be grasped.
pub mod visual;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

type P = [f64; 3];
type Cell = [i32; 3];
#[derive(Clone, Copy, Deserialize, PartialEq)]
pub struct Bounds {
    pub center: P,
    pub half: P,
}
impl Bounds {
    fn cell(&self) -> Cell {
        self.center.map(|v| (v * 1000.).round() as i32)
    }
    fn near(&self, b: &Self, r: f64) -> bool {
        (0..3).all(|i| (self.center[i] - b.center[i]).abs() <= self.half[i] + b.half[i] + r)
    }
    fn valid(&self) -> bool {
        self.center.iter().all(|v| v.abs() < 1e5) && self.half.iter().all(|v| *v >= 0. && *v < 100.)
    }
}
#[derive(Clone, Copy, Default, Serialize)]
pub struct Options {
    pub mask: u8,
    pub preferred: Option<usize>,
}
#[derive(Clone, Copy)]
struct Entry {
    b: Bounds,
    last: u64,
    options: Options,
}
#[derive(Default)]
pub struct Scene {
    entries: HashMap<Cell, Entry>,
    epoch: u64,
    width: f64,
    reference: Option<[P; 4]>,
}
#[derive(Serialize)]
pub struct Frame {
    pub choices: Vec<Options>,
    pub unknown: usize,
    pub updated: usize,
}
const DIR: [[f64; 2]; 8] = [
    [1., 0.],
    [0.707, 0.707],
    [0., 1.],
    [-0.707, 0.707],
    [-1., 0.],
    [-0.707, -0.707],
    [0., -1.],
    [0.707, -0.707],
];
fn options(src: Bounds, width: f64, others: impl Iterator<Item = Bounds>) -> Options {
    let mut scores = [width; 8];
    for b in others.filter(|o| src.near(o, width * 2.)) {
        for (i, d) in DIR.iter().enumerate() {
            // Clearance of a vertical approach at each rim sector. Use the
            // smaller radius, conservative fingertip padding and a local hover.
            let r = src.half[0].min(src.half[1]);
            let separation = (0..2)
                .map(|j| (src.center[j] + r * d[j] - b.center[j]).abs() - b.half[j] - width * 0.2)
                .fold(f64::NEG_INFINITY, f64::max);
            scores[i] = scores[i].min(separation);
        }
    }
    let mut out = Options::default();
    for i in 0..8 {
        if scores[i] > 0. {
            out.mask |= 1 << i;
            if out.preferred.is_none_or(|j| scores[i] > scores[j]) {
                out.preferred = Some(i);
            }
        }
    }
    out
}
impl Scene {
    /// Transform world boxes into an observed support or fixture frame.
    /// Rows are origin, tangent, bitangent, approach normal. Transform the
    /// complete bounds, including depth, and invalidate when calibration changes.
    pub fn observe(
        &mut self,
        boxes: &[Bounds],
        width: f64,
        reference: Option<[P; 4]>,
    ) -> Option<Frame> {
        use nalgebra::{Matrix3, Vector3};
        if boxes.len() > 512 || boxes.iter().any(|b| !b.valid()) || !(0.001..=2.).contains(&width) {
            return None;
        }
        let local = if let Some([origin, x, y, z]) = reference {
            let rot =
                Matrix3::from_columns(&[Vector3::from(x), Vector3::from(y), Vector3::from(z)])
                    .transpose();
            if !origin.iter().chain(rot.iter()).all(|v| v.is_finite())
                || (rot * rot.transpose() - Matrix3::identity()).norm() > 1e-6
                || rot.determinant() < 0.
            {
                return None;
            }
            let transformed = boxes
                .iter()
                .map(|b| Bounds {
                    center: (rot * (Vector3::from(b.center) - Vector3::from(origin))).into(),
                    half: (rot.map(f64::abs) * Vector3::from(b.half)).into(),
                })
                .collect::<Vec<_>>();
            if transformed.iter().any(|b| !b.valid()) {
                return None;
            }
            Some(transformed)
        } else {
            None
        };
        if self.reference != reference {
            self.entries.clear();
            self.reference = reference;
        }
        self.update(local.as_deref().unwrap_or(boxes), width)
    }
    pub fn update(&mut self, boxes: &[Bounds], width: f64) -> Option<Frame> {
        if boxes.len() > 512 || !(0.001..=2.).contains(&width) || boxes.iter().any(|b| !b.valid()) {
            return None;
        }
        self.epoch += 1;
        let now = self.epoch;
        let mut changed = Vec::new();
        let mut ambiguous = HashSet::new();
        for b in boxes {
            let key = b.cell();
            if let Some(old) = self.entries.get_mut(&key) {
                if old.last == now {
                    ambiguous.insert(key);
                }
                if old.b != *b || old.last + 1 != now {
                    changed.push(old.b);
                    changed.push(*b);
                }
                old.b = *b;
                old.last = now;
            } else {
                self.entries.insert(
                    key,
                    Entry {
                        b: *b,
                        last: now,
                        options: Options::default(),
                    },
                );
                changed.push(*b);
            }
        }
        // Two sensor updates of hysteresis. Expiry removes the soft obstacle
        // from ranking only. Real swept-path checks are always required.
        self.entries.retain(|_, e| {
            if now - e.last > 2 {
                changed.push(e.b);
                false
            } else {
                true
            }
        });
        let mut dirty = Vec::new();
        for b in boxes {
            if self.width != width || changed.iter().any(|o| b.near(o, width * 2.)) {
                let k = b.cell();
                dirty.push((
                    k,
                    options(
                        *b,
                        width,
                        self.entries
                            .iter()
                            .filter(|(id, _)| **id != k)
                            .map(|(_, e)| e.b),
                    ),
                ));
            }
        }
        self.width = width;
        for (k, v) in &dirty {
            self.entries.get_mut(k)?.options = *v;
        }
        let choices = boxes
            .iter()
            .map(|b| {
                if ambiguous.contains(&b.cell()) {
                    Options::default()
                } else {
                    self.entries[&b.cell()].options
                }
            })
            .collect();
        Some(Frame {
            choices,
            unknown: self.entries.values().filter(|e| e.last != now).count(),
            updated: dirty.len(),
        })
    }
}

/// Per-axis measured position, velocity, lower and upper bounds and
/// calibrated braking acceleration. Units must be consistent per joint.
/// This does not require a particular arm topology or a fixed axis count.
pub fn stopping_margin(joints: &[[f64; 5]], delay_s: f64) -> Option<f64> {
    if joints.is_empty() || !delay_s.is_finite() || delay_s < 0. {
        return None;
    }
    let mut min = f64::INFINITY;
    for &[q, v, lo, hi, brake] in joints {
        if ![q, v, lo, hi, brake].iter().all(|x| x.is_finite()) || lo >= hi || brake <= 0. {
            return None;
        }
        let stop = q + v * delay_s + v * v.abs() / (2. * brake);
        if !stop.is_finite() {
            return None;
        }
        // Normalize by travel to compare prismatic and rotary joints.
        min = min.min((q.min(stop) - lo).min(hi - q.max(stop)) / (hi - lo));
    }
    Some(min)
}
/// # Safety
/// Rows must contain n consecutive groups of five f64s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_stopping_margin(
    rows: *const [f64; 5],
    n: usize,
    delay: f64,
) -> f64 {
    if rows.is_null() || n == 0 || n > 1024 {
        return f64::NAN;
    }
    stopping_margin(unsafe { std::slice::from_raw_parts(rows, n) }, delay).unwrap_or(f64::NAN)
}

/// Force and speed envelope for a *calibrated* simulated pinch. Loads are
/// per pad. Neither mass nor wrist force can stand in for these readings.
#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_pinch_scale(
    left: f64,
    right: f64,
    limit: f64,
    speed: f64,
    max_speed: f64,
) -> f64 {
    if [left, right, limit, speed, max_speed]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.)
        || limit == 0.
        || max_speed == 0.
        || left.max(right) >= limit
        || speed > max_speed
    {
        return -1.;
    }
    (1. - left.max(right) / limit)
        .min(1. - speed / max_speed)
        .clamp(0., 1.)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn b(x: f64) -> Bounds {
        Bounds {
            center: [x, 2., 3.],
            half: [0.03; 3],
        }
    }
    #[test]
    fn incremental_and_missing() {
        let mut s = Scene::default();
        let v = s.update(&[b(0.), b(0.07), b(1.)], 0.08).unwrap();
        assert_eq!(v.choices[0].mask & 1, 0);
        assert_eq!(s.update(&[b(0.), b(0.07), b(1.)], 0.08).unwrap().updated, 0);
        for _ in 0..2 {
            let v = s.update(&[b(0.), b(1.)], 0.08).unwrap();
            assert_eq!(v.unknown, 1);
            assert_eq!(v.choices[0].mask & 1, 0);
        }
        let v = s.update(&[b(0.), b(1.)], 0.08).unwrap();
        assert_eq!(v.updated, 1);
        assert_ne!(v.choices[0].mask & 1, 0);
        assert!(
            s.update(&[b(0.), b(0.)], 0.08).unwrap().choices[0]
                .preferred
                .is_none()
        );
    }
    #[test]
    fn fixture_and_joint_profiles() {
        let mut s = Scene::default();
        let wall = [[0., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 0.]];
        let mut second = b(0.);
        second.center[1] += 0.07;
        let out = s.observe(&[b(0.), second], 0.08, Some(wall)).unwrap();
        assert_eq!(out.choices[0].mask & 1, 0);
        let t = std::f64::consts::FRAC_1_SQRT_2;
        let tilted = [[0., 0., 0.], [1., 0., 0.], [0., t, t], [0., -t, t]];
        assert_eq!(s.observe(&[b(0.)], 0.08, Some(tilted)).unwrap().unknown, 0);
        assert!(s.observe(&[b(0.)], 0.08, Some([[0.; 3]; 4])).is_none());
        for n in [2, 4, 6, 7, 12, 14] {
            let mut axes = vec![[0., 0., -1., 1., 2.]; n];
            assert!(stopping_margin(&axes, 0.02).unwrap() > 0.);
            axes[n - 1] = [0.95, 0.5, -1., 1., 2.];
            assert!(stopping_margin(&axes, 0.02).unwrap() < 0.);
        }
    }
    #[test]
    fn pinch_fails_closed() {
        assert!(fulcrum_pinch_scale(1., 2., 2., 0., 1.) < 0.);
        assert!(fulcrum_pinch_scale(f64::NAN, 0., 2., 0., 1.) < 0.);
        assert!(fulcrum_pinch_scale(0., 0., 2., 1.1, 1.) < 0.);
        assert_eq!(fulcrum_pinch_scale(1., 0., 2., 0., 1.), 0.5);
    }
}
