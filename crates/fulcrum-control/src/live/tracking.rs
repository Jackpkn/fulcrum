use super::{Pt, Sight, distance, quant};

/// Consensus among visible depth islands on a common moving support.
/// A stale consensus expires. A departing individual must not drag the support estimate.
#[derive(Default)]
pub struct Track {
    reference: Vec<Pt>,
    previous: Vec<Pt>,
    offset: [f64; 2],
    velocity: [f64; 2],
    seen: f64,
    latest: Option<f64>,

    updates: usize,
}
impl Track {
    pub fn update(&mut self, s: &Sight) {
        if !s.t.is_finite() || s.t < 0. || self.latest.is_some_and(|last| s.t <= last) {
            return;
        }
        self.latest = Some(s.t);
        if !s.peaks.iter().flatten().all(|value| value.is_finite()) {
            return;
        }
        if self.reference.is_empty() {
            if s.peaks.len() >= 2 {
                self.reference = s.peaks.clone();
                self.previous = s.peaks.clone();

                self.seen = s.t;
            }
            return;
        }
        let dt = s.t - self.seen;
        // Preserve the binding frame but require renewed motion consensus.
        if dt > 0.65 {
            self.updates = 0;
        }
        // Check incremental motion too. When objects tilt, their visible
        // peaks can shift in opposite directions relative to the first scan.
        let mut increments = Vec::new();
        for p in &self.previous {
            let near: Vec<_> = s
                .peaks
                .iter()
                .filter(|q| {
                    let dx = q[0] - p[0] - dt * self.velocity[0];
                    let dy = q[1] - p[1] - dt * self.velocity[1];
                    dx.hypot(dy) < 0.002 && (q[2] - p[2]).abs() < 0.002
                })
                .collect();
            if near.len() == 1
                && self.reference.iter().any(|r| {
                    distance(self.predict(*r, self.seen), *p) < 0.009 && (r[2] - p[2]).abs() < 0.005
                })
            {
                increments.push([near[0][0] - p[0], near[0][1] - p[1]]);
            }
        }
        let mut shifts = vec![];
        let mut claimed = vec![false; s.peaks.len()];
        for &p in &self.reference {
            let pred = self.predict(p, s.t);
            if let Some((index, q)) = s
                .peaks
                .iter()
                .enumerate()
                .filter(|(_, q)| (q[2] - p[2]).abs() < 0.006 && distance(**q, pred) < 0.012)
                .min_by(|(_, a), (_, b)| distance(**a, pred).total_cmp(&distance(**b, pred)))
            {
                if claimed[index] {
                    return;
                }
                claimed[index] = true;
                shifts.push([q[0] - p[0], q[1] - p[1]]);
            }
        }
        if shifts.len() < 2 {
            return;
        }
        let delta: [f64; 2] =
            std::array::from_fn(|i| quant(shifts.iter().map(|q| q[i]).collect(), 0.5));
        shifts.retain(|q| (q[0] - delta[0]).hypot(q[1] - delta[1]) < 0.0025);
        if shifts.len() < 2 {
            if increments.len() < 2 || dt > 0.45 || self.updates < 3 {
                return;
            }
            let delta: [f64; 2] =
                std::array::from_fn(|i| quant(increments.iter().map(|v| v[i]).collect(), 0.5));
            increments.retain(|v| (v[0] - delta[0]).hypot(v[1] - delta[1]) < 0.001);
            if increments.len() < 2 {
                return;
            }
            shifts = increments
                .iter()
                .map(|v| [self.offset[0] + v[0], self.offset[1] + v[1]])
                .collect();
        }
        self.previous = s.peaks.clone();
        for i in 0..2 {
            let mean = shifts.iter().map(|q| q[i]).sum::<f64>() / shifts.len() as f64;
            let rate = (mean - self.offset[i]) / dt;
            self.velocity[i] = if self.updates > 0 {
                let weight = 1. - (-dt / 0.35).exp();
                self.velocity[i] + weight * (rate - self.velocity[i])
            } else {
                rate
            };
            self.offset[i] = mean;
        }
        self.seen = s.t;
        self.updates += 1;
    }
    pub fn bind(&self, mut p: Pt) -> Option<Pt> {
        let mut near = self
            .reference
            .iter()
            .filter(|x| distance(**x, p) < 0.012 && (p[2] - x[2]).abs() < 0.008);
        let a = near.next()?;
        if near.next().is_some() {
            return None;
        }
        p[0] = a[0];
        p[1] = a[1];
        Some(p)
    }
    pub fn predict(&self, mut p: Pt, t: f64) -> Pt {
        for i in 0..2 {
            p[i] += self.offset[i] + self.velocity[i] * (t - self.seen);
        }
        p
    }
    pub fn ready(&self, t: f64) -> bool {
        self.updates >= 3 && t >= self.seen && t - self.seen <= 0.65
    }
    /// Check each binding independently. Other items on a conveyor can
    /// keep a velocity estimate alive after a target has been removed.
    pub fn confirms(&self, targets: &[Pt; 2], now: f64) -> bool {
        if !self.ready(now) || self.latest != Some(self.seen) {
            return false;
        }
        let mut first = None;
        for target in targets {
            let predicted = self.predict(*target, self.seen);
            let mut matches = self.previous.iter().enumerate().filter(|(_, p)| {
                distance(**p, predicted) < 0.005 && (p[2] - predicted[2]).abs() < 0.006
            });
            let Some((index, _)) = matches.next() else {
                return false;
            };
            if matches.next().is_some() || first == Some(index) {
                return false;
            }
            first = Some(index);
        }
        true
    }

    pub fn speed(&self) -> [f64; 2] {
        self.velocity
    }
}

#[cfg(test)]
mod disturbances {
    use super::*;

    #[test]
    fn surrounding_motion_cannot_confirm_a_missing_target() {
        use rand::{RngExt, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(724601);
        for _ in 0..100 {
            let mut track = Track::default();
            let v = rng.random_range(-0.02..0.02);
            let frame = |t: f64| Sight {
                t,
                peaks: (0..4)
                    .map(|i| [i as f64 * 0.08 + v * t, 0., 0.05])
                    .collect(),
            };
            let targets = [frame(0.).peaks[0], frame(0.).peaks[1]];
            for i in 0..5 {
                track.update(&frame(i as f64 * 0.1));
            }
            assert!(track.confirms(&targets, 0.4));
            let mut missing = frame(0.5);
            missing.peaks.remove(0);
            track.update(&missing);
            assert!(track.ready(0.5));
            assert!(!track.confirms(&targets, 0.5));
            track.update(&frame(0.6));
            assert!(track.confirms(&targets, 0.6));
            track.update(&Sight {
                t: 0.7,
                peaks: vec![],
            });
            assert!(!track.confirms(&targets, 0.7));
            track.update(&frame(0.65));
            assert!(!track.confirms(&targets, 0.7));
            track.update(&frame(1.5));
            assert!(!track.ready(1.5));
        }
    }
}
