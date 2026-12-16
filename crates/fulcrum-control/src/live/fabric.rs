use super::{Pt, distance, quant};
use serde::Serialize;

#[derive(Serialize, Clone, Copy, Debug)]
pub struct Shape {
    pub area: f64,
    pub height95: f64,
    pub fill: f64,
    pub width: f64,
    pub length: f64,
}
impl Shape {
    pub fn observe(p: &[Pt], axis: [f64; 2]) -> Option<Self> {
        if p.len() < 80 {
            return None;
        }
        let norm = axis[0].hypot(axis[1]);
        if norm < 0.03 {
            return None;
        }
        let span = |x: f64, y: f64| {
            let v: Vec<_> = p.iter().map(|a| (x * a[0] + y * a[1]) / norm).collect();
            quant(v.clone(), 0.995) - quant(v, 0.005)
        };
        let width = span(axis[0], axis[1]);
        let length = span(-axis[1], axis[0]);
        if width.min(length) < 0.035 {
            return None;
        }
        // One depth sample per 3 mm planar cell.
        let area = p.len() as f64 * 9e-6;
        Some(Self {
            width,
            length,
            area,
            fill: area / (width * length),
            height95: quant(p.iter().map(|a| a[2]).collect(), 0.95),
        })
    }
    pub fn verified(&self, before: Self, final_fold: bool) -> bool {
        let reduction = self.area / before.area;
        if final_fold {
            (0.34..0.74).contains(&reduction)
                && self.length < before.length * 0.73
                && self.height95 < 0.038
                && self.fill > 0.90
        } else {
            (0.51..0.94).contains(&reduction)
                && self.width < before.width * 0.85
                && self.length > before.length * 0.78
        }
    }
}

/// Predict the support and wrist separation for several continuations.
/// Rank by placement deviation, predicted surface height and lateral strain.
pub fn landings(at: [Pt; 2], to: [Pt; 2], cloud: &[Pt]) -> Vec<[Pt; 2]> {
    let mut choices = vec![];
    for stretch in [0., 0.008, 0.016] {
        for scale in [1., 0.93, 1.06] {
            let mut out = to;
            for i in 0..2 {
                for k in 0..2 {
                    out[i][k] = at[i][k] + scale * (to[i][k] - at[i][k]);
                }
                out[i][0] += if i == 0 { -stretch } else { stretch };
                out[i][2] = cloud
                    .iter()
                    .filter(|q| distance(**q, out[i]) < 0.038)
                    .map(|q| q[2])
                    .fold(0., f64::max);
            }
            if distance(out[0], out[1]) < 0.117 {
                continue;
            }
            let cost = out[0][2]
                + out[1][2]
                + (distance(out[0], out[1]) - distance(to[0], to[1])).abs() * 0.32
                + 0.08 * (scale - 1.).abs();
            choices.push((cost, out));
        }
    }
    choices.sort_by(|a, b| a.0.total_cmp(&b.0));
    choices.into_iter().map(|p| p.1).collect()
}

/// A visible low sheet should remain under the fold. Wrist occlusion
/// is tolerated briefly, never interpreted as proof of completion.
#[derive(Default)]
pub struct Coverage {
    lost: u8,
    pub latest: Option<[f64; 3]>,
}
impl Coverage {
    pub fn update(&mut self, points: &[Pt]) -> bool {
        let mut n = 0.;
        let mut sum = [0., 0., 0.];
        for p in points.iter().filter(|p| p[2] < 0.055) {
            n += 1.;
            for k in 0..3 {
                sum[k] += p[k];
            }
        }
        if n < 24. {
            self.lost = self.lost.saturating_add(1);
            self.latest = None;
        } else {
            self.latest = Some(sum.map(|s| s / n));
            self.lost = 0;
        }
        self.lost < 3
    }
}
