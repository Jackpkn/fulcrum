//! Time-stamped camera observations. No scene IDs or simulator state.
use serde::Deserialize;
mod fabric;
mod tracking;
pub mod wrist;
pub use fabric::{Coverage, Shape, landings};
pub use tracking::Track;
pub type Pt = [f64; 3];

#[derive(Default, Deserialize)]
pub struct Sight {
    pub t: f64,
    pub peaks: Vec<Pt>,
}

fn quant(mut v: Vec<f64>, f: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * f).round() as usize]
}
fn distance(a: Pt, b: Pt) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coverage_has_a_blindness_limit() {
        let mut c = Coverage::default();
        assert!(c.update(&[]));
        assert!(c.update(&[]));
        assert!(!c.update(&[]));
        assert!(c.update(&[[0., 0., 0.02]; 65]));
        assert!(c.latest.is_some());
    }
    #[test]
    fn incremental_consensus_survives_peak_tilt() {
        let mut track = Track::default();
        for i in 0..10 {
            let x = i as f64 * 0.002;
            let skew = i as f64 * 0.0004;
            track.update(&Sight {
                t: 0.1 + i as f64 * 0.2,
                peaks: vec![[x, skew, 0.06], [x + 0.1, -skew, 0.06]],
            });
        }
        assert!(track.ready(2.0));
        assert!((track.speed()[0] - 0.01).abs() < 1e-6);
    }
    #[test]
    fn co_motion_expires() {
        let mut t = Track::default();
        for i in 1..8 {
            t.update(&Sight {
                t: i as f64 * 0.2,
                peaks: (0..4)
                    .map(|j| [j as f64 * 0.08 + i as f64 * 0.002, 0., 0.05])
                    .collect(),
            });
        }
        assert!(t.ready(1.5));
        assert!(!t.ready(2.2));
        assert!((t.speed()[0] - 0.01).abs() < 1e-6);
    }
    #[test]
    fn tall_heap_fails() {
        let b = Shape {
            area: 0.06,
            width: 0.2,
            length: 0.3,
            fill: 1.,
            height95: 0.01,
        };
        let mut a = Shape {
            area: 0.03,
            length: 0.15,
            ..b
        };
        assert!(a.verified(b, true));
        a.height95 = 0.08;
        assert!(!a.verified(b, true));
    }
}

#[cfg(test)]
mod observation_tests {
    use super::*;

    #[test]
    fn one_remaining_landmark_and_out_of_order_frames_cannot_refresh_motion() {
        let mut tracker = Track::default();
        for i in 1..=6 {
            let x = 0.002 * i as f64;
            tracker.update(&Sight {
                t: i as f64 * 0.2,
                peaks: vec![[x, 0., 0.06], [x + 0.1, 0., 0.06]],
            });
        }
        assert!(tracker.ready(1.21));
        let velocity = tracker.speed();
        tracker.update(&Sight {
            t: 0.4,
            peaks: vec![[0., 0., 0.06], [0.1, 0., 0.06]],
        });
        for i in 7..=10 {
            tracker.update(&Sight {
                t: i as f64 * 0.2,
                peaks: vec![[0.002 * i as f64, 0., 0.06]],
            });
        }
        assert_eq!(tracker.speed(), velocity);
        assert!(!tracker.ready(2.0));
    }

    #[test]
    fn moving_support_can_stop_without_lifetime_velocity_bias() {
        let mut tracker = Track::default();
        for i in 0..=30 {
            let t = i as f64 * 0.1;
            let x = 0.01 * t.min(1.0);
            tracker.update(&Sight {
                t,
                peaks: vec![[x, 0., 0.06], [x + 0.1, 0., 0.06]],
            });
        }
        assert!(tracker.ready(3.0));
        assert!(tracker.speed()[0].abs() < 0.0001);
        tracker.update(&Sight {
            t: 3.6,
            peaks: vec![[f64::NAN, 0., 0.]; 2],
        });
        assert!(!tracker.ready(3.7));
    }

    #[test]
    fn predicts_constant_translation_with_bounded_camera_jitter() {
        let mut tracker = Track::default();
        for i in 1..=20 {
            let t = i as f64 * 0.2;
            let peaks = (0..4)
                .map(|j| {
                    let noise = 0.00035 * (i as f64 * 1.31 + j as f64 * 0.83).sin();
                    [0.08 * j as f64 + 0.009 * t + noise, noise, 0.06]
                })
                .collect();
            tracker.update(&Sight { t, peaks });
        }
        assert!(tracker.ready(4.1));
        let prediction = tracker.predict(tracker.bind([0., 0., 0.06]).unwrap(), 4.3);
        assert!((prediction[0] - 0.009 * 4.3).abs() < 0.0015);
    }
}
