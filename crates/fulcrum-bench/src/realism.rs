//! How far the workcell is from a perfect one.

use crate::events::{AWAY, Event, When};
use crate::fixtures::household;
use crate::rng::Rng;
use crate::scene::Scene;
use fulcrum_memory::eyes::Eyes;
use fulcrum_mujoco::{CameraImage, DepthSensor};
use std::f64::consts::PI;
use std::sync::Arc;

/// Table area where clutter may stand (m).
const TABLE: ([f64; 2], [f64; 2]) = ([0.30, -0.34], [0.66, 0.34]);
const SPREAD: f64 = 0.25;

/// Errors of one workcell. The default is a perfect one.
#[derive(Clone, Default)]
pub struct Realism {
    pub sensor: DepthSensor,
    pub camera: CameraImage,
    /// Learned eyes, if the robot has them.
    pub eyes: Option<Arc<Eyes>>,
    pub motors: Motors,
    /// Sliding friction of every loose object, unless the scene's own values are used.
    pub friction: Option<(f64, f64)>,
    /// Weight may be wrong by this share, and the balance point off centre by this share of the size.
    pub weight_spread: f64,
    pub balance_spread: f64,
    /// Objects that have nothing to do with the task.
    pub clutter: usize,
    /// A person also moves, takes away and brings clutter.
    pub busy_table: bool,
}

/// Torque errors per joint: a wrong scale and dry friction the model does not know.
#[derive(Clone, Debug, Default)]
pub struct Motors {
    pub scale_error: [f64; 7],
    pub friction_nm: [f64; 7],
}

impl Motors {
    pub fn apply(&self, tau: &[f64], qdot: &[f64]) -> Vec<f64> {
        const SMOOTH_RAD_S: f64 = 0.02;
        tau.iter()
            .enumerate()
            .map(|(i, t)| {
                let scale = 1.0 + self.scale_error.get(i).unwrap_or(&0.0);
                let dry = self.friction_nm.get(i).unwrap_or(&0.0);
                scale * t - dry * (qdot[i] / SMOOTH_RAD_S).tanh()
            })
            .collect()
    }
}

impl Realism {
    /// Values typical of a stereo depth camera beside a table and a torque-controlled arm.
    pub fn messy(seed: u64) -> Self {
        let mut r = Rng::new(seed, "realism");
        let mut three = |half: f64| [r.about(half), r.about(half), r.about(half)];
        let pose_error = (three(0.003), three(0.004));
        Self {
            sensor: DepthSensor {
                noise_m: 0.001,
                noise_per_m2: 0.0015,
                hole_rate: 0.04,
                edge_loss: 0.3,
                clear_loss: 0.8,
                pose_error,
                delay_s: 0.08,
                rate_hz: 15.0,
                seed,
            },
            camera: CameraImage::default(),
            eyes: None,
            motors: Motors {
                scale_error: std::array::from_fn(|_| r.about(0.04)),
                friction_nm: std::array::from_fn(|i| r.range(0.1, if i < 4 { 0.8 } else { 0.3 })),
            },
            friction: Some((0.35, 1.0)),
            weight_spread: 0.4,
            balance_spread: SPREAD,
            clutter: 3,
            busy_table: true,
        }
    }

    /// Change the scene accordingly. Returns what the person does with the clutter.
    pub fn dress(&self, scene: &mut Scene, seed: u64) -> Vec<Event> {
        let mut r = Rng::new(seed, "clutter");
        for o in &mut scene.objects {
            // One stream per thing: an extra thing changes nothing else.
            let mut r = Rng::new(seed, &format!("weight {}", o.name));
            o.mass_kg *= 1.0 + r.about(self.weight_spread);
            if self.balance_spread > 0.0 {
                o.com_offset = o.half_extents.map(|h| h * r.about(self.balance_spread));
            }
        }
        let mut places = Vec::new();
        // One spot more than the clutter needs: a person moves something there.
        for i in 0..=self.clutter {
            let item = household(r.below(8));
            let Some(xy) = free_spot(scene, item.half[0].hypot(item.half[1]) + 0.05, &mut r) else {
                break;
            };
            if i == self.clutter {
                places.push(xy);
                break;
            }
            let name = format!("clutter_{i}");
            // The last piece is brought in later, the first one is see-through.
            let brought = self.busy_table && i + 1 == self.clutter;
            let at = if brought { [AWAY[0], AWAY[1]] } else { xy };
            scene.put(&name, item, at, 0.0, r.about(PI));
            if i == 0 {
                scene.objects.last_mut().expect("just added").rgba[3] = 0.3;
            }
            scene.keep_clear(xy, [0.04; 2]);
            places.push(xy);
        }
        if self.friction.is_some() {
            add_lamp(scene, &mut r);
        }
        if !self.busy_table || places.len() <= self.clutter || self.clutter < 3 {
            return Vec::new();
        }
        let last = self.clutter - 1;
        let height = |s: &Scene, i: usize| {
            let o = s.objects.iter().find(|o| o.name == format!("clutter_{i}"));
            o.map_or(0.05, |o| o.half_extents[2] + 0.002)
        };
        let spot = |s: &Scene, i: usize, at: [f64; 2]| [at[0], at[1], height(s, i)];
        vec![
            Event::moves(
                When::After(r.range(4.0, 12.0)),
                "clutter_0",
                spot(scene, 0, places[self.clutter]),
                r.about(PI),
            ),
            Event::moves(
                When::After(r.range(12.0, 25.0)),
                &format!("clutter_{last}"),
                spot(scene, last, places[last]),
                r.about(PI),
            ),
            Event::moves(
                When::After(r.range(25.0, 45.0)),
                "clutter_1",
                [AWAY[0], 0.3, 0.05],
                0.0,
            ),
        ]
    }

    /// Friction of each loose object, drawn once per scene.
    pub fn frictions(&self, scene: &Scene, seed: u64) -> Vec<(String, f64)> {
        let Some((lo, hi)) = self.friction else {
            return Vec::new();
        };
        let names = scene.objects.iter().map(|o| crate::scene::body(&o.name));
        names
            .chain(scene.loose_parts.iter().cloned())
            .map(|n| {
                let mu = Rng::new(seed, &format!("friction {n}")).range(lo, hi);
                (n, mu)
            })
            .collect()
    }
}

/// A lamp from a random side. It changes rendered pictures and shadows, not depth.
fn add_lamp(scene: &mut Scene, r: &mut Rng) {
    let (a, power) = (r.about(PI), r.range(0.08, 0.35));
    let (x, y) = (0.5 + a.cos(), a.sin());
    scene.parts.bodies.push_str(&format!(
        "<light pos=\"{x:.3} {y:.3} 1.3\" dir=\"{:.3} {:.3} -1.3\" diffuse=\"{power:.2} {power:.2} {:.2}\" castshadow=\"true\"/>\n",
        0.5 - x, -y, power * r.range(0.6, 1.0)
    ));
}

fn free_spot(scene: &Scene, radius: f64, r: &mut Rng) -> Option<[f64; 2]> {
    let (lo, hi) = TABLE;
    (0..400)
        .map(|_| [r.range(lo[0], hi[0]), r.range(lo[1], hi[1])])
        .find(|xy| scene.is_free(*xy, radius))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_perfect_workcell_changes_nothing() {
        let mut s = Scene::default();
        s.put("a", household(0), [0.5, 0.0], 0.0, 0.0);
        let before = format!("{s:?}");
        assert!(Realism::default().dress(&mut s, 1).is_empty());
        assert_eq!(before, format!("{s:?}"));
        assert_eq!(
            Motors::default().apply(&[3.0, -2.0], &[1.0, 0.0]),
            [3.0, -2.0]
        );
    }

    #[test]
    fn clutter_keeps_out_of_the_task_and_repeats_with_the_seed() {
        for seed in 0..30 {
            let mut s = Scene::default();
            s.keep_clear([0.5, 0.0], [0.12, 0.2]);
            let events = Realism::messy(seed).dress(&mut s, seed);
            assert_eq!(events.len(), 3);
            for o in s.objects.iter().filter(|o| o.pos[0] > 0.0) {
                assert!(
                    (o.pos[0] - 0.5).abs() > 0.12 || o.pos[1].abs() > 0.2,
                    "{o:?}"
                );
            }
            let mut again = Scene::default();
            again.keep_clear([0.5, 0.0], [0.12, 0.2]);
            Realism::messy(seed).dress(&mut again, seed);
            assert_eq!(format!("{s:?}"), format!("{again:?}"));
        }
    }

    #[test]
    fn dry_friction_works_against_the_motion() {
        let m = Motors {
            friction_nm: [0.5; 7],
            ..Default::default()
        };
        assert!(m.apply(&[1.0], &[0.3])[0] < 0.51);
        assert!(m.apply(&[1.0], &[-0.3])[0] > 1.49);
    }
}
