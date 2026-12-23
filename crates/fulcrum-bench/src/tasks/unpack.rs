//! Empty a box of unknown things lying on top of each other and sort them by thickness.

use crate::events::{AWAY, Event, When};
use crate::fixtures::open_box;
use crate::goal::{Goal, Milestone};
use crate::rng::Rng;
use crate::scene::{Item, Scene, body};
use crate::task::{Episode, Pointed, Request, SortOrder, Task};
use fulcrum_mujoco::ObjectShape;

const FROM: ([f64; 2], [f64; 2]) = ([0.45, 0.0], [0.08, 0.12]);
const THICK: ([f64; 2], [f64; 2]) = ([0.45, -0.26], [0.10, 0.08]);
const THIN: ([f64; 2], [f64; 2]) = ([0.45, 0.26], [0.10, 0.08]);
const PACKED: usize = 10;
const ADDED: usize = 2;
/// Things whose thinnest side is longer than this are thick, however they lie.
const SPLIT_M: f64 = 0.032;

pub struct Unpack;

/// Thick cubes, balls and stubs, or thin plates.
fn unknown(thick: bool, r: &mut Rng) -> Item {
    let rgb = [0; 3].map(|_: i32| r.range(0.2, 0.95) as f32);
    let a = r.range(0.019, 0.024);
    if thick {
        let shape = [ObjectShape::Box, ObjectShape::Sphere, ObjectShape::Cylinder][r.below(3)];
        Item::new(shape, [a; 3], r.range(0.05, 0.15), rgb)
    } else {
        let shape = [ObjectShape::Box, ObjectShape::Cylinder][r.below(2)];
        Item::new(
            shape,
            [a, a, r.range(0.007, 0.010)],
            r.range(0.03, 0.08),
            rgb,
        )
    }
}

impl Task for Unpack {
    fn name(&self) -> &'static str {
        "unpack_unknown"
    }

    fn build(&self, seed: u64, disturbed: bool) -> Episode {
        let mut r = Rng::new(seed, "layout");
        let mut scene = Scene::default();
        open_box(&mut scene, "box", FROM.0, FROM.1, 0.06, "0.7 0.55 0.35");
        let homes = [("thin", THIN), ("thick", THICK)].map(|(n, (c, h))| {
            open_box(&mut scene, &format!("{n}_tray"), c, h, 0.02, "0.6 0.6 0.65")
        });
        let mut kinds: Vec<bool> = (0..PACKED + ADDED).map(|i| i % 2 == 0).collect();
        r.shuffle(&mut kinds);
        // Its own stream, so the surprise does not change the layout.
        let mut s = Rng::new(seed, "surprise");
        let gone = s.below(PACKED);
        let (mut goals, mut events) = (Vec::new(), Vec::new());
        for (i, thick) in kinds.into_iter().enumerate() {
            let item = unknown(thick, &mut r);
            let name = format!("unknown_{i}");
            let cell = i % 6;
            let at = [
                FROM.0[0] - 0.038 + 0.076 * (cell % 2) as f64,
                FROM.0[1] - 0.075 + 0.075 * (cell / 2) as f64,
            ];
            if i < PACKED {
                scene.put(
                    &name,
                    item,
                    at,
                    0.006 + 0.055 * (i / 6) as f64,
                    r.about(0.8),
                );
            } else if disturbed {
                scene.put(&name, item, [AWAY[0], 0.15 * i as f64], 0.0, 0.0);
                let when = When::After(s.range(30.0, 90.0));
                events.push(Event::moves(when, &name, [at[0], at[1], 0.12], 0.0).crowded());
            } else {
                continue;
            }
            if disturbed && i == gone {
                let when = When::After(s.range(20.0, 60.0));
                events.push(Event::moves(when, &name, AWAY, 0.0));
                continue;
            }
            let home = usize::from(thick);
            goals.push(Milestone::at_end(
                format!("{name} on the {} tray", ["thin", "thick"][home]),
                Goal::within(&body(&name), homes[home].clone()),
            ));
        }
        Episode {
            instruction: "Empty the box. Put thin things on the left tray and thick things on the right tray.".into(),
            scene,
            goals,
            events,
            request: Request::Sort(SortOrder {
                from: FROM,
                thickness_m: SPLIT_M,
                thick: Pointed::container("thick_tray", THICK.0),
                thin: Pointed::container("thin_tray", THIN.0),
                at_most: 2 * (PACKED + ADDED),
            }),
            limit_s: 600.0,
        }
    }
}
