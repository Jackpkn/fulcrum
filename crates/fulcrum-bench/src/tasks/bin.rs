//! Take one chosen thing out of a messy box and leave the rest in it.

use crate::events::{Event, When};
use crate::fixtures::{household, household_name, open_box};
use crate::goal::{Area, Goal, Milestone};
use crate::rng::Rng;
use crate::scene::{Scene, body};
use crate::task::{Episode, Order, Pointed, Request, Task, To, Words};
use fulcrum_types::CommandOp;
use std::f64::consts::PI;

const BIN: [f64; 2] = [0.48, 0.10];
const HALF: [f64; 2] = [0.11, 0.15];
/// Different household things.
const KINDS: usize = 8;
const GOAL: [f64; 2] = [0.46, -0.22];

pub struct MessyBin;

impl Task for MessyBin {
    fn name(&self) -> &'static str {
        "bin"
    }

    fn build(&self, seed: u64, disturbed: bool) -> Episode {
        let mut r = Rng::new(seed, "layout");
        let mut scene = Scene::default();
        let inside = open_box(&mut scene, "bin", BIN, HALF, 0.06, "0.55 0.5 0.45");
        scene.keep_clear(GOAL, [0.07; 2]);
        // Ten things in two loose layers; the wanted one lies in the upper layer so it can be pointed at.
        let mut kinds: Vec<usize> = (0..10).collect();
        r.shuffle(&mut kinds);
        let mut spots: Vec<[f64; 2]> = (0..6)
            .map(|i| {
                [
                    BIN[0] - 0.055 + 0.11 * (i % 2) as f64,
                    BIN[1] - 0.095 + 0.095 * (i / 2) as f64,
                ]
            })
            .collect();
        r.shuffle(&mut spots);
        let layers = [spots.clone(), spots.clone()].concat();
        let (mut wanted, mut goals) = (None, Vec::new());
        for (i, kind) in kinds.into_iter().enumerate() {
            let (item, at) = (household(kind), layers[i]);
            let name = if i == 9 {
                "wanted".into()
            } else {
                format!("thing_{i}")
            };
            let z = 0.006 + 0.09 * (i / 6) as f64;
            scene.put(&name, item, at, z, r.about(PI));
            if i == 9 {
                wanted = Some((item, at));
                let area = Area::spot(GOAL, 0.05, 0.08);
                goals.push(Milestone::at_end(
                    "wanted thing on its place",
                    Goal::within(&body(&name), area),
                ));
            }
        }
        let (item, at) = wanted.expect("ten things");
        let corner = [BIN[0] - (at[0] - BIN[0]), at[1], 0.11];
        let moved = Event::moves(
            When::After(r.range(2.0, 6.0)),
            "wanted",
            corner,
            r.about(PI),
        )
        .crowded();
        debug_assert!(inside.frame.is_some());
        Episode {
            instruction:
                "Take the chosen thing out of the box and put it on the free place to the right."
                    .into(),
            scene,
            goals,
            events: if disturbed { vec![moved] } else { Vec::new() },
            request: Request::Steps {
                things: vec![Pointed::thing("wanted", at)],
                steps: vec![Order::new(
                    CommandOp::Carry,
                    "wanted",
                    To::Spot([GOAL[0], GOAL[1], item.half[2]]),
                )],
            },
            limit_s: 90.0,
        }
    }

    fn in_words(&self, ep: &Episode) -> Result<Words, String> {
        let things = &ep.scene.objects;
        let wanted = things.iter().find(|o| o.name == "wanted");
        let wanted = wanted.ok_or("nothing is wanted")?;
        let alike = things.iter().filter(|o| o.rgba == wanted.rgba).count();
        let kind = (0..KINDS).find(|k| {
            let [r, g, b] = household(*k).rgb;
            [r, g, b, 1.0] == wanted.rgba
        });
        match kind {
            Some(k) if alike == 1 => Ok(Words {
                goal: format!(
                    "Take the {} out of the box and put it on the black square. Leave the rest in the box.",
                    household_name(k)
                ),
                squares: vec![GOAL],
                only_one: None,
            }),
            _ => Err("words do not tell which of two equal things is meant".into()),
        }
    }
}
