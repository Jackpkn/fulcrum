//! The control: move one easy thing to a free place. A system that fails this says little on the others.

use crate::events::{Event, When};
use crate::fixtures::household;
use crate::goal::{Area, Goal, Milestone};
use crate::rng::Rng;
use crate::scene::{Scene, body};
use crate::task::{Episode, Order, Pointed, Request, Task, To, Words};
use fulcrum_types::CommandOp;

pub struct Single;

impl Task for Single {
    fn name(&self) -> &'static str {
        "single_control"
    }

    fn build(&self, seed: u64, disturbed: bool) -> Episode {
        let mut r = Rng::new(seed, "layout");
        let mut scene = Scene::default();
        let cube = household(0);
        let from = [0.48 + r.about(0.05), 0.14 + r.about(0.05)];
        let to = [0.48 + r.about(0.05), -0.16 + r.about(0.05)];
        scene.put("cube", cube, from, 0.0, r.about(0.7));
        scene.keep_clear(to, [0.05; 2]);
        let aside = [from[0] + r.about(0.04), from[1] + 0.08, cube.half[2]];
        scene.keep_clear([aside[0], aside[1]], [0.05; 2]);
        let moved = Event::moves(When::After(r.range(0.2, 1.0)), "cube", aside, r.about(1.0));
        Episode {
            instruction: "Put the red cube on the free place to the right.".into(),
            scene,
            goals: vec![Milestone::at_end(
                "cube on its place",
                Goal::within(&body("cube"), Area::spot(to, 0.04, 0.05)),
            )],
            events: if disturbed {
                vec![moved.crowded()]
            } else {
                Vec::new()
            },
            request: Request::Steps {
                things: vec![Pointed::thing("cube", from)],
                steps: vec![Order::new(
                    CommandOp::Carry,
                    "cube",
                    To::Spot([to[0], to[1], cube.half[2]]),
                )],
            },
            limit_s: 60.0,
        }
    }

    fn in_words(&self, ep: &Episode) -> Result<Words, String> {
        Ok(Words {
            goal: "Put the red cube on the black square.".into(),
            squares: ep.request.spots(),
            only_one: Some("cube".into()),
        })
    }
}
