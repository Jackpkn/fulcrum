//! Push a plug all the way into a socket whose springs hold it.

use crate::events::{Event, When};
use crate::fixtures::{PRONG_LEN, STAND_H, plug, plug_stand, socket};
use crate::goal::{Goal, Milestone};
use crate::rng::Rng;
use crate::scene::{Scene, body};
use crate::task::{Episode, Order, Pointed, Request, Task, To};
use fulcrum_types::CommandOp;

pub const CLEARANCE_M: f64 = 0.0010;

pub struct Plug;

impl Task for Plug {
    fn name(&self) -> &'static str {
        "plug"
    }

    fn build(&self, seed: u64, disturbed: bool) -> Episode {
        let mut r = Rng::new(seed, "layout");
        let mut scene = Scene::default();
        let from = [0.46 + r.about(0.04), 0.16 + r.about(0.04)];
        let to = [0.50 + r.about(0.04), -0.12 + r.about(0.04)];
        plug_stand(&mut scene, "stand", from);
        let seated = socket(&mut scene, "socket", to, CLEARANCE_M);
        plug(&mut scene, "plug", from, STAND_H + 0.001);
        debug_assert!(PRONG_LEN < STAND_H);
        let moved = [to[0] + r.about(0.03), to[1] - r.range(0.04, 0.07), 0.0];
        scene.keep_clear([moved[0], moved[1]], [0.03; 2]);
        let event = Event {
            when: When::Lifted("plug".into()),
            change: Event::moves(When::After(0.0), "socket", moved, r.about(0.2)).change,
        };
        Episode {
            instruction: "Push the blue plug into the white socket until it is fully in.".into(),
            scene,
            goals: vec![Milestone::at_end(
                "plug fully in",
                Goal::Within {
                    things: vec![body("plug")],
                    area: seated,
                    max_tilt_rad: 0.07,
                },
            )],
            events: if disturbed { vec![event] } else { Vec::new() },
            request: Request::Steps {
                things: vec![Pointed::thing("plug", from), Pointed::thing("socket", to)],
                steps: vec![Order::new(
                    CommandOp::Insert,
                    "plug",
                    To::Thing("socket".into()),
                )],
            },
            limit_s: 90.0,
        }
    }
}
