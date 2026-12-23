//! Turn a cap down its thread until it is tight. The cap already sits on the first thread.

use crate::events::{Event, When};
use crate::fixtures::{THREAD_TURNS, bottle};
use crate::goal::{Area, Goal, Milestone};
use crate::rng::Rng;
use crate::scene::{Scene, body};
use crate::task::{Episode, Request, Task};
use std::f64::consts::TAU;

pub struct Screw;

impl Task for Screw {
    fn name(&self) -> &'static str {
        "screw"
    }

    fn build(&self, seed: u64, disturbed: bool) -> Episode {
        let mut r = Rng::new(seed, "layout");
        let mut scene = Scene::default();
        let at = [0.48 + r.about(0.05), r.about(0.12)];
        let spin = bottle(&mut scene, "bottle", at);
        let to = [at[0] + r.about(0.04), at[1] + r.range(0.07, 0.12), 0.0605];
        scene.keep_clear([to[0], to[1]], [0.05; 2]);
        let moved = Event::moves(When::After(r.range(3.0, 10.0)), "bottle", to, r.about(3.0));
        let upright = Goal::Within {
            things: vec![body("bottle")],
            area: Area {
                frame: None,
                lo: [0.2, -0.4, 0.05],
                hi: [0.7, 0.4, 0.07],
            },
            max_tilt_rad: 0.1,
        };
        let turned = |share: f64| Goal::Reached {
            joint: spin.clone(),
            at_least: share * THREAD_TURNS * TAU,
        };
        Episode {
            instruction: "Screw the cap tight and leave the bottle standing.".into(),
            scene,
            goals: vec![
                Milestone::at_end("cap half way", turned(0.5)),
                Milestone::at_end("cap tight", turned(0.97)),
                Milestone::at_end("bottle standing and let go", upright),
            ],
            events: if disturbed { vec![moved] } else { Vec::new() },
            request: Request::Unsupported("no command turns a cap"),
            limit_s: 120.0,
        }
    }
}
