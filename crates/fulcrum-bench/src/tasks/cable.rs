//! Press a loose cable into every clip.

use crate::events::{Event, When};
use crate::fixtures::{CABLE_R, cable, clip};
use crate::goal::{Goal, Milestone};
use crate::rng::Rng;
use crate::scene::Scene;
use crate::task::{Episode, Order, Pointed, Request, Task, To};
use fulcrum_types::CommandOp;

const LINKS: usize = 14;
const LINK_M: f64 = 0.024;

pub struct Cable;

impl Task for Cable {
    fn name(&self) -> &'static str {
        "cable"
    }

    fn build(&self, seed: u64, disturbed: bool) -> Episode {
        let mut r = Rng::new(seed, "layout");
        let mut scene = Scene::default();
        let x = 0.52 + r.about(0.03);
        let y = r.about(0.03);
        let spots = [-0.10, 0.0, 0.10].map(|d| [x, y + d]);
        let names = ["clip_1", "clip_2", "clip_3"];
        let seats = [0, 1, 2].map(|i| clip(&mut scene, names[i], spots[i]));
        let length = LINKS as f64 * LINK_M;
        let start = [x - 0.09, y - 0.5 * length + 0.5 * LINK_M];
        let links = cable(&mut scene, "cable", start, LINKS, LINK_M);
        let goals = names.iter().zip(seats).map(|(name, area)| {
            let goal = Goal::Within {
                things: links.clone(),
                area,
                max_tilt_rad: std::f64::consts::PI,
            };
            Milestone::at_end(format!("cable in {name}"), goal)
        });
        let k = r.below(3);
        let to = [spots[k][0] + r.range(0.02, 0.035), spots[k][1], 0.0];
        scene.keep_clear([to[0], to[1]], [0.03; 2]);
        let moved = Event::moves(When::After(r.range(4.0, 12.0)), names[k], to, 0.0).crowded();
        let mut things = vec![Pointed::thing("cable", [start[0], y])];
        let over = To::Spot([x, y, 0.018 + CABLE_R]);
        let mut steps = vec![Order::new(CommandOp::Carry, "cable", over)];
        for (name, at) in names.iter().zip(spots) {
            things.push(Pointed::thing(name, at));
            steps.push(Order::new(
                CommandOp::Press,
                name,
                To::Spot([at[0], at[1], 0.01]),
            ));
        }
        Episode {
            instruction: "Push the black cable into all three orange clips.".into(),
            goals: goals.collect(),
            scene,
            events: if disturbed { vec![moved] } else { Vec::new() },
            request: Request::Steps { things, steps },
            limit_s: 150.0,
        }
    }
}
