//! Pick things from a moving belt and sort them into two boxes.

use crate::events::{Change, Event, When};
use crate::fixtures::{BELT_TOP, belt, open_box};
use crate::goal::{Goal, Milestone};
use crate::rng::Rng;
use crate::scene::{Item, Scene, body};
use crate::task::{Episode, Order, Pointed, Request, Task, To};
use fulcrum_mujoco::ObjectShape;
use fulcrum_types::CommandOp;

const X: f64 = 0.56;
const SPEED: f64 = 0.012;
const FASTER: f64 = 0.022;
const KINDS: [(&str, Item, [f64; 2]); 2] = [
    (
        "block",
        Item::new(
            ObjectShape::Box,
            [0.021, 0.021, 0.022],
            0.09,
            [0.9, 0.2, 0.2],
        ),
        [0.34, -0.22],
    ),
    (
        "can",
        Item::new(
            ObjectShape::Cylinder,
            [0.021, 0.021, 0.032],
            0.12,
            [0.2, 0.4, 0.9],
        ),
        [0.34, 0.22],
    ),
];

pub struct Conveyor;

impl Task for Conveyor {
    fn name(&self) -> &'static str {
        "conveyor"
    }

    fn build(&self, seed: u64, disturbed: bool) -> Episode {
        let mut r = Rng::new(seed, "layout");
        let mut scene = Scene::default();
        belt(&mut scene, "belt", X, 0.055, SPEED);
        let boxes = KINDS.map(|(kind, _, at)| {
            open_box(
                &mut scene,
                &format!("{kind}_box"),
                at,
                [0.055, 0.075],
                0.045,
                "0.6 0.6 0.65",
            )
        });
        let mut order = [0, 1, 0, 1];
        r.shuffle(&mut order);
        let (mut things, mut steps, mut goals) = (Vec::new(), Vec::new(), Vec::new());
        for (i, k) in order.into_iter().enumerate() {
            let (kind, item, _) = KINDS[k];
            let name = format!("{kind}_{i}");
            let at = [X + r.about(0.02), -0.05 + 0.13 * i as f64 + r.about(0.015)];
            scene.put(&name, item, at, BELT_TOP, r.about(0.6));
            let into = To::Into(format!("{kind}_box"));
            steps.push(Order::new(CommandOp::Carry, &name, into));
            let goal = Goal::within(&body(&name), boxes[k].clone());
            goals.push(Milestone::at_end(format!("{name} in the {kind} box"), goal));
            things.push(Pointed::thing(&name, at));
        }
        things.extend(KINDS.map(|(kind, _, at)| Pointed::container(&format!("{kind}_box"), at)));
        let faster = Event {
            when: When::After(r.range(5.0, 15.0)),
            change: Change::Motor {
                name: "belt".into(),
                value: FASTER,
            },
        };
        Episode {
            instruction: "Take the things off the moving belt. Blocks go in the right box, cans in the left box.".into(),
            scene,
            goals,
            events: if disturbed { vec![faster] } else { Vec::new() },
            request: Request::Steps { things, steps },
            limit_s: 150.0,
        }
    }
}
