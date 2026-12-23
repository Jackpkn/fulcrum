//! Bring a thing from one arm's side to the other arm's side: neither arm reaches both places.

use crate::events::{Event, When};
use crate::goal::{Area, Goal, Milestone};
use crate::rng::Rng;
use crate::scene::{Item, Scene, body};
use crate::task::{Episode, Order, Pointed, Request, Task, To};
use fulcrum_mujoco::{ObjectShape, SecondArm};
use fulcrum_types::CommandOp;
use std::f64::consts::PI;

pub const OTHER_BASE_X: f64 = 1.40;
const BAR: Item = Item::new(
    ObjectShape::Box,
    [0.018, 0.07, 0.018],
    0.15,
    [0.2, 0.7, 0.4],
);

pub struct Handoff;

impl Task for Handoff {
    fn name(&self) -> &'static str {
        "handoff"
    }

    fn build(&self, seed: u64, disturbed: bool) -> Episode {
        let mut r = Rng::new(seed, "layout");
        let mut scene = Scene {
            second_arm: Some(SecondArm {
                base: [OTHER_BASE_X, 0.0],
                yaw_rad: PI,
                gripper: true,
            }),
            ..Default::default()
        };
        let from = [0.97 + r.about(0.03), r.about(0.15)];
        let to = [0.40 + r.about(0.03), r.about(0.15)];
        scene.put("bar", BAR, from, 0.0, r.about(0.5));
        scene.keep_clear(to, [0.08, 0.1]);
        let moved = [from[0], from[1] - 0.12 * from[1].signum(), BAR.half[2]];
        let event =
            Event::moves(When::After(r.range(2.0, 8.0)), "bar", moved, r.about(PI)).crowded();
        Episode {
            instruction: "Bring the green bar from the far side to the near side. The two arms must pass it between them.".into(),
            scene,
            goals: vec![
                Milestone::ever(
                    "bar in the shared middle",
                    Goal::within(
                        &body("bar"),
                        Area {
                            frame: None,
                            lo: [0.60, -0.35, 0.0],
                            hi: [0.80, 0.35, 0.06],
                        },
                    ),
                ),
                Milestone::at_end(
                    "bar on the near side",
                    Goal::within(&body("bar"), Area::spot(to, 0.05, 0.06)),
                ),
            ],
            events: if disturbed { vec![event] } else { Vec::new() },
            request: Request::Steps {
                things: vec![Pointed::thing("bar", from)],
                steps: vec![Order::new(
                    CommandOp::Carry,
                    "bar",
                    To::Spot([to[0], to[1], BAR.half[2]]),
                )],
            },
            limit_s: 120.0,
        }
    }
}
