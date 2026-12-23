//! Fold a towel once and let go.

use crate::fixtures::towel;
use crate::goal::{Area, Goal, Milestone};
use crate::rng::Rng;
use crate::scene::Scene;
use crate::task::{Episode, Request, Task};

const TOL_M: f64 = 0.045;

pub struct Towel;

impl Task for Towel {
    fn name(&self) -> &'static str {
        "towel"
    }

    /// The surprise is a towel that lies turned, because nobody can carry cloth in one piece.
    fn build(&self, seed: u64, disturbed: bool) -> Episode {
        let mut r = Rng::new(seed, "layout");
        let mut scene = Scene::default();
        let at = [0.46 + r.about(0.02), r.about(0.05)];
        let (small, large) = (r.about(0.1), r.range(0.5, 1.0));
        let turn = if disturbed { large } else { small };
        let corners = towel(&mut scene, "towel", at, turn);
        let meet = |moved: usize, still: usize, label: &str| {
            let area = Area {
                frame: Some(corners[still].clone()),
                lo: [-TOL_M; 3],
                hi: [TOL_M; 3],
            };
            Milestone::at_end(label, Goal::within(&corners[moved], area))
        };
        Episode {
            instruction: "Fold the towel in half so that the right edge lies on the left edge."
                .into(),
            goals: vec![
                meet(0, 1, "near corners together"),
                meet(2, 3, "far corners together"),
                Milestone::at_end(
                    "fold is straight",
                    Goal::Apart {
                        points: [corners[0].clone(), corners[2].clone()],
                        at_least_m: 0.17,
                    },
                ),
                Milestone::at_end(
                    "left edge is straight",
                    Goal::Apart {
                        points: [corners[1].clone(), corners[3].clone()],
                        at_least_m: 0.17,
                    },
                ),
            ],
            scene,
            events: Vec::new(),
            request: Request::Unsupported("no command folds cloth"),
            limit_s: 120.0,
        }
    }
}
