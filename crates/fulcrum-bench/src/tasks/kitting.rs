//! Twenty steps: sort ten things into two boxes, then lay them out again on given places.

use crate::events::{AWAY, Event, When};
use crate::fixtures::open_box;
use crate::goal::{Area, Goal, Milestone};
use crate::rng::Rng;
use crate::scene::{Item, Scene, body};
use crate::task::{Episode, Order, Pointed, Request, Task, To, Words};
use fulcrum_mujoco::ObjectShape;
use fulcrum_types::CommandOp;

const KINDS: [(&str, Item); 2] = [
    (
        "block",
        Item::new(
            ObjectShape::Box,
            [0.016, 0.016, 0.024],
            0.08,
            [0.9, 0.3, 0.2],
        ),
    ),
    (
        "can",
        Item::new(
            ObjectShape::Cylinder,
            [0.016, 0.016, 0.030],
            0.09,
            [0.2, 0.45, 0.9],
        ),
    ),
];
const BOXES: [[f64; 2]; 2] = [[0.32, -0.17], [0.32, 0.17]];
const BOX_HALF: [f64; 2] = [0.045, 0.15];
const EACH: usize = 5;

/// Places on the table: two rows of five.
fn place(i: usize) -> [f64; 2] {
    [
        0.48 + 0.11 * (i / EACH) as f64,
        -0.24 + 0.12 * (i % EACH) as f64,
    ]
}

fn name_of(i: usize) -> String {
    format!("{}_{}", KINDS[i % 2].0, i / 2)
}

fn name_box(k: usize) -> String {
    format!("{}_box", KINDS[k].0)
}

/// One thing is taken away for good, two others are moved, the last one late and beside the rows.
fn surprises(r: &mut Rng, gone: usize, starts: &[usize]) -> Vec<Event> {
    let height = |i: usize| KINDS[i % 2].1.half[2];
    let early = (gone + 1 + r.below(9)) % 10;
    let late = (0..10)
        .map(|k| (early + 1 + k) % 10)
        .find(|i| *i != gone && *i != early)
        .expect("ten things");
    let near = place(starts[early]).map(|c| c + r.about(0.03));
    let side = if r.below(2) == 0 { -0.33 } else { 0.33 };
    vec![
        Event::moves(When::After(r.range(20.0, 60.0)), &name_of(gone), AWAY, 0.0),
        Event::moves(
            When::After(r.range(3.0, 20.0)),
            &name_of(early),
            [near[0], near[1], height(early)],
            r.about(1.5),
        ),
        Event::moves(
            When::After(r.range(150.0, 250.0)),
            &name_of(late),
            [0.535, side, height(late)],
            r.about(1.5),
        ),
    ]
}

pub struct Kitting;

impl Task for Kitting {
    fn name(&self) -> &'static str {
        "kitting_20_steps"
    }

    fn build(&self, seed: u64, disturbed: bool) -> Episode {
        let mut r = Rng::new(seed, "layout");
        let mut scene = Scene::default();
        for side in [-0.33, 0.33] {
            scene.keep_clear([0.535, side], [0.04; 2]);
        }
        let areas = [0, 1].map(|k| {
            open_box(
                &mut scene,
                &name_box(k),
                BOXES[k],
                BOX_HALF,
                0.035,
                "0.6 0.6 0.65",
            )
        });
        let (mut starts, mut ends): (Vec<_>, Vec<_>) = ((0..10).collect(), (0..10).collect());
        r.shuffle(&mut starts);
        r.shuffle(&mut ends);
        let (mut things, mut pack, mut lay, mut goals) = (vec![], vec![], vec![], vec![]);
        // The person takes one thing away for good; the rest of the work must still be finished.
        let gone = r.below(10);
        for i in 0..10 {
            let k = i % 2;
            let (item, name) = (KINDS[k].1, name_of(i));
            let at = place(starts[i]).map(|c| c + r.about(0.01));
            scene.put(&name, item, at, 0.0, r.about(0.5));
            let into = To::Into(name_box(k));
            pack.push(Order::new(CommandOp::Carry, &name, into));
            let to = place(ends[i]);
            let rest = [to[0], to[1], item.half[2]];
            lay.push(Order::new(CommandOp::Carry, &name, To::Spot(rest)));
            if !(disturbed && i == gone) {
                let b = body(&name);
                goals.push(Milestone::ever(
                    format!("{name} sorted"),
                    Goal::within(&b, areas[k].clone()),
                ));
                goals.push(Milestone::at_end(
                    format!("{name} on its place"),
                    Goal::within(&b, Area::spot(to, 0.04, 0.06)),
                ));
            }
            things.push(Pointed::thing(&name, at));
        }
        things.extend([0, 1].map(|k| Pointed::container(&name_box(k), BOXES[k])));
        let events = if disturbed {
            surprises(&mut r, gone, &starts)
        } else {
            Vec::new()
        };
        Episode {
            instruction: "Sort the red blocks and blue cans into their boxes. When all are sorted, lay each one on its marked place.".into(),
            scene,
            goals,
            events,
            request: Request::Steps {
                things,
                steps: [pack, lay].concat(),
            },
            limit_s: 600.0,
        }
    }

    fn in_words(&self, _: &Episode) -> Result<Words, String> {
        Err("which thing goes to which place is not said".into())
    }
}
