//! The robot with a vision-language model as its planner: it gets the goal in words, a picture and nothing else.
//!
//! Picture, plan, act with checks, new picture, until the model sees the goal reached. The world goes on while
//! the model thinks: the simulated time that passes is the time the answer really took.

use crate::baseline::{Report, Solver};
use crate::hands::{Hands, Seen, gap};
use crate::planner::{Answer, Mark, Move, Planner, Question};
use crate::task::{Order, Pointed, Request, To};
use crate::world::Workcell;
use fulcrum_mujoco::Photo;
use fulcrum_mujoco::png::RgbCanvas;
use fulcrum_types::{CommandOp, ObjectKey, ObjectSlot};

const CAMERA: &str = "overhead_cam";
const PICTURE: [usize; 2] = [800, 600];
/// Pictures the model may ask for in one job.
const ASKS: usize = 8;
/// Times in a row that the model may ask for nothing but a new picture.
const LOOKS_AGAIN: usize = 2;
/// A thing moves less than this between two looks while the model thinks.
const DRIFT_M: f64 = 0.03;
const SAME_SIZE_M: f64 = 0.02;
/// How long the robot watches what moves before each picture, and what counts as standing still.
const WATCH_S: f64 = 1.0;
const STILL_M_S: f64 = 0.005;
/// The marks are followed this often.
const LOOK_S: f64 = 0.1;
const NEW: [u8; 3] = [20, 24, 30];
const KNOWN: [u8; 3] = [18, 138, 68];

pub struct Vlm<P>(pub P);

impl<P: Planner> Solver for Vlm<P> {
    fn name(&self) -> &'static str {
        "vlm"
    }

    fn needs_words(&self) -> bool {
        true
    }

    fn solve(&self, world: &mut dyn Workcell, request: &Request) -> Result<Report, String> {
        let Request::Words(goal) = request else {
            return Err("the model gets only words".into());
        };
        let mut job = Job {
            hands: Hands::new(world)?,
            next: 1,
            story: Vec::new(),
            rest: world.state().q,
        };
        let mut idle = 0;
        for _ in 0..ASKS {
            if world.out_of_time() {
                break;
            }
            let (question, mut marked) = job.question(world, goal)?;
            let Some(answer) = job.ask(world, &self.0, &question, &mut marked)? else {
                break;
            };
            if answer.done {
                job.hands.report.claimed = !world.out_of_time();
                break;
            }
            idle = if answer.steps.is_empty() { idle + 1 } else { 0 };
            if idle > LOOKS_AGAIN {
                job.hands.report.note(world, "the model sees no way on");
                break;
            }
            job.act(world, &question, &answer, &marked);
        }
        Ok(job.hands.report)
    }
}

/// A mark and what the robot itself knows about it.
struct Marked {
    number: u32,
    at: [f64; 2],
    z: f32,
    half: [f64; 3],
    /// It has a name and is followed by the robot's memory.
    known: bool,
}

impl Marked {
    fn new(number: u32, seen: &Seen) -> Self {
        Self {
            number,
            at: seen.at,
            z: (seen.top_m - seen.half[2]) as f32,
            half: seen.half,
            known: false,
        }
    }

    fn centre(&self) -> [f32; 3] {
        [self.at[0] as f32, self.at[1] as f32, self.z]
    }
}

fn positions(marked: &[Marked]) -> Vec<[f64; 2]> {
    marked.iter().map(|m| m.at).collect()
}

struct Job {
    hands: Hands,
    /// Number for the next new thing. A thing that was used keeps its number.
    next: u32,
    story: Vec<String>,
    /// Joint angles at the start: the arm waits there, out of the picture.
    rest: Vec<f64>,
}

fn name(number: u32) -> String {
    format!("thing_{number}")
}

impl Job {
    /// Watch for a moment, to see what moves by itself, then take the picture.
    fn question(
        &mut self,
        world: &mut dyn Workcell,
        goal: &str,
    ) -> Result<(Question, Vec<Marked>), String> {
        self.hands.look(world);
        let mut marked = self.known(world);
        for seen in self.hands.seen() {
            marked.push(Marked::new(self.next, &seen));
            self.next += 1;
        }
        let (start, since) = (positions(&marked), world.time_s());
        self.wait(world, WATCH_S, &mut marked);
        let watched_s = (world.time_s() - since).max(LOOK_S);

        let mut photo = world.photo(CAMERA, PICTURE)?;
        let mut marks = Vec::new();
        for (m, was) in marked.iter().zip(start) {
            let Some(pixel) = photo.pixel_of(m.centre()) else {
                continue;
            };
            let speed = [0, 1].map(|i| (m.at[i] - was[i]) / watched_s);
            let ahead = [0, 1].map(|i| m.at[i] + speed[i]);
            let moves = speed[0].hypot(speed[1]) > STILL_M_S;
            marks.push(Mark {
                number: m.number,
                pixel,
                size_cm: m.half.map(|h| 200.0 * h),
                next: photo
                    .pixel_of([ahead[0] as f32, ahead[1] as f32, m.z])
                    .filter(|_| moves),
            });
        }
        for m in &marks {
            let known = marked.iter().any(|k| k.number == m.number && k.known);
            let colour = if known { KNOWN } else { NEW };
            draw(&mut photo, m.pixel, m.number, colour);
        }
        let question = Question {
            goal: goal.into(),
            sides: sides(&photo),
            photo,
            marks,
            story: self.story.clone(),
        };
        Ok((question, marked))
    }

    /// Things with a name that are in sight now.
    fn known(&self, world: &dyn Workcell) -> Vec<Marked> {
        let mem = &self.hands.kernel.mem;
        let now = world.state().timestamp_ns;
        let age = self.hands.kernel.cfg.spatial.tracking_max_age_ns;
        let number = |o: &ObjectSlot| {
            let name = self.hands.name_of(o.key)?;
            name.strip_prefix("thing_")?.parse().ok()
        };
        let in_sight = |o: &&ObjectSlot| mem.objects.require_observed(o.key, now, age).is_ok();
        let marked = |o: &ObjectSlot| {
            Some(Marked {
                number: number(o)?,
                at: [o.pos_world[0].into(), o.pos_world[1].into()],
                z: o.pos_world[2],
                half: o.half_extents.map(f64::from),
                known: true,
            })
        };
        let slots = mem.objects.active_slots().iter();
        slots.filter(in_sight).filter_map(marked).collect()
    }

    /// The answer, or nothing if it cannot be used the second time either. The world goes on meanwhile.
    fn ask(
        &mut self,
        world: &mut dyn Workcell,
        planner: &dyn Planner,
        question: &Question,
        marked: &mut [Marked],
    ) -> Result<Option<Answer>, String> {
        for _ in 0..2 {
            let reply = planner.ask(question)?;
            let took = reply.took.as_secs_f64();
            self.hands.report.asks += 1;
            self.hands.report.thinking_s += took;
            self.wait(world, took, marked);
            match question.check(&reply.text) {
                Ok(answer) => {
                    let plan: Vec<String> = answer.steps.iter().map(Move::words).collect();
                    let plan = match (answer.done, plan.is_empty()) {
                        (true, _) => "done".into(),
                        (false, true) => "look again".into(),
                        _ => plan.join(", "),
                    };
                    let note = format!("VLM {took:.0} s: {plan} ({})", answer.why);
                    self.hands.report.note(world, note);
                    return Ok(Some(answer));
                }
                Err(e) => {
                    self.hands
                        .report
                        .note(world, format!("VLM answer unusable: {e}"));
                }
            }
        }
        Ok(None)
    }

    /// Hold still and follow the marked things, which may be on a belt, until the answer is there.
    fn wait(&mut self, world: &mut dyn Workcell, seconds: f64, marked: &mut [Marked]) {
        let until = world.time_s() + seconds;
        while world.time_s() < until && !world.out_of_time() {
            self.hands.kernel.wait_at(world, &self.rest, LOOK_S);
            follow(marked, &self.hands.seen());
            for now in self.known(world) {
                if let Some(m) = marked.iter_mut().find(|m| m.number == now.number) {
                    *m = now;
                }
            }
        }
    }

    fn act(
        &mut self,
        world: &mut dyn Workcell,
        question: &Question,
        answer: &Answer,
        marked: &[Marked],
    ) {
        if answer.steps.is_empty() {
            let why = &answer.why;
            self.story
                .push(format!("You asked for a new picture: {why}"));
            return;
        }
        let (things, orders) = order(question, answer, marked);
        let before = self.hands.report.notes.len();
        self.hands.steps(world, &things, &orders);
        // Only the model decides when the goal is reached.
        self.hands.report.claimed = false;
        let plan: Vec<String> = answer
            .steps
            .iter()
            .zip(1..)
            .map(|(s, i)| format!("step {i}: {}", s.words()))
            .collect();
        let came_of_it = outcome(&self.hands.report.notes[before..]);
        self.story
            .push(format!("You asked for: {}.", plan.join("; ")));
        self.story.push(format!("The robot reports: {came_of_it}."));
        if let Some(last) = answer.steps.last() {
            self.step_back(world, &name(last.thing()));
        }
    }

    /// Out of the picture, so that the model sees what was done.
    fn step_back(&mut self, world: &mut dyn Workcell, last: &str) {
        let touching = self.hands.known(last).unwrap_or(ObjectKey::EMPTY);
        if let Err(f) = self.hands.kernel.step_back(world, &self.rest, touching) {
            let note = format!("the arm stays where it is: {:?}", f.kind);
            self.hands.report.note(world, note);
        }
    }
}

/// The model's steps for the hands. `Question::check` has made sure that every number and place exists.
fn order(question: &Question, answer: &Answer, marked: &[Marked]) -> (Vec<Pointed>, Vec<Order>) {
    let is_filled = |n: u32| {
        answer
            .steps
            .iter()
            .any(|s| matches!(s, Move::PutIn { target, .. } if *target == n))
    };
    let used = |m: &&Marked| {
        let by = |s: &Move| s.thing() == m.number || s.target() == Some(m.number);
        answer.steps.iter().any(by)
    };
    let things = marked.iter().filter(used).map(|m| Pointed {
        container: is_filled(m.number),
        ..Pointed::thing(&name(m.number), m.at)
    });
    let to_order = |step: &Move| {
        let (op, to) = match *step {
            Move::PutIn { target, .. } => (CommandOp::Carry, To::Into(name(target))),
            Move::PutOn { target, .. } => (CommandOp::Carry, To::Thing(name(target))),
            Move::PushInto { target, .. } => (CommandOp::Insert, To::Thing(name(target))),
            Move::PutAt { thing, pixel } => {
                let [x, y] = question.table_at(pixel)?.map(f64::from);
                let half = marked.iter().find(|m| m.number == thing)?.half;
                (CommandOp::Carry, To::Spot([x, y, half[2]]))
            }
        };
        Some(Order::new(op, &name(step.thing()), to))
    };
    (
        things.collect(),
        answer.steps.iter().filter_map(to_order).collect(),
    )
}

/// What came of the steps, without the numbers only an engineer needs.
fn outcome(events: &[(f64, String)]) -> String {
    let words: Vec<&str> = events
        .iter()
        .map(|(_, e)| e.split(" (code").next().unwrap_or(e))
        .collect();
    if words.is_empty() {
        "nothing could be done".into()
    } else {
        words.join(", ")
    }
}

/// Every mark goes along with the thing it was put on. Each thing is given to one mark only.
fn follow(marked: &mut [Marked], seen: &[Seen]) {
    let mut taken = vec![false; seen.len()];
    for m in marked.iter_mut().filter(|m| !m.known) {
        let like = |s: &Seen| (0..3).all(|i| (s.half[i] - m.half[i]).abs() < SAME_SIZE_M);
        let next = seen
            .iter()
            .enumerate()
            .filter(|(i, s)| !taken[*i] && gap(s.at, m.at) < DRIFT_M && like(s))
            .min_by(|a, b| gap(a.1.at, m.at).total_cmp(&gap(b.1.at, m.at)));
        if let Some((i, s)) = next {
            taken[i] = true;
            m.at = s.at;
        }
    }
}

fn draw(photo: &mut Photo, pixel: [i32; 2], number: u32, colour: [u8; 3]) {
    let mut canvas = RgbCanvas {
        width: photo.width as i32,
        height: photo.height as i32,
        buf: &mut photo.rgb,
    };
    canvas.draw_badge(pixel[0], pixel[1], &number.to_string(), colour);
}

/// Left and right are the robot's own, whatever way the camera looks.
fn sides(photo: &Photo) -> String {
    let side = |axis: usize| {
        let along = [
            photo.camera.cam_rot[3 * axis],
            photo.camera.cam_rot[3 * axis + 1],
        ];
        match (
            along[0].abs() > along[1].abs(),
            along[0] > 0.0,
            along[1] > 0.0,
        ) {
            (true, true, _) => "right",
            (true, false, _) => "left",
            (false, _, true) => "top",
            (false, _, false) => "bottom",
        }
    };
    let other = |s: &str| match s {
        "right" => "left",
        "left" => "right",
        "top" => "bottom",
        _ => "top",
    };
    let (front, left) = (side(0), side(1));
    format!(
        "The robot stands at the {} of the picture and looks towards the {front}. Its left is the {left} side of the picture, its right is the {} side. Left and right in the goal are the robot's.",
        other(front),
        other(left)
    )
}

#[cfg(test)]
mod tests;
