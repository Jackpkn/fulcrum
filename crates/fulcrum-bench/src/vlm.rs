//! The robot with a vision-language model as its planner: it gets the goal in words, a picture and nothing else.
//!
//! Picture, plan, act with checks, new picture, until the model sees the goal reached. The world goes on while
//! the model thinks: the simulated time that passes is the time the answer really took. If a step has to be given
//! up while others are still to be done, the model is asked at once and the robot goes on meanwhile.
//!
//! The simulation stands still while the program waits for an answer, so the answer is known before its time has
//! come. What it speaks of is named in the picture it was given, as a robot would do that replays its last
//! seconds of pictures. No motion uses an answer before its time.

mod marks;

use crate::baseline::{Report, Solver};
use crate::hands::{Hands, Seen};
use crate::planner::{Answer, Move, Planner, Question, Ref};
use crate::pointing::{self, CAMERA, PICTURE};
use crate::task::{Order, Pointed, Request, To};
use crate::world::Workcell;
use fulcrum_mujoco::Photo;
use fulcrum_types::{CommandOp, ObjectKey};
use marks::{DRIFT_M, LOOK_S, Marked};

/// Pictures the model may ask for in one job.
const ASKS: u32 = 10;
/// Times in a row that the model may ask for nothing but a new picture.
const LOOKS_AGAIN: usize = 2;
/// How long the robot watches the scene before a picture, with time to spare and in the middle of its work.
const WATCH_S: f64 = 1.0;
const GLANCE_S: f64 = 0.6;
/// A joint this close to its resting angle is there.
const AT_REST_RAD: f64 = 0.1;
/// Start of the notes about what the model said.
const VLM: &str = "VLM";
const NAME: &str = "thing_";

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
        let mut hands = Hands::new(world)?;
        let mut talk = Talk {
            planner: &self.0,
            goal,
            next: 1,
            story: Vec::new(),
            rest: world.state().q,
            answer_s: 0.0,
        };
        talk.work(&mut hands, world)?;
        Ok(hands.report)
    }
}

/// The model's steps with a number for every thing.
struct Plan {
    answer: Answer,
    marked: Vec<Marked>,
    question: Question,
}

/// All that is said between the robot and the model in one job.
struct Talk<'a> {
    planner: &'a dyn Planner,
    goal: &'a str,
    /// Number for the next new thing. A thing that was used keeps its number.
    next: u32,
    story: Vec<String>,
    /// Joint angles at the start: the arm waits there, out of the picture.
    rest: Vec<f64>,
    /// When the model has thought about the last question.
    answer_s: f64,
}

fn name(number: u32) -> String {
    format!("{NAME}{number}")
}

/// The number of a thing in a finished plan; `Talk::resolve` has left no pixels in it.
fn number(r: Ref) -> u32 {
    match r {
        Ref::Mark(n) => n,
        Ref::Pixel(_) => 0,
    }
}

impl Talk<'_> {
    fn work(&mut self, hands: &mut Hands, world: &mut dyn Workcell) -> Result<(), String> {
        let (mut idle, mut early) = (0, None);
        loop {
            // An answer to an earlier question may still be on its way.
            self.wait_for_model(hands, world);
            let plan = match early.take() {
                Some(plan) => plan,
                None if hands.report.asks >= ASKS || world.out_of_time() => return Ok(()),
                None => match self.ask(hands, world, WATCH_S, None)? {
                    Some(plan) => plan,
                    None => return Ok(()),
                },
            };
            self.wait_for_model(hands, world);
            if world.out_of_time() {
                return Ok(());
            }
            if plan.question.at_work.is_some() && plan.answer.steps.is_empty() {
                // A picture of unfinished work cannot show that all is done.
                continue;
            }
            if plan.answer.done {
                hands.report.claimed = true;
                return Ok(());
            }
            if plan.answer.steps.is_empty() {
                idle += 1;
                if idle > LOOKS_AGAIN {
                    hands.report.note(world, "the model sees no way on");
                    return Ok(());
                }
                self.story.push("You got a new picture.".into());
                continue;
            }
            idle = 0;
            early = self.act(hands, world, &plan)?;
        }
    }

    /// Show the scene and get a plan, or nothing if the answer cannot be used the second time either. The plan
    /// must not be used before `answer_s`.
    fn ask(
        &mut self,
        hands: &mut Hands,
        world: &mut dyn Workcell,
        watch_s: f64,
        at_work: Option<String>,
    ) -> Result<Option<Plan>, String> {
        let hold = self.hold(world);
        let mut marked = marks::watch(hands, world, &hold, watch_s, &mut self.next);
        let (mut question, clean) = marks::show(world, &marked, self.goal, &self.story)?;
        question.at_work = at_work;
        self.answer_s = world.time_s();
        for _ in 0..2 {
            let reply = self.planner.ask(&question)?;
            let took_s = reply.took.as_secs_f64();
            self.answer_s += took_s;
            hands.report.asks += 1;
            hands.report.thinking_s += took_s;
            match question.check(&reply.text) {
                Ok(answer) => {
                    note(hands, world, took_s, &answer);
                    let answer = self.resolve(hands, world, answer, &mut marked, &clean);
                    return Ok(Some(Plan {
                        answer,
                        marked,
                        question,
                    }));
                }
                Err(e) => {
                    let note = format!("{VLM} answer unusable: {e}");
                    hands.report.note(world, note);
                }
            }
        }
        Ok(None)
    }

    /// Give a name to everything the answer speaks of, and a number to what was only pointed at. The model is
    /// told which steps cannot be done.
    fn resolve(
        &mut self,
        hands: &mut Hands,
        world: &mut dyn Workcell,
        answer: Answer,
        marked: &mut Vec<Marked>,
        clean: &Photo,
    ) -> Answer {
        let mut steps = Vec::new();
        for step in &answer.steps {
            let found = step.with(|r| self.find(hands, world, r, marked, clean));
            match found {
                Some(s) if s.target() != Some(s.thing()) => steps.push(s),
                Some(s) => {
                    let what = format!(
                        "Left out \"{}\": that is one and the same thing.",
                        s.words()
                    );
                    self.story.push(what);
                }
                None => {
                    let what = format!("Left out \"{}\": no single thing there.", step.words());
                    self.story.push(what);
                }
            }
        }
        Answer { steps, ..answer }
    }

    /// The number of a thing that has a name from now on.
    fn find(
        &mut self,
        hands: &mut Hands,
        world: &mut dyn Workcell,
        r: Ref,
        marked: &mut Vec<Marked>,
        clean: &Photo,
    ) -> Option<Ref> {
        let number = match r {
            Ref::Mark(n) => n,
            Ref::Pixel(p) => {
                let thing = pointing::look_at(hands, clean, p)?;
                let seen = Seen::cluster(&thing);
                // It may have a number after all, or be pointed at for the second time.
                let same = |m: &&Marked| m.seen.is_like(&seen) && m.seen.is_at(&seen);
                let known = marked.iter().find(same).map(|m| m.number);
                let n = match known {
                    Some(n) => n,
                    None => {
                        let n = self.next;
                        if !hands.name_pointed(world, &name(n), &thing) {
                            return None;
                        }
                        self.next += 1;
                        marked.push(Marked::new(n, seen, world.time_s()));
                        n
                    }
                };
                let [u, v] = p;
                self.story
                    .push(format!("What you pointed at {u:.0},{v:.0} is number {n}."));
                n
            }
        };
        if hands.known(&name(number)).is_none() {
            let m = marked.iter().find(|m| m.number == number)?;
            hands.name_seen(world, &name(number), &m.seen, DRIFT_M);
        }
        Some(Ref::Mark(number))
    }

    /// Where the arm waits: at its resting place, or right here if it did not get there. Nothing but a planned
    /// path may lead it away from things.
    fn hold(&self, world: &dyn Workcell) -> Vec<f64> {
        let now = world.state().q;
        let far = now
            .iter()
            .zip(&self.rest)
            .any(|(a, b)| (a - b).abs() > AT_REST_RAD);
        if far { now } else { self.rest.clone() }
    }

    /// Hold still until the model has answered.
    fn wait_for_model(&self, hands: &mut Hands, world: &mut dyn Workcell) {
        let hold = self.hold(world);
        while world.time_s() < self.answer_s && !world.out_of_time() {
            hands.kernel.wait_at(world, &hold, LOOK_S);
        }
    }

    /// Carry out a plan. Returns the plan for afterwards if the model was asked meanwhile.
    fn act(
        &mut self,
        hands: &mut Hands,
        world: &mut dyn Workcell,
        plan: &Plan,
    ) -> Result<Option<Plan>, String> {
        let steps = &plan.answer.steps;
        let (things, orders) = order(&plan.question, &plan.answer, &plan.marked);
        let before = hands.report.notes.len();
        let numbered = steps.iter().zip(1..);
        let asked: Vec<String> = numbered
            .map(|(s, i)| format!("step {i}: {}", s.words()))
            .collect();
        self.story
            .push(format!("You asked for: {}.", asked.join("; ")));
        let mut early = Ok(None);
        hands.steps_with(world, &things, &orders, &mut |hands, world, given_up| {
            // One question at a time.
            let free = matches!(early, Ok(None)) && world.time_s() >= self.answer_s;
            let ask = free && hands.report.asks < ASKS;
            if ask {
                // A hand that got stuck is too close to something for the next step, and hides the scene.
                self.step_back(hands, world, &given_up.thing);
                let so_far = outcome(&hands.report.notes[before..]);
                let now = format!("So far: {so_far}. The robot goes on with the steps after that.");
                early = self.ask(hands, world, GLANCE_S, Some(now));
            }
            // The model was told of this step and says what is to become of it.
            ask && matches!(early, Ok(Some(_)))
        });
        // Only the model decides when the goal is reached.
        hands.report.claimed = false;
        let came_of_it = outcome(&hands.report.notes[before..]);
        self.story.push(format!("The robot reports: {came_of_it}."));
        let early = early?;
        let usable = |p: &Plan| !p.answer.steps.is_empty() && world.time_s() >= self.answer_s;
        if !early.as_ref().is_some_and(usable)
            && let Some(last) = steps.last()
        {
            self.step_back(hands, world, &name(number(last.thing())));
        }
        Ok(early)
    }

    /// Out of the picture, so that the model sees what was done.
    fn step_back(&self, hands: &mut Hands, world: &mut dyn Workcell, last: &str) {
        let touching = hands.known(last).unwrap_or(ObjectKey::EMPTY);
        if let Err(f) = hands.kernel.step_back(world, &self.rest, touching) {
            let note = format!("the arm stays where it is: {:?}", f.kind);
            hands.report.note(world, note);
        }
    }
}

fn note(hands: &mut Hands, world: &dyn Workcell, took_s: f64, answer: &Answer) {
    let plan: Vec<String> = answer.steps.iter().map(Move::words).collect();
    let plan = match (answer.done, plan.is_empty()) {
        (true, _) => "done".into(),
        (false, true) => "look again".into(),
        _ => plan.join(", "),
    };
    let note = format!("{VLM} {took_s:.0} s: {plan} ({})", answer.why);
    hands.report.note(world, note);
}

/// The model's steps for the hands. `Question::check` has made sure that every number and place exists.
fn order(question: &Question, answer: &Answer, marked: &[Marked]) -> (Vec<Pointed>, Vec<Order>) {
    let is_filled = |n: u32| {
        answer
            .steps
            .iter()
            .any(|s| matches!(s, Move::PutIn { target, .. } if number(*target) == n))
    };
    let used = |m: &&Marked| {
        let by = |s: &Move| {
            let of = |r: Ref| r == Ref::Mark(m.number);
            of(s.thing()) || s.target().is_some_and(of)
        };
        answer.steps.iter().any(by)
    };
    let things = marked.iter().filter(used).map(|m| Pointed {
        container: is_filled(m.number),
        ..Pointed::thing(&name(m.number), m.seen.at)
    });
    let to_order = |step: &Move| {
        let (op, to) = match *step {
            Move::PutIn { target, .. } => (CommandOp::Carry, To::Into(name(number(target)))),
            Move::PutOn { target, .. } => (CommandOp::Carry, To::Thing(name(number(target)))),
            Move::PushInto { target, .. } => (CommandOp::Insert, To::Thing(name(number(target)))),
            Move::PutAt { thing, pixel } => {
                let [x, y] = question.table_at(pixel)?.map(f64::from);
                let thing = marked.iter().find(|m| Ref::Mark(m.number) == thing)?;
                (CommandOp::Carry, To::Spot([x, y, thing.seen.half[2]]))
            }
        };
        Some(Order::new(op, &name(number(step.thing())), to))
    };
    (
        things.collect(),
        answer.steps.iter().filter_map(to_order).collect(),
    )
}

/// What came of the steps, without what the model said itself and the numbers only an engineer needs.
fn outcome(events: &[(f64, String)]) -> String {
    let words: Vec<&str> = events
        .iter()
        .filter(|(_, e)| !e.starts_with(VLM))
        .map(|(_, e)| e.split(" (code").next().unwrap_or(e))
        .collect();
    if words.is_empty() {
        "nothing could be done".into()
    } else {
        words.join(", ")
    }
}

#[cfg(test)]
mod tests;
