//! Today's system: a planner's request carried out by the existing kernel and task runner.

use crate::hands::Hands;
use crate::task::{Request, SortOrder};
use crate::world::Workcell;
use fulcrum_control::task::{Goal, Step};
use fulcrum_types::CommandOp;
use serde::Serialize;

#[derive(Clone, Debug, Default, Serialize)]
pub struct Report {
    /// The system believes it is finished.
    pub claimed: bool,
    pub commands: u32,
    pub notes: Vec<(f64, String)>,
    /// Questions to a vision-language model and the seconds it took to answer them.
    pub asks: u32,
    pub thinking_s: f64,
}

impl Report {
    pub fn note(&mut self, world: &dyn Workcell, text: impl Into<String>) {
        self.notes.push((world.time_s(), text.into()));
    }
}

/// Something that can be asked to do a request.
pub trait Solver: Sync {
    fn name(&self) -> &'static str;
    /// It gets only the goal in words, not the list of steps.
    fn needs_words(&self) -> bool {
        false
    }
    fn solve(&self, world: &mut dyn Workcell, request: &Request) -> Result<Report, String>;
}

pub struct Baseline;

impl Solver for Baseline {
    fn name(&self) -> &'static str {
        "baseline"
    }

    fn solve(&self, world: &mut dyn Workcell, request: &Request) -> Result<Report, String> {
        let mut hands = Hands::new(world)?;
        match request {
            Request::Unsupported(why) => hands.report.note(world, *why),
            Request::Steps { things, steps } => hands.steps(world, things, steps),
            Request::Sort(order) => hands.sort(world, order),
            Request::Words(_) => hands
                .report
                .note(world, "this planner needs a list of steps"),
        }
        Ok(hands.report)
    }
}

impl Hands {
    /// Look, take any thing out of the box, put it where its thickness says, look again.
    fn sort(&mut self, world: &mut dyn Workcell, order: &SortOrder) {
        let trays = [&order.thin, &order.thick].map(|t| self.find(world, t));
        let [Some(thin_tray), Some(thick_tray)] = trays else {
            self.report.note(world, "cannot see both trays");
            return;
        };
        let widest = world.spec().gripper_max_width_m;
        let mut left = Vec::new();
        for i in 0..order.at_most {
            if world.out_of_time() {
                return;
            }
            let seen = self.look(world);
            let takeable = seen.iter().filter(|s| s.is_thing_in(order.from, widest));
            let Some(thing) = takeable.max_by(|a, b| a.top_m.total_cmp(&b.top_m)) else {
                break;
            };
            let thin = thing.half.iter().fold(f64::MAX, |a, b| a.min(*b));
            let thick = 2.0 * thin > order.thickness_m;
            let tray = if thick { thick_tray } else { thin_tray };
            let label = format!("found_{i}");
            let Some(object) = self.name_cluster(world, thing.id, &label, false) else {
                continue;
            };
            let step = Step {
                op: CommandOp::Carry,
                object,
                goal: Goal::In(tray),
            };
            if self.run(world, &[step], &[i + 1], 0, false).is_some() {
                left.push((i, step));
            }
        }
        // Things that were stuck may be free now that others are gone.
        left.retain(|(i, step)| {
            world.out_of_time() || self.run(world, &[*step], &[*i + 1], 0, false).is_some()
        });
        let still_full = self
            .look(world)
            .iter()
            .any(|s| s.is_thing_in(order.from, widest));
        self.report.claimed = left.is_empty() && !still_full && !world.out_of_time();
        if still_full {
            self.report.note(world, "something is left in the box");
        }
    }
}
