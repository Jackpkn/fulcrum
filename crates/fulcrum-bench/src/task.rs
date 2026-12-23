//! The description of a task: everything a run needs, and nothing about how to solve it.

use crate::events::Event;
use crate::goal::Milestone;
use crate::scene::Scene;
use fulcrum_types::CommandOp;

pub struct Episode {
    pub instruction: String,
    pub scene: Scene,
    pub goals: Vec<Milestone>,
    pub events: Vec<Event>,
    pub request: Request,
    /// Simulated seconds after which the score is fixed.
    pub limit_s: f64,
}

/// What a planner that has seen the first picture asks for. Things are pointed at by where they are in that
/// picture (`World::point` fills this in), so finding the right thing at the start is assumed to be correct.
#[derive(Clone, Debug)]
pub enum Request {
    Steps {
        things: Vec<Pointed>,
        steps: Vec<Order>,
    },
    /// Empty a container of unknown things and sort them by thickness.
    Sort(SortOrder),
    /// Today's command set has nothing for this.
    Unsupported(&'static str),
}

#[derive(Clone, Debug)]
pub struct Pointed {
    pub name: String,
    pub at: [f64; 2],
    /// An open box that things are put into or taken from.
    pub container: bool,
}

impl Pointed {
    pub fn thing(name: &str, at: [f64; 2]) -> Self {
        Self {
            name: name.into(),
            at,
            container: false,
        }
    }

    pub fn container(name: &str, at: [f64; 2]) -> Self {
        Self {
            container: true,
            ..Self::thing(name, at)
        }
    }
}

#[derive(Clone, Debug)]
pub struct Order {
    pub op: CommandOp,
    pub thing: String,
    pub to: To,
}

#[derive(Clone, Debug)]
pub enum To {
    /// Object centre.
    Spot([f64; 3]),
    Thing(String),
    Into(String),
}

#[derive(Clone, Debug)]
pub struct SortOrder {
    /// Centre and half size of the container to empty.
    pub from: ([f64; 2], [f64; 2]),
    /// Things whose thinnest side is longer than this go to `thick`, the others to `thin`.
    pub thickness_m: f64,
    pub thick: Pointed,
    pub thin: Pointed,
    pub at_most: usize,
}

impl Order {
    pub fn new(op: CommandOp, thing: &str, to: To) -> Self {
        Self {
            op,
            thing: thing.into(),
            to,
        }
    }
}

impl Request {
    pub fn pointed_mut(&mut self) -> Vec<&mut Pointed> {
        match self {
            Self::Steps { things, .. } => things.iter_mut().collect(),
            Self::Sort(o) => vec![&mut o.thick, &mut o.thin],
            Self::Unsupported(_) => Vec::new(),
        }
    }
}

pub trait Task: Sync {
    fn name(&self) -> &'static str;
    /// `disturbed` adds the task's own surprise. The layout must not depend on it.
    fn build(&self, seed: u64, disturbed: bool) -> Episode;
}
