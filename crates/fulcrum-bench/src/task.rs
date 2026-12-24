//! The description of a task: everything a run needs, and nothing about how to solve it.

use crate::events::Event;
use crate::fixtures::mark_on_table;
use crate::goal::Milestone;
use crate::realism::Realism;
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

/// What a person says and shows instead of a list of steps.
pub struct Words {
    pub goal: String,
    /// Free places the words speak of as "the black square"; they are painted on the table.
    pub squares: Vec<[f64; 2]>,
    /// A thing the words tell from others only by its looks. Another one like it makes them unclear.
    pub only_one: Option<String>,
}

impl Words {
    pub fn only(goal: impl Into<String>) -> Self {
        Self {
            goal: goal.into(),
            squares: Vec::new(),
            only_one: None,
        }
    }
}

impl Episode {
    /// Leave only words in the request. The scene will be dressed with `realism` and `seed` later.
    pub fn speak(&mut self, task: &dyn Task, realism: &Realism, seed: u64) -> Result<(), String> {
        let words = task.in_words(self)?;
        for at in words.squares {
            mark_on_table(&mut self.scene, at);
        }
        let mut dressed = self.scene.clone();
        realism.dress(&mut dressed, seed);
        if let Some(thing) = words.only_one
            && dressed.how_many_like(&thing) > 1
        {
            return Err(format!("there are two things like the {thing}"));
        }
        self.instruction.clone_from(&words.goal);
        self.request = Request::Words(words.goal);
        Ok(())
    }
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
    /// Only the goal, as a person would say it.
    Words(String),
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
    /// Free places that things are to be put at.
    pub fn spots(&self) -> Vec<[f64; 2]> {
        let Self::Steps { steps, .. } = self else {
            return Vec::new();
        };
        let spot = |o: &Order| match o.to {
            To::Spot([x, y, _]) => Some([x, y]),
            _ => None,
        };
        steps.iter().filter_map(spot).collect()
    }

    pub fn pointed_mut(&mut self) -> Vec<&mut Pointed> {
        match self {
            Self::Steps { things, .. } => things.iter_mut().collect(),
            Self::Sort(o) => vec![&mut o.thick, &mut o.thin],
            Self::Words(_) | Self::Unsupported(_) => Vec::new(),
        }
    }
}

pub trait Task: Sync {
    fn name(&self) -> &'static str;
    /// `disturbed` adds the task's own surprise. The layout must not depend on it.
    fn build(&self, seed: u64, disturbed: bool) -> Episode;
    /// The goal as a person would say it, or why words and a picture cannot tell it.
    fn in_words(&self, ep: &Episode) -> Result<Words, String> {
        Ok(Words::only(&ep.instruction))
    }
}
