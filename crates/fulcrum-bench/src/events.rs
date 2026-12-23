//! What a person or a machine does while the robot works.

/// Where things wait before they are brought in and after they are taken away.
pub const AWAY: [f64; 3] = [-1.3, 0.0, 0.05];

#[derive(Clone, Debug)]
pub enum When {
    /// Seconds after the start.
    After(f64),
    /// As soon as the robot has lifted this object, so the plan is already under way.
    Lifted(String),
}

#[derive(Clone, Debug)]
pub enum Change {
    /// A hand carries a thing somewhere. It waits while the robot is close to either place.
    Move {
        thing: String,
        to: [f64; 3],
        yaw_rad: f64,
        /// Free space needed around the new place; zero to put it among other things.
        room_m: f64,
    },
    /// A machine changes its setting, for example the belt speed.
    Motor { name: String, value: f64 },
}

#[derive(Clone, Debug)]
pub struct Event {
    pub when: When,
    pub change: Change,
}

impl Event {
    pub fn moves(when: When, thing: &str, to: [f64; 3], yaw_rad: f64) -> Self {
        Self {
            when,
            change: Change::Move {
                thing: thing.into(),
                to,
                yaw_rad,
                room_m: 0.05,
            },
        }
    }

    /// Put a thing where others are close, such as in a full bin.
    pub fn crowded(mut self) -> Self {
        if let Change::Move { room_m, .. } = &mut self.change {
            *room_m = 0.0;
        }
        self
    }
}

impl Change {
    pub fn describe(&self) -> String {
        match self {
            Self::Move { thing, to, .. } if to[0] < -1.0 => format!("a person takes {thing} away"),
            Self::Move { thing, .. } => format!("a person moves {thing}"),
            Self::Motor { name, value } => format!("{name} set to {value}"),
        }
    }
}
