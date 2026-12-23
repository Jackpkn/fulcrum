//! The tasks. Each file holds one kind of work; add a file and a line here for a new one.

mod bin;
mod cable;
mod conveyor;
mod handoff;
mod kitting;
mod plug;
mod screw;
mod single;
mod towel;
mod unpack;

use crate::task::Task;

pub fn all() -> Vec<Box<dyn Task>> {
    vec![
        Box::new(single::Single),
        Box::new(conveyor::Conveyor),
        Box::new(plug::Plug),
        Box::new(screw::Screw),
        Box::new(cable::Cable),
        Box::new(bin::MessyBin),
        Box::new(handoff::Handoff),
        Box::new(towel::Towel),
        Box::new(kitting::Kitting),
        Box::new(unpack::Unpack),
    ]
}

#[cfg(test)]
mod tests;
