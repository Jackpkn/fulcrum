//! Benchmark tasks in a realistic simulated workcell.
//!
//! A `Task` describes a scene, what must be true at the end, what a person does meanwhile, and the request
//! a planner would send. `World` runs it as a robot backend; a `Solver` sees only that backend and the
//! request. Truth is read by the judge in `goal.rs` and never reaches the solver.
//! `Baseline` is told where things are and what to do; `Vlm` gets a picture and the goal in words.

pub mod baseline;
pub mod events;
pub mod eyes;
pub mod fixtures;
pub mod goal;
pub mod hands;
pub mod planner;
mod pointing;
pub mod realism;
pub mod rng;
pub mod runner;
pub mod scene;
pub mod task;
pub mod tasks;
pub mod vlm;
pub mod world;
