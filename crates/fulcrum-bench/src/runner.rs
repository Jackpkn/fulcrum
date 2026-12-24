//! Runs tasks over seeds and conditions in parallel and writes one JSON line per run.

use crate::baseline::{Report, Solver};
use crate::realism::Realism;
use crate::task::Task;
use crate::world::{Verdict, World};
use fulcrum_memory::eyes::Eyes;
use fulcrum_mujoco::CameraImage;
use serde::Serialize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Cell {
    pub messy: bool,
    pub disturbed: bool,
}

impl Cell {
    pub const ALL: [Self; 4] = [
        Self::new(false, false),
        Self::new(false, true),
        Self::new(true, false),
        Self::new(true, true),
    ];

    pub const fn new(messy: bool, disturbed: bool) -> Self {
        Self { messy, disturbed }
    }

    pub fn label(self) -> &'static str {
        match (self.messy, self.disturbed) {
            (false, false) => "clean",
            (false, true) => "clean+surprise",
            (true, false) => "messy",
            (true, true) => "messy+surprise",
        }
    }
}

impl Job<'_> {
    pub fn realism(&self) -> Realism {
        let base = if self.cell.messy {
            Realism::messy(self.seed)
        } else {
            Realism::default()
        };
        Realism {
            camera: self.camera,
            eyes: self.eyes.cloned(),
            ..base
        }
    }
}

#[derive(Clone, Copy)]
pub struct Job<'a> {
    pub task: &'a dyn Task,
    pub cell: Cell,
    pub seed: u64,
    pub camera: CameraImage,
    pub eyes: Option<&'a Arc<Eyes>>,
}

#[derive(Debug, Serialize)]
pub struct Row {
    pub task: &'static str,
    pub cell: &'static str,
    pub seed: u64,
    pub solver: &'static str,
    /// Set when the run broke down; it then counts as failed.
    pub error: Option<String>,
    pub verdict: Option<Verdict>,
    pub report: Option<Report>,
    pub wall_s: f64,
}

impl Row {
    pub fn done(&self) -> bool {
        self.verdict.as_ref().is_some_and(|v| v.done)
    }
    pub fn progress(&self) -> f64 {
        self.verdict.as_ref().map_or(0.0, |v| v.progress)
    }
    pub fn claimed(&self) -> bool {
        self.report.as_ref().is_some_and(|r| r.claimed)
    }
}

pub struct Settings {
    pub workers: usize,
    /// Save every run here so it can be filmed.
    pub record: Option<PathBuf>,
}

fn attempt(
    job: Job<'_>,
    solver: &dyn Solver,
    record: Option<&PathBuf>,
) -> Result<(Verdict, Report), String> {
    let mut episode = job.task.build(job.seed, job.cell.disturbed);
    let realism = job.realism();
    if solver.needs_words() {
        episode.speak(job.task, &realism, job.seed)?;
    }
    let mut world = World::new(&episode, &realism, job.seed)?;
    let stem = record.map(|d| {
        d.join(format!(
            "{}_{}_{}",
            job.task.name(),
            job.cell.label(),
            job.seed
        ))
    });
    if let Some(s) = &stem {
        world
            .record_to(&s.with_extension("jsonl"))
            .map_err(|e| e.to_string())?;
    }
    let report = {
        let request = world.point(&episode.request);
        solver.solve(&mut world, &request)?
    };
    let verdict = world.finish();
    if let Some(s) = &stem {
        let story = serde_json::json!({
            "instruction": episode.instruction, "verdict": verdict, "report": report,
        });
        std::fs::write(s.with_extension("story.json"), story.to_string())
            .map_err(|e| e.to_string())?;
    }
    Ok((verdict, report))
}

fn run_one(job: Job<'_>, solver: &dyn Solver, record: Option<&PathBuf>) -> Row {
    let t0 = Instant::now();
    let result = catch_unwind(AssertUnwindSafe(|| attempt(job, solver, record)));
    let (outcome, error) = match result {
        Ok(Ok(o)) => (Some(o), None),
        Ok(Err(e)) => (None, Some(e)),
        Err(p) => {
            let text = p.downcast_ref::<String>().cloned();
            let text = text.or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            (None, Some(format!("crashed: {}", text.unwrap_or_default())))
        }
    };
    let (verdict, report) = outcome.unzip();
    Row {
        task: job.task.name(),
        cell: job.cell.label(),
        seed: job.seed,
        solver: solver.name(),
        error,
        verdict,
        report,
        wall_s: t0.elapsed().as_secs_f64(),
    }
}

/// Run all jobs; `each` sees every row as soon as it is ready.
pub fn run(
    jobs: &[Job<'_>],
    solver: &dyn Solver,
    set: &Settings,
    each: &(dyn Fn(&Row) + Sync),
) -> Vec<Row> {
    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..set.workers.max(1))
            .map(|_| {
                s.spawn(|| {
                    let mut rows = Vec::new();
                    while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let row = run_one(*job, solver, set.record.as_ref());
                        each(&row);
                        rows.push(row);
                    }
                    rows
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| {
                w.join()
                    .expect("a worker only stops when the jobs are finished")
            })
            .collect()
    })
}

/// One line per task: finished runs and mean progress in every condition.
pub fn table(rows: &[Row]) -> String {
    let mut tasks: Vec<&str> = Vec::new();
    for r in rows {
        if !tasks.contains(&r.task) {
            tasks.push(r.task);
        }
    }
    tasks.sort_unstable();
    let mut out = String::from("| task |");
    for c in Cell::ALL {
        out += &format!(" {} |", c.label());
    }
    out += " wrongly said done |\n|---|---|---|---|---|---|\n";
    for t in tasks {
        out += &format!("| {t} |");
        for c in Cell::ALL {
            let r: Vec<_> = rows
                .iter()
                .filter(|r| r.task == t && r.cell == c.label())
                .collect();
            if r.is_empty() {
                out += " - |";
                continue;
            }
            let done = r.iter().filter(|r| r.done()).count();
            let part = r.iter().map(|r| r.progress()).sum::<f64>() / r.len() as f64;
            out += &format!(" {done}/{} ({:.0}%)", r.len(), 100.0 * part);
            if c.disturbed {
                let seen = r
                    .iter()
                    .filter(|r| r.verdict.as_ref().is_some_and(|v| v.surprised));
                out += &format!(", surprised {}", seen.count());
            }
            out += " |";
        }
        let wrong = rows
            .iter()
            .filter(|r| r.task == t && r.claimed() && !r.done());
        out += &format!(" {} |\n", wrong.count());
    }
    out
}
