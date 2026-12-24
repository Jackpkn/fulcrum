//! `fulcrum-bench --tasks plug,bin --seeds 1-10 --out rows.jsonl`

use clap::Parser;
use fulcrum_bench::baseline::{Baseline, Solver};
use fulcrum_bench::planner::Mailbox;
use fulcrum_bench::runner::{Cell, Job, Settings, run, table};
use fulcrum_bench::vlm::Vlm;
use fulcrum_bench::{eyes, tasks};
use fulcrum_memory::eyes::Eyes;
use fulcrum_mujoco::CameraImage;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[derive(Parser)]
#[command(about = "Score the robot on realistic tasks")]
struct Args {
    /// Task names, or all of them when left out.
    #[arg(long, value_delimiter = ',')]
    tasks: Vec<String>,
    /// First and last seed.
    #[arg(long, default_value = "1-3")]
    seeds: String,
    /// Conditions: clean, clean+surprise, messy, messy+surprise. All when left out.
    #[arg(long, value_delimiter = ',')]
    cells: Vec<String>,
    /// Write one JSON line per run.
    #[arg(long, required_unless_present = "eyes")]
    out: Option<PathBuf>,
    /// Only look once at each scene and count the things that are seen correctly.
    #[arg(long)]
    eyes: bool,
    /// Size of the fixed cameras' pictures.
    #[arg(long, default_value = "96x72")]
    camera: String,
    /// Weights of the learned eyes; they need --colour.
    #[arg(long, requires = "colour")]
    eyes_from: Option<PathBuf>,
    /// The fixed cameras also see colour.
    #[arg(long)]
    colour: bool,
    /// Save every run in this folder so it can be filmed.
    #[arg(long)]
    record: Option<PathBuf>,
    /// Plan with a vision-language model that reads questions from this empty folder and answers there.
    #[arg(long)]
    vlm: Option<PathBuf>,
    #[arg(long, default_value_t = 6)]
    workers: usize,
}

fn seeds(text: &str) -> Result<std::ops::RangeInclusive<u64>, String> {
    let (a, b) = text.split_once('-').unwrap_or((text, text));
    let number = |s: &str| s.parse::<u64>().map_err(|e| format!("seed {s:?}: {e}"));
    Ok(number(a)?..=number(b)?)
}

fn camera(args: &Args) -> Result<CameraImage, String> {
    let side = |s: &str| {
        s.parse::<i32>()
            .ok()
            .filter(|n| (16..=1280).contains(n) && n % 8 == 0)
    };
    let (w, h) = args.camera.split_once('x').unwrap_or_default();
    let (Some(width), Some(height)) = (side(w), side(h)) else {
        return Err(format!("camera {:?} is not like 320x240", args.camera));
    };
    Ok(CameraImage {
        width,
        height,
        colour: args.colour,
    })
}

/// Share of things seen correctly, per task and condition.
fn eye_test(jobs: &[Job<'_>]) -> Result<(), String> {
    let mut sums: BTreeMap<(&str, &str), (usize, usize, f64, usize)> = BTreeMap::new();
    for job in jobs {
        let e = eyes::test(*job)?;
        let s = sums.entry((job.task.name(), job.cell.label())).or_default();
        *s = (s.0 + e.seen, s.1 + e.things, s.2 + e.look_ms, s.3 + 1);
    }
    for ((task, cell), (seen, things, ms, n)) in sums {
        println!(
            "{task:<18}{cell:<16}{seen:>4}/{things:<4} {:>6.0} ms",
            ms / n as f64
        );
    }
    Ok(())
}

fn unknown(wanted: &[String], known: &[&str]) -> Result<(), String> {
    match wanted.iter().find(|w| !known.contains(&w.as_str())) {
        Some(w) => Err(format!("unknown name {w:?}; known: {}", known.join(", "))),
        None => Ok(()),
    }
}

/// Whether words and a picture can tell this job. The others are left out, not counted as failed.
fn can_be_said(job: &Job<'_>) -> bool {
    let mut episode = job.task.build(job.seed, job.cell.disturbed);
    let said = episode.speak(job.task, &job.realism(), job.seed);
    if let Err(why) = &said {
        println!("left out: {} {}: {why}", job.task.name(), job.seed);
    }
    said.is_ok()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let all = tasks::all();
    unknown(
        &args.tasks,
        &all.iter().map(|t| t.name()).collect::<Vec<_>>(),
    )?;
    unknown(&args.cells, &Cell::ALL.map(Cell::label))?;
    let chosen = |list: &[String], name: &str| list.is_empty() || list.iter().any(|l| l == name);
    let camera = camera(&args)?;
    let learned = args.eyes_from.as_deref().map(Eyes::load).transpose()?;
    let learned = learned.map(Arc::new);
    let mut jobs = Vec::new();
    for seed in seeds(&args.seeds)? {
        for task in all.iter().filter(|t| chosen(&args.tasks, t.name())) {
            for cell in Cell::ALL
                .into_iter()
                .filter(|c| chosen(&args.cells, c.label()))
            {
                let task = task.as_ref();
                jobs.push(Job {
                    task,
                    cell,
                    seed,
                    camera,
                    eyes: learned.as_ref(),
                });
            }
        }
    }
    if args.vlm.is_some() {
        jobs.retain(can_be_said);
    }
    if args.eyes {
        return Ok(eye_test(&jobs)?);
    }
    if let Some(dir) = &args.record {
        std::fs::create_dir_all(dir)?;
    }
    let out = Mutex::new(std::fs::File::create_new(args.out.ok_or("no --out")?)?);
    let set = Settings {
        // Waiting behind another run's question would count as thinking.
        workers: if args.vlm.is_some() { 1 } else { args.workers },
        record: args.record,
    };
    let solver: Box<dyn Solver> = match args.vlm {
        Some(folder) => Box::new(Vlm(Mailbox::new(folder)?)),
        None => Box::new(Baseline),
    };
    let rows = run(&jobs, solver.as_ref(), &set, &|row| {
        let line = serde_json::to_string(row).expect("rows are plain data");
        let mut file = out.lock().expect("no writer panics");
        writeln!(file, "{line}").expect("cannot write the results");
        println!(
            "{:<18}{:<16}{:>3} {} {:>4.0}% {:>5.0}s sim {:>4.0}s wall {}",
            row.task,
            row.cell,
            row.seed,
            if row.done() { "DONE  " } else { "failed" },
            100.0 * row.progress(),
            row.verdict.as_ref().map_or(0.0, |v| v.sim_s),
            row.wall_s,
            row.error.as_deref().unwrap_or(""),
        );
    });
    println!("\n{}", table(&rows));
    Ok(())
}
