//! `fulcrum-bench --tasks plug,bin --seeds 1-10 --out rows.jsonl`

use clap::Parser;
use fulcrum_bench::baseline::Baseline;
use fulcrum_bench::runner::{Cell, Job, Settings, run, table};
use fulcrum_bench::tasks;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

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
    #[arg(long)]
    out: PathBuf,
    /// Save every run in this folder so it can be filmed.
    #[arg(long)]
    record: Option<PathBuf>,
    #[arg(long, default_value_t = 6)]
    workers: usize,
}

fn seeds(text: &str) -> Result<std::ops::RangeInclusive<u64>, String> {
    let (a, b) = text.split_once('-').unwrap_or((text, text));
    let number = |s: &str| s.parse::<u64>().map_err(|e| format!("seed {s:?}: {e}"));
    Ok(number(a)?..=number(b)?)
}

fn unknown(wanted: &[String], known: &[&str]) -> Result<(), String> {
    match wanted.iter().find(|w| !known.contains(&w.as_str())) {
        Some(w) => Err(format!("unknown name {w:?}; known: {}", known.join(", "))),
        None => Ok(()),
    }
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
    let mut jobs = Vec::new();
    for seed in seeds(&args.seeds)? {
        for task in all.iter().filter(|t| chosen(&args.tasks, t.name())) {
            for cell in Cell::ALL
                .into_iter()
                .filter(|c| chosen(&args.cells, c.label()))
            {
                let task = task.as_ref();
                jobs.push(Job { task, cell, seed });
            }
        }
    }
    if let Some(dir) = &args.record {
        std::fs::create_dir_all(dir)?;
    }
    let out = Mutex::new(std::fs::File::create_new(&args.out)?);
    let set = Settings {
        workers: args.workers,
        record: args.record,
    };
    let rows = run(&jobs, &Baseline, &set, &|row| {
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
