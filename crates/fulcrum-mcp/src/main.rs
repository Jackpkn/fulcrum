//! Fulcrum native Rust stdio MCP server (`fulcrum_mcp`) over zero-copy POSIX SHM.

mod bimanual;
mod capture;
mod jobs;
mod ledger;
mod png;
mod predicates;
mod shm_client;
mod tools;

use bimanual::BimanualSession;
use clap::Parser;
use shm_client::LazyShmSession;
use std::io::{BufRead, Write};

#[derive(Parser)]
#[command(
    name = "fulcrum_mcp",
    about = "Fulcrum native Rust stdio MCP server over zero-copy SHM"
)]
struct Cli {
    #[arg(long, default_value = "/tmp/fulcrum_bus.shm")]
    shm_path: String,
}

fn main() {
    let cli = Cli::parse();
    let mut session = LazyShmSession::new(&cli.shm_path);
    let bimanual = BimanualSession::from_env();
    let jobs = jobs::JobQueue::spawn_with_ledger(&cli.shm_path, session.ledger.clone());

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: serde_json::Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(exc) => {
                eprintln!("[fulcrum_mcp] invalid JSON-RPC request: {exc}");
                continue;
            }
        };
        if let Some(resp) = tools::handle_rpc(&mut session, &bimanual, &jobs, &msg) {
            if let Ok(serialized) = serde_json::to_string(&resp) {
                let _ = writeln!(out, "{serialized}");
                let _ = out.flush();
            }
        }
    }
}
