//! Zero-allocation `#[repr(C)]` flight-recorder traces for sub-microsecond telemetry & debugging.
//!
//! Every executed command publishes exact planning latency, per-stage timings, 1 kHz control
//! loop jitter (`avg / p99 / max`), NEON CCD check counts, and exact offending link/geom name.

use crate::fault::FaultKind;
use serde::{Deserialize, Serialize};

pub const MAX_TRACE_STAGES: usize = 12;
pub const TRACE_RING_CAPACITY: usize = 32;

/// Single skill phase timing entry (wall-clock compute time vs simulated robot time).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StageTiming {
    pub name: [u8; 20],
    pub wall_us: u32,
    pub sim_ms: u32,
}

impl Default for StageTiming {
    fn default() -> Self {
        Self {
            name: [0; 20],
            wall_us: 0,
            sim_ms: 0,
        }
    }
}

impl StageTiming {
    pub fn new(label: &str, wall_us: u32, sim_ms: u32) -> Self {
        let mut s = Self {
            name: [0; 20],
            wall_us,
            sim_ms,
        };
        let bytes = label.as_bytes();
        let n = bytes.len().min(19);
        s.name[..n].copy_from_slice(&bytes[..n]);
        s
    }

    pub fn name_str(&self) -> &str {
        let len = self
            .name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.name.len());
        std::str::from_utf8(&self.name[..len]).unwrap_or("")
    }
}

/// Complete structured trace published into shared memory after every command.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CommandTrace {
    pub cmd_id: u64,
    pub total_wall_us: u64,
    pub plan_us: u64,
    pub blocker_diag_us: u64,
    pub exec_wall_us: u64,
    pub op: u32,
    pub fault_kind: u32,
    pub fault_capsule_idx: u32,
    pub sim_time_ms: u32,
    pub ccd_checks: u32,
    pub tick_count: u32,
    pub tick_avg_us: u32,
    pub tick_p99_us: u32,
    pub tick_max_us: u32,
    pub peak_force_n: f32,
    pub min_clearance_m: f32,
    pub ok: u8,
    pub auto_cleared_blocker: u8,
    pub dof: u8,
    pub stage_count: u8,
    pub fault_link_name: [u8; 24],
    pub stages: [StageTiming; MAX_TRACE_STAGES],
}

impl Default for CommandTrace {
    fn default() -> Self {
        Self {
            cmd_id: 0,
            total_wall_us: 0,
            plan_us: 0,
            blocker_diag_us: 0,
            exec_wall_us: 0,
            op: 0,
            fault_kind: FaultKind::None as u32,
            fault_capsule_idx: 0,
            sim_time_ms: 0,
            ccd_checks: 0,
            tick_count: 0,
            tick_avg_us: 0,
            tick_p99_us: 0,
            tick_max_us: 0,
            peak_force_n: 0.0,
            min_clearance_m: 0.0,
            ok: 0,
            auto_cleared_blocker: 0,
            dof: 0,
            stage_count: 0,
            fault_link_name: [0; 24],
            stages: [StageTiming::default(); MAX_TRACE_STAGES],
        }
    }
}

impl CommandTrace {
    pub fn set_fault_link_name(&mut self, label: &str) {
        self.fault_link_name.fill(0);
        let bytes = label.as_bytes();
        let n = bytes.len().min(23);
        self.fault_link_name[..n].copy_from_slice(&bytes[..n]);
    }

    pub fn fault_link_str(&self) -> &str {
        let len = self
            .fault_link_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.fault_link_name.len());
        std::str::from_utf8(&self.fault_link_name[..len]).unwrap_or("")
    }

    pub fn push_stage(&mut self, label: &str, wall_us: u32, sim_ms: u32) {
        let idx = self.stage_count as usize;
        if idx < MAX_TRACE_STAGES {
            self.stages[idx] = StageTiming::new(label, wall_us, sim_ms);
            self.stage_count = (idx + 1) as u8;
        }
    }
}

/// Optional JSON-serializable summary for CLI/log inspection.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceSummaryJson {
    pub cmd_id: u64,
    pub op: u32,
    pub ok: bool,
    pub dof: u8,
    pub total_wall_us: u64,
    pub plan_us: u64,
    pub blocker_diag_us: u64,
    pub exec_wall_us: u64,
    pub sim_time_ms: u32,
    pub ccd_checks: u32,
    pub tick_count: u32,
    pub tick_avg_us: u32,
    pub tick_p99_us: u32,
    pub tick_max_us: u32,
    pub peak_force_n: f32,
    pub min_clearance_m: f32,
    pub fault_kind: u32,
    pub fault_link: String,
    pub stages: Vec<(String, u32, u32)>,
}

impl From<&CommandTrace> for TraceSummaryJson {
    fn from(t: &CommandTrace) -> Self {
        let stages = (0..(t.stage_count as usize).min(MAX_TRACE_STAGES))
            .map(|i| {
                let s = &t.stages[i];
                (s.name_str().to_string(), s.wall_us, s.sim_ms)
            })
            .collect();
        Self {
            cmd_id: t.cmd_id,
            op: t.op,
            ok: t.ok != 0,
            dof: t.dof,
            total_wall_us: t.total_wall_us,
            plan_us: t.plan_us,
            blocker_diag_us: t.blocker_diag_us,
            exec_wall_us: t.exec_wall_us,
            sim_time_ms: t.sim_time_ms,
            ccd_checks: t.ccd_checks,
            tick_count: t.tick_count,
            tick_avg_us: t.tick_avg_us,
            tick_p99_us: t.tick_p99_us,
            tick_max_us: t.tick_max_us,
            peak_force_n: t.peak_force_n,
            min_clearance_m: t.min_clearance_m,
            fault_kind: t.fault_kind,
            fault_link: t.fault_link_str().to_string(),
            stages,
        }
    }
}
