//! Episode log + failure report: the feedback channel for harness self-improvement.
//!
//! The daemon appends one `EpisodeRecord` (JSONL) per executed command. `HarnessReport` folds the
//! log into per-skill success rates and failure clusters `(skill, fault, link, failing stage)`
//! ranked by frequency, rendered as markdown a coding agent can act on directly.

use crate::{CommandOp, CommandReceipt, CommandTrace, TraceSummaryJson};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodeRecord {
    pub unix_ms: u64,
    pub cmd_id: u64,
    pub op: String,
    /// Label of the primary object (empty if none / untagged).
    pub subject: String,
    pub ok: bool,
    pub fault_kind: String,
    pub fault: String,
    pub fault_link: String,
    pub sim_time_ms: u32,
    pub wall_ms: u64,
    pub peak_force_n: f32,
    pub min_clearance_m: f32,
    /// `(stage, wall_us, sim_ms)` in execution order; the last one is where a failure happened.
    pub stages: Vec<(String, u32, u32)>,
}

impl EpisodeRecord {
    pub fn new(
        subject: &str,
        receipt: &CommandReceipt,
        trace: &CommandTrace,
        unix_ms: u64,
    ) -> Self {
        let t = TraceSummaryJson::from(trace);
        Self {
            unix_ms,
            cmd_id: receipt.cmd_id,
            op: op_name(trace.op).to_string(),
            subject: subject.to_string(),
            ok: receipt.ok != 0,
            fault_kind: format!("{:?}", receipt.fault.kind),
            fault: if receipt.ok != 0 {
                String::new()
            } else {
                receipt.fault.to_string()
            },
            fault_link: t.fault_link,
            sim_time_ms: t.sim_time_ms,
            wall_ms: t.total_wall_us / 1000,
            peak_force_n: t.peak_force_n,
            min_clearance_m: t.min_clearance_m,
            stages: t.stages,
        }
    }
}

pub fn op_name(op: u32) -> &'static str {
    const OPS: [(CommandOp, &str); 16] = [
        (CommandOp::Noop, "noop"),
        (CommandOp::TagObject, "tag_object"),
        (CommandOp::Pick, "pick"),
        (CommandOp::PlaceAtPose, "place"),
        (CommandOp::Stack, "stack"),
        (CommandOp::Flip, "flip"),
        (CommandOp::ClearBlocker, "clear_blocker"),
        (CommandOp::ReleaseHold, "release_hold"),
        (CommandOp::EmergencyStop, "emergency_stop"),
        (CommandOp::Push, "push"),
        (CommandOp::Pour, "pour"),
        (CommandOp::PullArticulated, "pull_articulated"),
        (CommandOp::Carry, "carry"),
        (CommandOp::Press, "press"),
        (CommandOp::Insert, "insert"),
        (CommandOp::InspectView, "inspect_wrist"),
    ];
    OPS.iter()
        .find(|(o, _)| *o as u32 == op)
        .map_or("unknown", |(_, n)| n)
}

#[derive(Clone, Debug, Serialize)]
pub struct SkillStats {
    pub op: String,
    pub runs: u32,
    pub ok: u32,
    pub p50_sim_ms: u32,
    pub p95_sim_ms: u32,
    /// In-skill recoveries (`retry:<fault>` stages); frequent retries flag a hidden weakness.
    pub retries: u32,
}

/// Failures sharing a cause signature; `count` ranks what to fix first.
#[derive(Clone, Debug, Serialize)]
pub struct FailureCluster {
    pub op: String,
    pub fault_kind: String,
    pub fault_link: String,
    pub failed_stage: String,
    pub count: u32,
    pub subjects: BTreeMap<String, u32>,
    pub example: String,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct HarnessReport {
    pub episodes: u32,
    pub ok: u32,
    /// Lines that were not valid episode records (older log formats, truncation).
    pub skipped_lines: u32,
    pub skills: Vec<SkillStats>,
    pub failures: Vec<FailureCluster>,
}

impl HarnessReport {
    pub fn from_jsonl(text: &str) -> Self {
        let mut skipped = 0u32;
        let records: Vec<EpisodeRecord> = text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .filter_map(|l| serde_json::from_str(l).map_err(|_| skipped += 1).ok())
            .collect();
        Self {
            skipped_lines: skipped,
            ..Self::from_records(&records)
        }
    }

    pub fn from_records(records: &[EpisodeRecord]) -> Self {
        let mut by_op: BTreeMap<&str, Vec<&EpisodeRecord>> = BTreeMap::new();
        let mut clusters: BTreeMap<(String, String, String, String), FailureCluster> =
            BTreeMap::new();
        for r in records {
            by_op.entry(r.op.as_str()).or_default().push(r);
            if r.ok {
                continue;
            }
            let stage = r.stages.last().map(|s| s.0.clone()).unwrap_or_default();
            let key = (
                r.op.clone(),
                r.fault_kind.clone(),
                r.fault_link.clone(),
                stage.clone(),
            );
            let c = clusters.entry(key).or_insert_with(|| FailureCluster {
                op: r.op.clone(),
                fault_kind: r.fault_kind.clone(),
                fault_link: r.fault_link.clone(),
                failed_stage: stage,
                count: 0,
                subjects: BTreeMap::new(),
                example: r.fault.clone(),
            });
            c.count += 1;
            *c.subjects.entry(r.subject.clone()).or_default() += 1;
        }
        let skills = by_op
            .into_iter()
            .map(|(op, rs)| {
                let mut t: Vec<u32> = rs.iter().map(|r| r.sim_time_ms).collect();
                t.sort_unstable();
                let pct = |p: f64| t[((t.len() - 1) as f64 * p).round() as usize];
                SkillStats {
                    op: op.to_string(),
                    runs: rs.len() as u32,
                    ok: rs.iter().filter(|r| r.ok).count() as u32,
                    p50_sim_ms: pct(0.5),
                    p95_sim_ms: pct(0.95),
                    retries: rs
                        .iter()
                        .flat_map(|r| &r.stages)
                        .filter(|st| st.0.starts_with("retry:"))
                        .count() as u32,
                }
            })
            .collect();
        let mut failures: Vec<FailureCluster> = clusters.into_values().collect();
        failures.sort_by_key(|f| std::cmp::Reverse(f.count));
        Self {
            episodes: records.len() as u32,
            ok: records.iter().filter(|r| r.ok).count() as u32,
            skipped_lines: 0,
            skills,
            failures,
        }
    }

    pub fn to_markdown(&self) -> String {
        let pct = |ok: u32, n: u32| {
            if n == 0 {
                0.0
            } else {
                100.0 * ok as f64 / n as f64
            }
        };
        let mut s = format!(
            "# Fulcrum harness report\n\n{} episodes, {} ok ({:.0}%){}\n\n## Skills\n\n| skill | runs | ok % | p50 sim ms | p95 sim ms | retries |\n|---|---|---|---|---|---|\n",
            self.episodes,
            self.ok,
            pct(self.ok, self.episodes),
            if self.skipped_lines > 0 {
                format!(", {} unreadable lines skipped", self.skipped_lines)
            } else {
                String::new()
            },
        );
        for k in &self.skills {
            s += &format!(
                "| {} | {} | {:.0} | {} | {} | {} |\n",
                k.op,
                k.runs,
                pct(k.ok, k.runs),
                k.p50_sim_ms,
                k.p95_sim_ms,
                k.retries
            );
        }
        s += "\n## Failure clusters (fix the top one first)\n\n";
        if self.failures.is_empty() {
            s += "none\n";
        }
        for (i, f) in self.failures.iter().enumerate() {
            let subjects: Vec<String> = f
                .subjects
                .iter()
                .map(|(k, v)| format!("{}×{v}", if k.is_empty() { "-" } else { k }))
                .collect();
            let link = if f.fault_link.is_empty() {
                String::new()
            } else {
                format!(" on `{}`", f.fault_link)
            };
            s += &format!(
                "{}. **{} → {}**{} at stage `{}` — {} times (objects: {})\n   e.g. `{}`\n",
                i + 1,
                f.op,
                f.fault_kind,
                link,
                if f.failed_stage.is_empty() {
                    "start"
                } else {
                    &f.failed_stage
                },
                f.count,
                subjects.join(", "),
                f.example
            );
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(op: &str, ok: bool, kind: &str, stage: &str, subject: &str, sim: u32) -> EpisodeRecord {
        EpisodeRecord {
            unix_ms: 0,
            cmd_id: 1,
            op: op.into(),
            subject: subject.into(),
            ok,
            fault_kind: kind.into(),
            fault: format!("{kind}(..)"),
            fault_link: String::new(),
            sim_time_ms: sim,
            wall_ms: 0,
            peak_force_n: 0.0,
            min_clearance_m: 0.0,
            stages: vec![(stage.into(), 0, 0)],
        }
    }

    #[test]
    fn report_ranks_failure_clusters_and_skips_foreign_lines() {
        let lines: Vec<String> = [
            rec("carry", true, "None", "place_down", "cube", 6000),
            rec(
                "carry",
                false,
                "SlipDetected",
                "place_transit",
                "cube",
                4000,
            ),
            rec("carry", false, "SlipDetected", "place_transit", "mug", 4100),
            rec("pick", false, "MotionStalled", "pick_desc", "cube", 2000),
        ]
        .iter()
        .map(|r| serde_json::to_string(r).unwrap())
        .chain(["{\"legacy\": true}".to_string()])
        .collect();
        let rep = HarnessReport::from_jsonl(&lines.join("\n"));
        assert_eq!((rep.episodes, rep.ok, rep.skipped_lines), (4, 1, 1));
        assert_eq!(rep.failures[0].fault_kind, "SlipDetected");
        assert_eq!(rep.failures[0].count, 2);
        assert_eq!(rep.failures[0].failed_stage, "place_transit");
        let md = rep.to_markdown();
        assert!(md.contains("carry → SlipDetected"), "{md}");
        assert!(md.contains("| carry | 3 | 33 |"), "{md}");
    }
}
