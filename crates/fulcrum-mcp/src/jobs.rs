//! Asynchronous plan jobs with reconciliation, so a VLM can keep reasoning while the arm moves.
//!
//! A job is a list of skill steps (a single skill is a one-step plan). Before each step the
//! runner re-reads the live world and skips the step if its postcondition already holds (the
//! world changed while the VLM was thinking, or an earlier step achieved it). Cancellation stops
//! the job between steps and aborts the motion in flight through the kernel's cancel flag.

use crate::ledger::WorldLedger;
use crate::predicates::enrich_world_state;
use crate::shm_client::LazyShmSession;
use crate::tools::skill_packet;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Upper bound for one skill; the kernel itself faults long before this on stalls.
const STEP_TIMEOUT: Duration = Duration::from_secs(180);
/// Longest wait for the cameras to confirm a thing that was just let go.
const LOOK_TIMEOUT: Duration = Duration::from_secs(1);
/// Postcondition tolerance for `carry` to a bare `target_xyz`.
const XYZ_DONE_TOL_M: f64 = 0.03;
/// Re-send interval for a pending cancel request.
const CANCEL_RESEND: Duration = Duration::from_millis(50);

/// How a running plan reports progress and learns about cancellation.
pub trait PlanControl {
    fn cancelled(&self) -> bool;
    fn on_progress(&self, step: usize, cmd_id: Option<u64>, results: &[Value]);
}

/// Blocking callers (`execute_plan`) are never cancelled and need no progress reports.
pub struct Blocking;

impl PlanControl for Blocking {
    fn cancelled(&self) -> bool {
        false
    }
    fn on_progress(&self, _: usize, _: Option<u64>, _: &[Value]) {}
}

/// Run `steps` in order with per-step reconciliation. Stops at the first failed step.
pub fn run_plan(session: &mut LazyShmSession, steps: &[Value], ctl: &dyn PlanControl) -> Value {
    let mut results: Vec<Value> = Vec::new();
    let mut state = "succeeded";
    session
        .ledger
        .lock()
        .expect("ledger lock")
        .begin_execution(steps);
    for (idx, step) in steps.iter().enumerate() {
        if ctl.cancelled() {
            state = "cancelled";
            break;
        }
        let skill = step.get("skill").and_then(|v| v.as_str()).unwrap_or("");
        let args = step.get("args").cloned().unwrap_or_else(|| json!({}));
        let result = run_step(session, idx, skill, &args, ctl, &results);
        let ok = result.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
        let was_cancelled = result["fault"]["kind"] == "Cancelled";
        session
            .ledger
            .lock()
            .expect("ledger lock")
            .record_step(step, &result);
        results.push(result);
        ctl.on_progress(idx + 1, None, &results);
        if !ok {
            state = if was_cancelled { "cancelled" } else { "failed" };
            break;
        }
    }
    let world = session
        .observe_world()
        .map(enrich_world_state)
        .map(|w| {
            session
                .ledger
                .lock()
                .expect("ledger lock")
                .reconcile_world(w)
        })
        .unwrap_or_else(|e| json!({ "error": e }));
    json!({
        "ok": state == "succeeded",
        "state": state,
        "steps_executed": results,
        "gripper_state": world["gripper_state"],
        "containment": world["containment"],
        "stored_relations": world["stored_relations"],
        "plan": world["plan"],
    })
}

fn run_step(
    session: &mut LazyShmSession,
    idx: usize,
    skill: &str,
    args: &Value,
    ctl: &dyn PlanControl,
    done: &[Value],
) -> Value {
    let tagged = |mut v: Value| {
        v["skill"] = json!(skill);
        v["step"] = json!(idx);
        v
    };
    let packet = match skill_packet(skill, args) {
        Ok(Some(p)) => p,
        Ok(None) => {
            return tagged(
                json!({ "ok": false, "error": format!("`{skill}` cannot be a plan step") }),
            );
        }
        Err(e) => return tagged(json!({ "ok": false, "error": e })),
    };
    match looked_again(session, args, ctl) {
        Ok(world) => {
            if let Some(reason) = already_satisfied(skill, args, &world) {
                return tagged(json!({ "ok": true, "skipped": true, "reason": reason }));
            }
        }
        Err(e) => return tagged(json!({ "ok": false, "error": e })),
    }
    // Last check before motion: an emergency stop may have arrived during reconciliation.
    if ctl.cancelled() {
        return tagged(json!({ "ok": false, "fault": { "kind": "Cancelled" } }));
    }
    let cmd_id = match session.submit(packet) {
        Ok(id) => id,
        Err(e) => return tagged(json!({ "ok": false, "error": e })),
    };
    ctl.on_progress(idx, Some(cmd_id), done);
    tagged(wait_cancellable(session, cmd_id, ctl))
}

/// The world once the cameras have looked again at everything the step names. A thing just let go
/// is neither there nor gone until then. After `LOOK_TIMEOUT` it is taken as it is.
fn looked_again(
    session: &mut LazyShmSession,
    args: &Value,
    ctl: &dyn PlanControl,
) -> Result<Value, String> {
    let deadline = Instant::now() + LOOK_TIMEOUT;
    loop {
        let world = enrich_world_state(session.observe_world()?);
        if !awaits_a_look(args, &world) || ctl.cancelled() || Instant::now() >= deadline {
            return Ok(session
                .ledger
                .lock()
                .expect("ledger lock")
                .reconcile_world(world));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn awaits_a_look(args: &Value, world: &Value) -> bool {
    WorldView(world).objects().iter().any(|o| {
        o["visibility"] == "MovedUnconfirmed"
            && ["label", "target_label", "top_label", "base_label"]
                .iter()
                .any(|k| args.get(k).is_some_and(|l| *l == o["label"]))
    })
}

/// Polls the receipt; while cancelled, re-sends the cancel request every 50 ms so a request
/// overwritten in the bus's bounded cancel table is never lost.
fn wait_cancellable(session: &mut LazyShmSession, cmd_id: u64, ctl: &dyn PlanControl) -> Value {
    let deadline = Instant::now() + STEP_TIMEOUT;
    let mut last_cancel: Option<Instant> = None;
    while Instant::now() < deadline {
        match session.command_status(cmd_id) {
            Ok(s) if s["state"] == "done" => return s,
            Ok(s) if s["state"] == "expired" => {
                return json!({ "ok": false, "cmd_id": cmd_id, "error": "receipt expired before it was read" });
            }
            Ok(_) => {}
            Err(e) => return json!({ "ok": false, "cmd_id": cmd_id, "error": e }),
        }
        if ctl.cancelled() && last_cancel.is_none_or(|t| t.elapsed() >= CANCEL_RESEND) {
            let _ = session.cancel(cmd_id);
            last_cancel = Some(Instant::now());
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    json!({ "ok": false, "cmd_id": cmd_id, "error": "step timed out" })
}

/// Read-only view of the enriched world used to decide whether a step is already done.
struct WorldView<'a>(&'a Value);

impl WorldView<'_> {
    fn objects(&self) -> &[Value] {
        self.0["objects"].as_array().map_or(&[], Vec::as_slice)
    }
    fn object(&self, label: &str, instance: u64) -> Option<&Value> {
        self.objects()
            .iter()
            .find(|o| o["label"] == label && o["instance_id"].as_u64() == Some(instance))
    }
    /// Containment relations are keyed by label, so trust them only for unambiguous labels.
    fn unique(&self, label: &str) -> bool {
        self.objects()
            .iter()
            .filter(|o| o["label"] == label)
            .count()
            == 1
    }
    fn relation(&self, subject: &str, target: &str) -> Option<&str> {
        if !self.unique(subject)
            || !self.unique(target)
            || self.astray(subject)
            || self.astray(target)
        {
            return None;
        }
        // Never `stored_relations`: a step is not done because something is remembered there.
        self.0["containment"]
            .as_array()?
            .iter()
            .find(|r| r["subject"] == subject && r["target"] == target)?["relation"]
            .as_str()
    }

    /// Whether some `label` moved unseen or got lost, so its last known place proves nothing.
    fn astray(&self, label: &str) -> bool {
        self.objects().iter().any(|o| {
            o["label"] == label
                && (o["visibility"] == "MovedUnconfirmed" || o["visibility"] == "TrackingLost")
        })
    }
}

fn is_held(obj: &Value) -> bool {
    obj["visibility"] == "HeldByGripper"
}

fn xy(v: &Value) -> Option<(f64, f64)> {
    Some((v.get(0)?.as_f64()?, v.get(1)?.as_f64()?))
}

/// `Some(reason)` if the live world already satisfies the step's postcondition. Conservative:
/// any ambiguity (unknown instance, duplicate labels, malformed args) means "run the step".
fn already_satisfied(skill: &str, args: &Value, world: &Value) -> Option<String> {
    let w = WorldView(world);
    let s = |k: &str| args.get(k).and_then(|v| v.as_str());
    let inst = |k: &str| args.get(k).and_then(|v| v.as_u64()).unwrap_or(1);
    match skill {
        "pick" => {
            let lbl = s("label")?;
            is_held(w.object(lbl, inst("instance_id"))?).then(|| format!("{lbl} is already held"))
        }
        "stack" => {
            let (top, base) = (s("top_label")?, s("base_label")?);
            (w.relation(top, base)? == "ON").then(|| format!("{top} is already ON {base}"))
        }
        "carry" => {
            let lbl = s("label")?;
            let obj = w.object(lbl, inst("instance_id"))?;
            if is_held(obj) || w.astray(lbl) {
                return None;
            }
            if let Some(target) = s("target_label") {
                let rel = w.relation(lbl, target)?;
                return matches!(rel, "ON" | "INSIDE")
                    .then(|| format!("{lbl} is already {rel} {target}"));
            }
            let (gx, gy) = xy(args.get("target_xyz")?)?;
            let (px, py) = xy(&obj["pos_world"])?;
            let d = (px - gx).hypot(py - gy);
            (d <= XYZ_DONE_TOL_M)
                .then(|| format!("{lbl} is already {:.0}mm from target_xyz", d * 1e3))
        }
        _ => None,
    }
}

#[derive(Default)]
struct JobRecord {
    steps: Vec<Value>,
    state: &'static str,
    step: usize,
    active_cmd_id: Option<u64>,
    results: Vec<Value>,
    summary: Option<Value>,
    cancel: Arc<AtomicBool>,
}

impl JobRecord {
    fn to_json(&self, job_id: u64) -> Value {
        json!({
            "job_id": job_id,
            "state": self.state,
            "step": self.step,
            "total_steps": self.steps.len(),
            "active_cmd_id": self.active_cmd_id,
            "steps_executed": self.results,
            "summary": self.summary,
        })
    }
}

type Registry = Arc<Mutex<BTreeMap<u64, JobRecord>>>;

struct JobProgress {
    id: u64,
    jobs: Registry,
    cancel: Arc<AtomicBool>,
}

impl PlanControl for JobProgress {
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }
    fn on_progress(&self, step: usize, cmd_id: Option<u64>, results: &[Value]) {
        if let Some(j) = self.jobs.lock().expect("jobs lock").get_mut(&self.id) {
            j.step = step;
            j.active_cmd_id = cmd_id;
            j.results = results.to_vec();
        }
    }
}

/// Owns the background worker that executes submitted jobs one at a time, in order.
pub struct JobQueue {
    jobs: Registry,
    tx: Sender<u64>,
    next_id: Mutex<u64>,
}

impl JobQueue {
    #[cfg(test)]
    pub fn spawn(shm_path: &str) -> Self {
        Self::spawn_with_ledger(shm_path, Arc::new(Mutex::new(WorldLedger::default())))
    }

    pub fn spawn_with_ledger(shm_path: &str, ledger: Arc<Mutex<WorldLedger>>) -> Self {
        let jobs: Registry = Arc::default();
        let (tx, rx) = channel::<u64>();
        let worker_jobs = Arc::clone(&jobs);
        let mut session = LazyShmSession::new(shm_path);
        session.ledger = ledger;
        std::thread::spawn(move || {
            for id in rx {
                let (steps, cancel) = {
                    let mut map = worker_jobs.lock().expect("jobs lock");
                    let Some(j) = map.get_mut(&id) else { continue };
                    if j.cancel.load(Ordering::Acquire) {
                        j.state = "cancelled";
                        continue;
                    }
                    j.state = "running";
                    (j.steps.clone(), Arc::clone(&j.cancel))
                };
                let ctl = JobProgress {
                    id,
                    jobs: Arc::clone(&worker_jobs),
                    cancel,
                };
                let summary = run_plan(&mut session, &steps, &ctl);
                if let Some(j) = worker_jobs.lock().expect("jobs lock").get_mut(&id) {
                    j.state = match summary["state"].as_str() {
                        Some("succeeded") => "succeeded",
                        Some("cancelled") => "cancelled",
                        _ => "failed",
                    };
                    j.active_cmd_id = None;
                    j.results = summary["steps_executed"]
                        .as_array()
                        .cloned()
                        .unwrap_or_default();
                    j.summary = Some(summary);
                }
            }
        });
        Self {
            jobs,
            tx,
            next_id: Mutex::new(1),
        }
    }

    /// Accepts `{"skill", "args"}` or `{"steps": [...]}`; returns immediately with a job id.
    pub fn submit(&self, args: &Value) -> Result<Value, String> {
        let steps: Vec<Value> = match (args.get("steps"), args.get("skill")) {
            (Some(s), _) => s.as_array().cloned().ok_or("`steps` must be an array")?,
            (None, Some(_)) => vec![
                json!({ "skill": args["skill"], "args": args.get("args").cloned().unwrap_or_else(|| json!({})) }),
            ],
            (None, None) => return Err("submit needs `skill` (+`args`) or `steps`".into()),
        };
        for st in &steps {
            let skill = st.get("skill").and_then(|v| v.as_str()).unwrap_or("");
            let args = st.get("args").cloned().unwrap_or_else(|| json!({}));
            skill_packet(skill, &args)?.ok_or_else(|| format!("`{skill}` cannot be submitted"))?;
        }
        let id = {
            let mut n = self.next_id.lock().expect("id lock");
            let id = *n;
            *n += 1;
            id
        };
        let total = steps.len();
        self.jobs.lock().expect("jobs lock").insert(
            id,
            JobRecord {
                steps,
                state: "queued",
                ..JobRecord::default()
            },
        );
        self.tx
            .send(id)
            .map_err(|_| "job worker stopped".to_string())?;
        Ok(json!({ "job_id": id, "state": "queued", "total_steps": total }))
    }

    /// One job's progress, or every job (newest first) when `job_id` is absent.
    pub fn status(&self, job_id: Option<u64>) -> Result<Value, String> {
        let map = self.jobs.lock().expect("jobs lock");
        match job_id {
            Some(id) => map
                .get(&id)
                .map(|j| j.to_json(id))
                .ok_or_else(|| format!("unknown job_id {id}")),
            None => Ok(
                json!({ "jobs": map.iter().rev().map(|(id, j)| j.to_json(*id)).collect::<Vec<_>>() }),
            ),
        }
    }

    /// Emergency stop: cancel every queued or running job so nothing moves afterwards.
    pub fn halt_all(&self) {
        for j in self.jobs.lock().expect("jobs lock").values() {
            j.cancel.store(true, Ordering::Release);
        }
    }

    pub fn cancel(&self, job_id: u64) -> Result<Value, String> {
        let map = self.jobs.lock().expect("jobs lock");
        let j = map
            .get(&job_id)
            .ok_or_else(|| format!("unknown job_id {job_id}"))?;
        j.cancel.store(true, Ordering::Release);
        Ok(json!({ "job_id": job_id, "cancel_requested": true, "state": j.state }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world(objects: Value, containment: Value) -> Value {
        json!({ "objects": objects, "containment": containment })
    }

    #[test]
    fn reconciliation_is_instance_aware_and_conservative() {
        let held_cup2 = world(
            json!([
                {"label": "cup", "instance_id": 1, "visibility": "Visible", "pos_world": [0.4, 0.0, 0.02]},
                {"label": "cup", "instance_id": 2, "visibility": "HeldByGripper", "pos_world": [0.4, 0.1, 0.2]},
            ]),
            json!([{"subject": "cup", "relation": "ON", "target": "tray"}]),
        );
        assert!(
            already_satisfied(
                "pick",
                &json!({"label": "cup", "instance_id": 2}),
                &held_cup2
            )
            .is_some()
        );
        assert!(already_satisfied("pick", &json!({"label": "cup"}), &held_cup2).is_none());
        // Duplicate labels make label-keyed relations ambiguous: never skip.
        assert!(
            already_satisfied(
                "stack",
                &json!({"top_label": "cup", "base_label": "tray"}),
                &held_cup2
            )
            .is_none()
        );

        let one = world(
            json!([
                {"label": "cube", "instance_id": 1, "visibility": "Visible", "pos_world": [0.40, 0.18, 0.02]},
                {"label": "tray", "instance_id": 1, "visibility": "Visible", "pos_world": [0.40, 0.18, 0.01]},
            ]),
            json!([{"subject": "cube", "relation": "ON", "target": "tray"}]),
        );
        assert!(
            already_satisfied(
                "stack",
                &json!({"top_label": "cube", "base_label": "tray"}),
                &one
            )
            .is_some()
        );
        assert!(
            already_satisfied(
                "carry",
                &json!({"label": "cube", "target_xyz": [0.41, 0.18, 0.02]}),
                &one
            )
            .is_some()
        );
        // Malformed input never panics and never skips.
        assert!(
            already_satisfied(
                "carry",
                &json!({"label": "cube", "target_xyz": [0.4]}),
                &one
            )
            .is_none()
        );
        assert!(
            already_satisfied(
                "tag_object",
                &json!({"label": "cube", "cluster_id": 3}),
                &one
            )
            .is_none()
        );
        assert!(skill_packet("carry", &json!({"label": "cube", "target_xyz": [0.4]})).is_err());
    }

    #[test]
    fn a_step_is_not_skipped_for_what_is_only_remembered() {
        let carry = json!({"label": "spoon", "target_label": "bowl"});
        let there = json!({"label": "spoon", "target_xyz": [0.4, 0.1, 0.04]});
        let inside = json!([{"subject": "spoon", "relation": "INSIDE", "target": "bowl"}]);
        let seen_as = |visibility: &str, containment: Value| {
            let mut w = world(
                json!([
                    {"label": "spoon", "instance_id": 1, "visibility": visibility, "pos_world": [0.4, 0.1, 0.04]},
                    {"label": "bowl", "instance_id": 1, "visibility": "Visible", "pos_world": [0.4, 0.1, 0.04]},
                ]),
                containment,
            );
            w["stored_relations"] =
                json!([{"subject": "spoon", "relation": "STORED_INSIDE", "target": "bowl"}]);
            w
        };
        assert!(already_satisfied("carry", &carry, &seen_as("Visible", inside.clone())).is_some());
        assert!(already_satisfied("carry", &carry, &seen_as("Occluded", json!([]))).is_none());
        for lost in ["MovedUnconfirmed", "TrackingLost"] {
            let w = seen_as(lost, inside.clone());
            assert!(already_satisfied("carry", &carry, &w).is_none(), "{lost}");
            assert!(already_satisfied("carry", &there, &w).is_none(), "{lost}");
            assert_eq!(awaits_a_look(&carry, &w), lost == "MovedUnconfirmed");
            assert!(!awaits_a_look(&json!({"label": "cup"}), &w));
        }
    }
}
