//! Persistent long-horizon semantic `<plan>` and object-permanence relation ledger.
//!
//! Bridges asynchronous 1 kHz skill execution and slow VLM turns:
//!   - Preserves `STORED_INSIDE(subject, container)` object permanence if an item placed inside a
//!     container becomes occluded or unconfirmed, and clears it immediately if the item is held or
//!     re-observed outside the container.
//!   - Tracks `<plan>` steps (`pending | in_progress | done | skipped | failed`) and computes
//!     `next_pending_step` cleanly across multi-step kitchen and tabletop workflows.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlanStepRecord {
    pub step_index: usize,
    pub description: String,
    pub skill: String,
    pub args: Value,
    pub status: String,
    pub reason: Option<String>,
    pub fault_kind: Option<String>,
    pub attempts: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlanState {
    pub goal: String,
    pub steps: Vec<PlanStepRecord>,
}

impl PlanStepRecord {
    fn finished(&self) -> bool {
        matches!(self.status.as_str(), "done" | "skipped")
    }

    fn asks_for(&self, step: &Value) -> bool {
        self.skill == step["skill"].as_str().unwrap_or("")
            && step.get("args").unwrap_or(&json!({})) == &self.args
    }
}

impl PlanState {
    pub fn to_json(&self) -> Value {
        let completed_count = self.steps.iter().filter(|s| s.finished()).count();
        let next_pending = self
            .steps
            .iter()
            .find(|s| s.status == "pending" || s.status == "in_progress")
            .map(|s| {
                json!({
                    "step_index": s.step_index,
                    "description": s.description,
                    "skill": s.skill,
                    "args": s.args,
                    "status": s.status,
                })
            });
        json!({
            "goal": self.goal,
            "total_steps": self.steps.len(),
            "completed_count": completed_count,
            "all_done": !self.steps.is_empty() && completed_count == self.steps.len(),
            "next_pending_step": next_pending,
            "steps": self.steps,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredRelation {
    pub subject: String,
    pub relation: String,
    pub target: String,
    pub source: String,
    pub last_verified_ns: u64,
}

#[derive(Default)]
pub struct WorldLedger {
    pub plan: Option<PlanState>,
    pub relations: BTreeMap<(String, String), StoredRelation>,
    /// The plan was made from executed steps, not set by the model.
    made_here: bool,
    /// The daemon run that all of this is about.
    scene: Option<u64>,
}

impl WorldLedger {
    pub fn set_plan(&mut self, goal: &str, steps: &[Value]) -> Value {
        let records = steps
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let skill = s
                    .get("skill")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let args = s.get("args").cloned().unwrap_or_else(|| json!({}));
                let desc = s
                    .get("description")
                    .and_then(|v| v.as_str())
                    .filter(|d| !d.trim().is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("{skill}({})", compact_args(&args)));
                let status = s
                    .get("status")
                    .and_then(|v| v.as_str())
                    .filter(|st| {
                        matches!(
                            *st,
                            "pending" | "in_progress" | "done" | "skipped" | "failed"
                        )
                    })
                    .unwrap_or("pending")
                    .to_string();
                PlanStepRecord {
                    step_index: i,
                    description: desc,
                    skill,
                    args,
                    status,
                    reason: None,
                    fault_kind: None,
                    attempts: 0,
                }
            })
            .collect();
        let state = PlanState {
            goal: goal.to_string(),
            steps: records,
        };
        let out = state.to_json();
        self.plan = Some(state);
        self.made_here = false;
        out
    }

    pub fn update_step(
        &mut self,
        step_index: usize,
        status: &str,
        reason: Option<&str>,
    ) -> Result<Value, String> {
        if !matches!(
            status,
            "pending" | "in_progress" | "done" | "skipped" | "failed"
        ) {
            return Err(format!("invalid plan step status: {status}"));
        }
        let Some(plan) = self.plan.as_mut() else {
            return Err("no active plan registered; call `set_plan` first".into());
        };
        let Some(step) = plan.steps.get_mut(step_index) else {
            return Err(format!("unknown step_index {step_index}"));
        };
        step.status = status.to_string();
        step.reason = reason.map(str::to_string);
        if status == "in_progress" || status == "done" || status == "failed" {
            step.attempts = step.attempts.saturating_add(1);
        }
        Ok(plan.to_json())
    }

    /// Called with the steps about to run. Without a registered plan, or after one that was only
    /// made here, these steps become the plan. A plan set by the model is never replaced.
    pub fn begin_execution(&mut self, steps: &[Value]) {
        if self.plan.is_none() || self.made_here {
            let _ = self.set_plan("execute_plan", steps);
            self.made_here = true;
        }
    }

    /// Note the result of one executed step on the first unfinished plan step that asks for the
    /// same thing. A step that is not in the plan changes nothing.
    pub fn record_step(&mut self, executed: &Value, result: &Value) {
        let Some(step) = self.plan.as_mut().and_then(|p| {
            p.steps
                .iter_mut()
                .find(|s| !s.finished() && s.asks_for(executed))
        }) else {
            return;
        };
        let text = |v: &Value| v.as_str().map(str::to_string);
        let ok = result["ok"].as_bool().unwrap_or(false);
        let skipped = ok && result["skipped"].as_bool().unwrap_or(false);
        step.attempts = step.attempts.saturating_add(u32::from(!skipped));
        step.fault_kind = None;
        (step.status, step.reason) = if skipped {
            ("skipped".into(), text(&result["reason"]))
        } else if ok {
            ("done".into(), None)
        } else {
            step.fault_kind = text(&result["fault"]["kind"]);
            let reason = text(&result["error"]).or_else(|| text(&result["fault"]["message"]));
            ("failed".into(), reason)
        };
    }

    /// A restarted daemon is a new scene: what was known of the old one is worth nothing.
    pub fn enter_scene(&mut self, scene: u64) {
        if self.scene.is_some_and(|s| s != scene) {
            *self = Self::default();
        }
        self.scene = Some(scene);
    }

    /// Reconcile live containment and visibility from `world` into persistent `stored_relations`
    /// and attach `"stored_relations"` and `"plan"` to the enriched world snapshot.
    pub fn reconcile_world(&mut self, mut world: Value) -> Value {
        let ts_ns = world
            .get("telemetry")
            .and_then(|t| t.get("timestamp_ns"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let objs = world
            .get("objects")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let containment = world
            .get("containment")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();

        let mut visible_or_held: HashSet<String> = HashSet::new();
        // Whatever moved or got lost is no longer where it was believed to be.
        let mut astray: HashSet<String> = HashSet::new();
        let mut active_labels: HashSet<String> = HashSet::new();
        let mut unique_counts: BTreeMap<String, usize> = BTreeMap::new();
        for o in &objs {
            if let Some(lbl) = o.get("label").and_then(|v| v.as_str()) {
                *unique_counts.entry(lbl.to_string()).or_insert(0) += 1;
                active_labels.insert(lbl.to_string());
                let vis = o.get("visibility").and_then(|v| v.as_str()).unwrap_or("");
                if matches!(vis, "Visible" | "HeldByGripper") {
                    visible_or_held.insert(lbl.to_string());
                }
                if matches!(vis, "MovedUnconfirmed" | "TrackingLost") {
                    astray.insert(lbl.to_string());
                }
            }
        }

        // Remove contradicted relations: if subject is currently Visible or Held outside a target,
        // drop stale stored containment against any container not presently holding it.
        let mut live_pairs: HashSet<(String, String)> = HashSet::new();
        for rel in &containment {
            let sub = rel
                .get("subject")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let kind = rel.get("relation").and_then(|v| v.as_str()).unwrap_or("");
            let tgt = rel
                .get("target")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            // The place of a thing nobody sees is a belief, not an observation.
            if !visible_or_held.contains(&sub)
                || astray.contains(&tgt)
                || unique_counts.get(&sub).copied().unwrap_or(0) != 1
            {
                continue;
            }
            if kind == "INSIDE" || kind == "ON" {
                if !tgt.is_empty() && unique_counts.get(&tgt).copied().unwrap_or(0) == 1 {
                    live_pairs.insert((sub.clone(), tgt.clone()));
                    self.relations.insert(
                        (sub.clone(), tgt.clone()),
                        StoredRelation {
                            subject: sub,
                            relation: kind.to_string(),
                            target: tgt,
                            source: "observed".to_string(),
                            last_verified_ns: ts_ns,
                        },
                    );
                }
            }
        }

        self.relations.retain(|(sub, tgt), rec| {
            if live_pairs.contains(&(sub.clone(), tgt.clone())) {
                return true;
            }
            // Subject is directly visible/held in a different state -> contradict old placement.
            if visible_or_held.contains(sub) {
                return false;
            }
            if astray.contains(sub) || astray.contains(tgt) {
                return false;
            }
            // Keep `INSIDE` permanence across occlusion only while target container still exists.
            rec.relation == "INSIDE" && active_labels.contains(tgt)
        });

        let stored_list: Vec<Value> = self
            .relations
            .values()
            .map(|r| {
                let is_remembered = r.relation == "INSIDE" && !visible_or_held.contains(&r.subject);
                let rel_name = if is_remembered {
                    "STORED_INSIDE"
                } else {
                    r.relation.as_str()
                };
                let src_name = if is_remembered {
                    "remembered"
                } else {
                    r.source.as_str()
                };
                json!({
                    "subject": r.subject,
                    "relation": rel_name,
                    "target": r.target,
                    "source": src_name,
                    "last_verified_ns": r.last_verified_ns,
                })
            })
            .collect();

        let plan_json = self
            .plan
            .as_ref()
            .map(PlanState::to_json)
            .unwrap_or(Value::Null);
        if let Some(map) = world.as_object_mut() {
            map.insert("stored_relations".to_string(), Value::Array(stored_list));
            map.insert("plan".to_string(), plan_json);
        }
        world
    }
}

fn compact_args(args: &Value) -> String {
    if let Some(lbl) = args.get("label").and_then(|v| v.as_str()) {
        if let Some(tgt) = args.get("target_label").and_then(|v| v.as_str()) {
            return format!("{lbl} -> {tgt}");
        }
        return lbl.to_string();
    }
    if let Some(top) = args.get("top_label").and_then(|v| v.as_str())
        && let Some(base) = args.get("base_label").and_then(|v| v.as_str())
    {
        return format!("{top} on {base}");
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_inside_persists_across_occlusion_and_clears_when_removed() {
        let mut ledger = WorldLedger::default();
        let observed_inside = json!({
            "telemetry": {"timestamp_ns": 1_000_000u64},
            "objects": [
                {"label": "spoon", "instance_id": 1, "visibility": "Visible", "pos_world": [0.45, 0.1, 0.04], "half_extents": [0.02, 0.02, 0.02]},
                {"label": "bowl", "instance_id": 1, "visibility": "Visible", "pos_world": [0.45, 0.1, 0.04], "half_extents": [0.07, 0.07, 0.04], "is_container": true},
            ],
            "containment": [
                {"subject": "spoon", "relation": "INSIDE", "target": "bowl"}
            ]
        });
        let w1 = ledger.reconcile_world(observed_inside);
        assert_eq!(w1["stored_relations"][0]["relation"], "INSIDE");
        assert_eq!(w1["stored_relations"][0]["source"], "observed");

        // Next tick: spoon becomes occluded inside bowl while bowl remains tracked.
        let occluded = json!({
            "telemetry": {"timestamp_ns": 2_000_000u64},
            "objects": [
                {"label": "spoon", "instance_id": 1, "visibility": "Occluded", "pos_world": [0.45, 0.1, 0.04], "half_extents": [0.02, 0.02, 0.02]},
                {"label": "bowl", "instance_id": 1, "visibility": "Visible", "pos_world": [0.45, 0.1, 0.04], "half_extents": [0.07, 0.07, 0.04], "is_container": true},
            ],
            "containment": []
        });
        let w2 = ledger.reconcile_world(occluded);
        assert_eq!(w2["stored_relations"][0]["relation"], "STORED_INSIDE");
        assert_eq!(w2["stored_relations"][0]["source"], "remembered");

        // Next tick: spoon is observed on the table outside bowl -> clears STORED_INSIDE.
        let on_table = json!({
            "telemetry": {"timestamp_ns": 3_000_000u64},
            "objects": [
                {"label": "spoon", "instance_id": 1, "visibility": "Visible", "pos_world": [0.55, -0.1, 0.02], "half_extents": [0.02, 0.02, 0.02]},
                {"label": "bowl", "instance_id": 1, "visibility": "Visible", "pos_world": [0.45, 0.1, 0.04], "half_extents": [0.07, 0.07, 0.04], "is_container": true},
            ],
            "containment": [
                {"subject": "spoon", "relation": "ON_TABLE", "target": "table"}
            ]
        });
        let w3 = ledger.reconcile_world(on_table);
        assert!(w3["stored_relations"].as_array().unwrap().is_empty());
    }

    #[test]
    fn plan_ledger_tracks_multi_step_progress_across_partial_failure() {
        let mut ledger = WorldLedger::default();
        let steps = vec![
            json!({"description": "Inspect bowl", "skill": "inspect_wrist", "args": {"label": "bowl"}}),
            json!({"description": "Carry spoon into bowl", "skill": "carry", "args": {"label": "spoon", "target_label": "bowl"}}),
            json!({"description": "Stack cup on saucer", "skill": "stack", "args": {"top_label": "cup", "base_label": "saucer"}}),
        ];
        let p0 = ledger.set_plan("Tidy table", &steps);
        assert_eq!(p0["completed_count"], 0);
        assert_eq!(p0["next_pending_step"]["step_index"], 0);

        ledger.begin_execution(&steps);
        ledger.record_step(&steps[0], &json!({"ok": true}));
        ledger.record_step(
            &steps[1],
            &json!({"ok": false, "fault": {"kind": "TrackingLost", "message": "stale"}}),
        );
        let p1 = ledger.plan.as_ref().unwrap().to_json();
        assert_eq!(p1["steps"][0]["status"], "done");
        assert_eq!(p1["steps"][1]["status"], "failed");
        assert_eq!(p1["steps"][1]["fault_kind"], "TrackingLost");
        assert_eq!(p1["steps"][2]["status"], "pending");
        assert_eq!(p1["next_pending_step"]["step_index"], 2);
    }

    #[test]
    fn running_a_part_of_the_plan_keeps_the_rest_and_counts_each_try_once() {
        let carry =
            |l: &str| json!({"skill": "carry", "args": {"label": l, "target_label": "box"}});
        let steps = [carry("spoon"), carry("cup"), carry("lid")];
        let mut ledger = WorldLedger::default();
        ledger.set_plan("Pack the box", &steps);
        let mut run = |step: &Value, ok: bool| {
            ledger.begin_execution(std::slice::from_ref(step));
            ledger.record_step(step, &json!({ "ok": ok }));
            ledger.plan.as_ref().unwrap().to_json()
        };
        let other = run(&carry("apple"), true);
        assert_eq!(other["completed_count"], 0, "an apple is not the spoon");
        run(&steps[1], false);
        let p = run(&steps[1], true);
        assert_eq!(p["goal"], "Pack the box");
        assert_eq!(p["steps"][1]["status"], "done");
        assert_eq!(p["steps"][1]["attempts"], 2);
        assert_eq!(p["next_pending_step"]["step_index"], 0);
    }

    #[test]
    fn a_thing_that_went_missing_is_not_stored_and_a_new_scene_starts_empty() {
        let world = |spoon: &str, bowl: &str| {
            json!({
                "objects": [
                    {"label": "spoon", "visibility": spoon},
                    {"label": "bowl", "visibility": bowl},
                ],
                // The geometry still uses the last known places.
                "containment": [{"subject": "spoon", "relation": "INSIDE", "target": "bowl"}],
            })
        };
        let stored = |now: Value| {
            let mut ledger = WorldLedger::default();
            ledger.enter_scene(7);
            ledger.reconcile_world(world("Visible", "Visible"));
            ledger.reconcile_world(now)["stored_relations"]
                .as_array()
                .unwrap()
                .len()
        };
        assert_eq!(stored(world("Occluded", "Visible")), 1);
        for lost in ["MovedUnconfirmed", "TrackingLost"] {
            assert_eq!(stored(world(lost, "Visible")), 0, "spoon {lost}");
            assert_eq!(stored(world("Occluded", lost)), 0, "bowl {lost}");
        }

        let mut ledger = WorldLedger::default();
        let unseen = ledger.reconcile_world(world("Occluded", "Visible"));
        assert_eq!(unseen["stored_relations"], json!([]), "never seen there");
        ledger.enter_scene(7);
        ledger.set_plan("Tidy", &[]);
        ledger.reconcile_world(world("Visible", "Visible"));
        ledger.enter_scene(7);
        assert!(ledger.plan.is_some() && !ledger.relations.is_empty());
        ledger.enter_scene(8);
        assert!(ledger.plan.is_none() && ledger.relations.is_empty());
    }
}
