//! MCP JSON-RPC 2.0 router & tool definitions for `fulcrum_mcp`.

use crate::bimanual::{BimanualSession, opt_vec3, req_vec3};
use crate::capture::capture_view_native;
use crate::jobs::{Blocking, JobQueue, run_plan};
use crate::predicates::enrich_world_state;
use crate::shm_client::{LazyShmSession, build_tag_cmd, make_key};
use fulcrum_types::{CommandOp, CommandPacket, HarnessReport, ObjectKey};
use serde_json::{Value, json};
use std::time::Duration;

const CMD_TIMEOUT: Duration = Duration::from_secs(60);

pub fn all_tools() -> Value {
    json!([
        {
            "name": "observe_world",
            "description": "Read live 60-200 Hz tagged ObjectSlots, unlabeled foreground 3D clusters ([1],[2],...), SkillCache priors, delta events, and 1 kHz robot telemetry from shared memory.",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "capture_view",
            "description": "Capture a live calibrated RGB camera image (`overhead_cam` or `wrist_cam`) with Set-of-Mark unlabeled cluster badges `[1], [2], ...` projected from 3D sensors.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "camera": {"type": "string", "default": "overhead_cam", "enum": ["overhead_cam", "wrist_cam"]}
                }
            }
        },
        {
            "name": "tag_object",
            "description": "Bind a semantic label and physical priors to a live unlabeled 3D cluster (`cluster_id`) discovered via `capture_view` or `observe_world`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "cluster_id": {"type": "integer"},
                    "label": {"type": "string"},
                    "instance_id": {"type": "integer", "default": 1},
                    "material": {"type": "string", "default": "unknown"},
                    "fragility": {"type": "number", "default": 0.3},
                    "is_container": {"type": "boolean", "default": false},
                    "has_liquid": {"type": "boolean", "default": false}
                },
                "required": ["cluster_id", "label"]
            }
        },
        {
            "name": "pick",
            "description": "Execute swept-volume verified grasp on a tracked object by label + instance_id. Fail-fast SafetyFault on collision/blocker.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "instance_id": {"type": "integer", "default": 1},
                    "allow_auto_clear": {"type": "boolean", "default": true}
                },
                "required": ["label"]
            }
        },
        {
            "name": "place",
            "description": "Execute swept-volume verified transport and force-terminated touchdown placement at [x, y, z].",
            "inputSchema": {
                "type": "object",
                "properties": {"xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}},
                "required": ["xyz"]
            }
        },
        {
            "name": "stack",
            "description": "Verify surface flatness + CoM support stability, then stack top_label onto base_label. Refuses with UnstableStack if unstable.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "top_label": {"type": "string"},
                    "base_label": {"type": "string"},
                    "top_instance": {"type": "integer", "default": 1},
                    "base_instance": {"type": "integer", "default": 1},
                    "allow_auto_clear": {"type": "boolean", "default": true}
                },
                "required": ["top_label", "base_label"]
            }
        },
        {
            "name": "flip",
            "description": "Execute swept-verified 180-degree physical flip of an object around an axis.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "instance_id": {"type": "integer", "default": 1},
                    "axis": {"type": "array", "items": {"type": "number"}, "default": [1.0, 0.0, 0.0]},
                    "angle_rad": {"type": "number", "default": 3.14159265},
                    "allow_auto_clear": {"type": "boolean", "default": true}
                },
                "required": ["label"]
            }
        },
        {
            "name": "push",
            "description": "Non-prehensile compliant push/slide for wide or heavy objects.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "target_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "instance_id": {"type": "integer", "default": 1}
                },
                "required": ["label", "target_xyz"]
            }
        },
        {
            "name": "pour",
            "description": "Verified SO(3) liquid/particle pour from `source_label` into `target_label`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source_label": {"type": "string"},
                    "target_label": {"type": "string"},
                    "source_instance": {"type": "integer", "default": 1},
                    "target_instance": {"type": "integer", "default": 1},
                    "angle_rad": {"type": "number", "default": 1.82},
                    "allow_auto_clear": {"type": "boolean", "default": true}
                },
                "required": ["source_label", "target_label"]
            }
        },
        {
            "name": "pull_articulated",
            "description": "Compliant articulated pull for drawers or sliding doors at ANY unknown yaw angle.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "handle_label": {"type": "string"},
                    "instance_id": {"type": "integer", "default": 1},
                    "pull_axis_hint": {"type": "array", "items": {"type": "number"}, "default": [0.0, -1.0, 0.0]},
                    "distance_m": {"type": "number", "default": 0.12}
                },
                "required": ["handle_label"]
            }
        },
        {
            "name": "carry",
            "description": "Consolidated self-checking pick-and-place skill with reachability dry-run and bounded near-miss recovery.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "target_label": {"type": "string"},
                    "target_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "instance_id": {"type": "integer", "default": 1},
                    "target_instance": {"type": "integer", "default": 1},
                    "allow_auto_clear": {"type": "boolean", "default": true}
                },
                "required": ["label"]
            }
        },
        {
            "name": "press",
            "description": "Torque-sensed compliant button/switch/knob press using the 1 kHz MomentumObserver.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "instance_id": {"type": "integer", "default": 1},
                    "axis": {"type": "array", "items": {"type": "number"}, "default": [0.0, 0.0, -1.0]},
                    "force_n": {"type": "number", "default": 5.0}
                },
                "required": ["label"]
            }
        },
        {
            "name": "insert",
            "description": "Coaxial compliant insertion of `source_label` into `receptacle_label`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source_label": {"type": "string"},
                    "receptacle_label": {"type": "string"},
                    "source_instance": {"type": "integer", "default": 1},
                    "receptacle_instance": {"type": "integer", "default": 1},
                    "allow_auto_clear": {"type": "boolean", "default": true}
                },
                "required": ["source_label", "receptacle_label"]
            }
        },
        {
            "name": "execute_plan",
            "description": "Execute a multi-step sequence of skills and wait for the result. Steps whose goal already holds in the live world are skipped; stops at the first failure. Use `submit` to run the same plan without blocking.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "skill": {"type": "string"},
                                "args": {"type": "object"}
                            },
                            "required": ["skill", "args"]
                        }
                    }
                },
                "required": ["steps"]
            }
        },
        {
            "name": "submit",
            "description": "Start a skill or plan WITHOUT waiting and return a job_id at once, so you can keep observing and reasoning while the arm moves. Pass {skill, args} or {steps:[{skill,args}]}. Before each step the live world is re-checked and steps whose goal already holds are skipped.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string"},
                    "args": {"type": "object"},
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"skill": {"type": "string"}, "args": {"type": "object"}},
                            "required": ["skill", "args"]
                        }
                    }
                }
            }
        },
        {
            "name": "status",
            "description": "Progress of a submitted job (queued/running/succeeded/failed/cancelled, current step, per-step receipts). Omit job_id to list all jobs.",
            "inputSchema": {"type": "object", "properties": {"job_id": {"type": "integer"}}}
        },
        {
            "name": "cancel",
            "description": "Cancel a submitted job: the motion in progress stops within milliseconds and the arm holds; remaining steps are dropped.",
            "inputSchema": {"type": "object", "properties": {"job_id": {"type": "integer"}}, "required": ["job_id"]}
        },
        {
            "name": "get_harness_report",
            "description": "Markdown report from the persistent episode log: per-skill success rates and failure clusters (skill, fault, link, failing stage) ranked by frequency. Use it to decide what to retry differently or what the harness must improve.",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "emergency_stop",
            "description": "Engage immediate 1 ms gravity-compensated SafeHold.",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "get_trace",
            "description": "Read structured flight-recorder timing & jitter traces directly from shared memory.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "cmd_id": {"type": "integer", "default": 0},
                    "limit": {"type": "integer", "default": 5}
                }
            }
        },
        {
            "name": "inspect_wrist",
            "description": "Move the eye-in-hand wrist_cam above a labeled object or 3D ROI to carve visibility into occluded bowls/drawers/clutter, fuse wrist depth into WorldMemory, and return the live wrist_cam Set-of-Mark view plus discovered clusters.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "instance_id": {"type": "integer", "default": 1},
                    "target_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "standoff_m": {"type": "number", "default": 0.24}
                }
            }
        },
        {
            "name": "set_plan",
            "description": "Register or replace the persistent semantic <plan> ledger across VLM turns so multi-step goals survive slow turns, occlusions, and partial retries.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "goal": {"type": "string"},
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "description": {"type": "string"},
                                "skill": {"type": "string"},
                                "args": {"type": "object"}
                            },
                            "required": ["skill", "args"]
                        }
                    }
                },
                "required": ["goal", "steps"]
            }
        },
        {
            "name": "update_plan_step",
            "description": "Update the status of a step in the persistent semantic <plan> ledger (`pending`, `in_progress`, `done`, `skipped`, or `failed`).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "step_index": {"type": "integer"},
                    "status": {"type": "string", "enum": ["pending", "in_progress", "done", "skipped", "failed"]},
                    "reason": {"type": "string"}
                },
                "required": ["step_index", "status"]
            }
        },
        {
            "name": "bimanual_parallel",
            "description": "Execute two independent verified 1 kHz skills simultaneously on left and right arms after cross-arm swept separation check.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "left": {"type": "object"},
                    "right": {"type": "object"},
                    "min_cross_arm_separation_m": {"type": "number", "default": 0.16}
                },
                "required": ["left", "right"]
            }
        },
        {
            "name": "bimanual_handoff",
            "description": "Cross-workspace bimanual handoff via shared center zone.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "from_arm": {"type": "string", "enum": ["left", "right"], "default": "left"},
                    "label": {"type": "string"},
                    "handoff_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "final_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "instance_id": {"type": "integer", "default": 1}
                },
                "required": ["from_arm", "label", "handoff_xyz", "final_xyz"]
            }
        },
        {
            "name": "bimanual_coupled_carry",
            "description": "Carry a wide object level with both arms simultaneously.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "left_label": {"type": "string"},
                    "right_label": {"type": "string"},
                    "target_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                    "grip_half_span_m": {"type": "number", "default": 0.14}
                },
                "required": ["left_label", "right_label", "target_xyz"]
            }
        }
    ])
}

pub fn handle_rpc(
    session: &mut LazyShmSession,
    bimanual: &BimanualSession,
    jobs: &JobQueue,
    msg: &Value,
) -> Option<Value> {
    let req_id = msg.get("id").cloned().unwrap_or(Value::Null);
    let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

    let result = match method {
        "initialize" => json!({
            "protocolVersion": "2024-11-05",
            "serverInfo": {"name": "fulcrum-mcp", "version": "0.3.0"},
            "capabilities": {"tools": {}}
        }),
        "notifications/initialized" => return None,
        "tools/list" => json!({ "tools": all_tools() }),
        "tools/call" => {
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            match call_tool(session, bimanual, jobs, name, &args) {
                Ok(tool_result) => {
                    return Some(json!({ "jsonrpc": "2.0", "id": req_id, "result": tool_result }));
                }
                Err(err) => {
                    return Some(json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json!({"ok": false, "error": err}).to_string()}],
                            "isError": true
                        }
                    }));
                }
            }
        }
        _ => {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": format!("Unknown method: {method}")}
            }));
        }
    };
    Some(json!({ "jsonrpc": "2.0", "id": req_id, "result": result }))
}

fn call_tool(
    session: &mut LazyShmSession,
    bimanual: &BimanualSession,
    jobs: &JobQueue,
    name: &str,
    args: &Value,
) -> Result<Value, String> {
    if name.starts_with("bimanual_") {
        let payload = bimanual.handle_tool(name, args)?;
        return Ok(json!({ "content": [{"type": "text", "text": payload.to_string()}] }));
    }
    if name == "capture_view" {
        return capture_view_native(session, args);
    }
    if name == "inspect_wrist" {
        let packet = skill_packet("inspect_wrist", args)?
            .ok_or_else(|| "invalid inspect_wrist arguments".to_string())?;
        let receipt = session.send_command(packet, CMD_TIMEOUT)?;
        let world = {
            let enriched = enrich_world_state(session.observe_world()?);
            session
                .ledger
                .lock()
                .expect("ledger lock")
                .reconcile_world(enriched)
        };
        let mut out = json!({
            "ok": receipt["ok"],
            "receipt": receipt,
            "clusters": world["clusters"],
            "stored_relations": world["stored_relations"],
            "workspace_blockers": world["workspace_blockers"],
            "plan": world["plan"],
        });
        if let Ok(view) = capture_view_native(session, &json!({"camera": "wrist_cam"}))
            && let Some(arr) = view.get("content").and_then(|c| c.as_array())
        {
            let mut content = arr.clone();
            if let Some(last) = content.last_mut()
                && last.get("type").and_then(|t| t.as_str()) == Some("text")
            {
                if let Some(txt) = last.get("text").and_then(|t| t.as_str())
                    && let Ok(meta) = serde_json::from_str::<Value>(txt)
                {
                    out["view"] = meta;
                }
                *last = json!({ "type": "text", "text": out.to_string() });
                return Ok(json!({ "content": content }));
            }
        }
        return Ok(json!({ "content": [{ "type": "text", "text": out.to_string() }] }));
    }

    if let Some(packet) = skill_packet(name, args)? {
        let receipt = session.send_command(packet, CMD_TIMEOUT)?;
        return Ok(json!({ "content": [{ "type": "text", "text": receipt.to_string() }] }));
    }

    let payload = match name {
        "observe_world" => {
            let enriched = enrich_world_state(session.observe_world()?);
            session
                .ledger
                .lock()
                .expect("ledger lock")
                .reconcile_world(enriched)
        }
        "set_plan" => {
            let goal = req_str(args, "goal")?;
            let steps = args
                .get("steps")
                .and_then(|v| v.as_array())
                .ok_or("Missing steps array")?;
            for st in steps {
                let sk = st.get("skill").and_then(|v| v.as_str()).unwrap_or("");
                let sa = st.get("args").cloned().unwrap_or_else(|| json!({}));
                skill_packet(sk, &sa)?.ok_or_else(|| format!("`{sk}` cannot be a plan step"))?;
            }
            session
                .ledger
                .lock()
                .expect("ledger lock")
                .set_plan(goal, steps)
        }
        "update_plan_step" => {
            let idx = args
                .get("step_index")
                .and_then(|v| v.as_u64())
                .ok_or("Missing step_index")? as usize;
            let status = req_str(args, "status")?;
            let reason = args.get("reason").and_then(|v| v.as_str());
            session
                .ledger
                .lock()
                .expect("ledger lock")
                .update_step(idx, status, reason)?
        }
        "execute_plan" => {
            let steps = args
                .get("steps")
                .and_then(|v| v.as_array())
                .ok_or("Missing steps array")?;
            run_plan(session, steps, &Blocking)
        }
        "submit" => jobs.submit(args)?,
        "status" => jobs.status(args.get("job_id").and_then(|v| v.as_u64()))?,
        "cancel" => jobs.cancel(
            args.get("job_id")
                .and_then(|v| v.as_u64())
                .ok_or("Missing job_id")?,
        )?,
        "emergency_stop" => {
            jobs.halt_all();
            session.emergency_stop(CMD_TIMEOUT)?
        }
        "get_harness_report" => {
            let path = std::env::var("FULCRUM_TRACE_LOG")
                .unwrap_or_else(|_| "/tmp/fulcrum_trace.jsonl".into());
            let log = std::fs::read_to_string(&path)
                .map_err(|e| format!("cannot read episode log {path}: {e}"))?;
            let report = HarnessReport::from_jsonl(&log);
            return Ok(json!({ "content": [{ "type": "text", "text": report.to_markdown() }] }));
        }
        "get_trace" => {
            let cmd_id = args.get("cmd_id").and_then(|v| v.as_u64()).unwrap_or(0);
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(5) as usize;
            let traces = session.get_traces(cmd_id, limit)?;
            json!({ "traces": traces })
        }
        other => return Err(format!("Unknown tool: {other}")),
    };
    Ok(json!({ "content": [{ "type": "text", "text": payload.to_string() }] }))
}

/// Kernel command for a skill tool, or `None` if `name` is not a kernel skill. Shared by the
/// blocking tools and async `submit`, so each skill's argument mapping lives in one place.
pub fn skill_packet(name: &str, args: &Value) -> Result<Option<CommandPacket>, String> {
    let packet = match name {
        "tag_object" => {
            let cid = args
                .get("cluster_id")
                .and_then(|v| v.as_u64())
                .ok_or("Missing cluster_id")? as u32;
            let lbl = req_str(args, "label")?;
            let inst = args
                .get("instance_id")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            let mat = args
                .get("material")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            let frag = args
                .get("fragility")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.3);
            let is_cont = args
                .get("is_container")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let has_liq = args
                .get("has_liquid")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            build_tag_cmd(cid, lbl, inst, mat, frag, is_cont, has_liq)
        }
        "pick" => {
            let lbl = req_str(args, "label")?;
            let inst = args
                .get("instance_id")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            let auto = u8::from(
                args.get("allow_auto_clear")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
            );
            CommandPacket {
                op: CommandOp::Pick as u32,
                primary: make_key(lbl, inst),
                allow_auto_clear_blocker: auto,
                ..CommandPacket::default()
            }
        }
        "place" => {
            let xyz = req_vec3(args, "xyz")?;
            CommandPacket {
                op: CommandOp::PlaceAtPose as u32,
                target_pos: xyz,
                upright_lock: 1,
                ..CommandPacket::default()
            }
        }
        "stack" => {
            let top = req_str(args, "top_label")?;
            let base = req_str(args, "base_label")?;
            let top_i = args
                .get("top_instance")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            let base_i = args
                .get("base_instance")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            let auto = u8::from(
                args.get("allow_auto_clear")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
            );
            CommandPacket {
                op: CommandOp::Stack as u32,
                primary: make_key(top, top_i),
                secondary: make_key(base, base_i),
                allow_auto_clear_blocker: auto,
                ..CommandPacket::default()
            }
        }
        "flip" => {
            let lbl = req_str(args, "label")?;
            let inst = args
                .get("instance_id")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            let ax = opt_vec3(args, "axis").unwrap_or([1.0, 0.0, 0.0]);
            let ang = args
                .get("angle_rad")
                .and_then(|v| v.as_f64())
                .unwrap_or(std::f64::consts::PI) as f32;
            let auto = u8::from(
                args.get("allow_auto_clear")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
            );
            CommandPacket {
                op: CommandOp::Flip as u32,
                primary: make_key(lbl, inst),
                target_axis: ax,
                angle_rad: ang,
                allow_auto_clear_blocker: auto,
                ..CommandPacket::default()
            }
        }
        "push" => {
            let lbl = req_str(args, "label")?;
            let xyz = req_vec3(args, "target_xyz")?;
            let inst = args
                .get("instance_id")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            CommandPacket {
                op: CommandOp::Push as u32,
                primary: make_key(lbl, inst),
                target_pos: xyz,
                ..CommandPacket::default()
            }
        }
        "pour" => {
            let src = req_str(args, "source_label")?;
            let dst = req_str(args, "target_label")?;
            let si = args
                .get("source_instance")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            let ti = args
                .get("target_instance")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            let ang = args
                .get("angle_rad")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.82) as f32;
            let auto = u8::from(
                args.get("allow_auto_clear")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
            );
            CommandPacket {
                op: CommandOp::Pour as u32,
                primary: make_key(src, si),
                secondary: make_key(dst, ti),
                angle_rad: ang,
                allow_auto_clear_blocker: auto,
                ..CommandPacket::default()
            }
        }
        "pull_articulated" => {
            let h = req_str(args, "handle_label")?;
            let inst = args
                .get("instance_id")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            let ax = opt_vec3(args, "pull_axis_hint").unwrap_or([0.0, -1.0, 0.0]);
            let dist = args
                .get("distance_m")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.12) as f32;
            CommandPacket {
                op: CommandOp::PullArticulated as u32,
                primary: make_key(h, inst),
                target_axis: ax,
                angle_rad: dist,
                ..CommandPacket::default()
            }
        }
        "carry" => {
            let lbl = req_str(args, "label")?;
            let inst = args
                .get("instance_id")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            let ti = args
                .get("target_instance")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            let sec = args
                .get("target_label")
                .and_then(|v| v.as_str())
                .map(|t| make_key(t, ti))
                .unwrap_or(ObjectKey::EMPTY);
            // A destination is required; a malformed `target_xyz` is an error, never the origin.
            let tpos = if args.get("target_xyz").is_some() || sec.is_empty() {
                req_vec3(args, "target_xyz")?
            } else {
                [0.0; 3]
            };
            let auto = u8::from(
                args.get("allow_auto_clear")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
            );
            CommandPacket {
                op: CommandOp::Carry as u32,
                primary: make_key(lbl, inst),
                secondary: sec,
                target_pos: tpos,
                allow_auto_clear_blocker: auto,
                ..CommandPacket::default()
            }
        }
        "press" => {
            let lbl = req_str(args, "label")?;
            let inst = args
                .get("instance_id")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            let ax = opt_vec3(args, "axis").unwrap_or([0.0, 0.0, -1.0]);
            let force_n = args.get("force_n").and_then(|v| v.as_f64()).unwrap_or(5.0) as f32;
            CommandPacket {
                op: CommandOp::Press as u32,
                primary: make_key(lbl, inst),
                target_axis: ax,
                angle_rad: force_n,
                ..CommandPacket::default()
            }
        }
        "insert" => {
            let src = req_str(args, "source_label")?;
            let dst = req_str(args, "receptacle_label")?;
            let si = args
                .get("source_instance")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            let ti = args
                .get("receptacle_instance")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            let auto = u8::from(
                args.get("allow_auto_clear")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
            );
            CommandPacket {
                op: CommandOp::Insert as u32,
                primary: make_key(src, si),
                secondary: make_key(dst, ti),
                allow_auto_clear_blocker: auto,
                ..CommandPacket::default()
            }
        }
        "inspect_wrist" => {
            let inst = args
                .get("instance_id")
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as u32;
            let primary = args
                .get("label")
                .and_then(|v| v.as_str())
                .map(|l| make_key(l, inst))
                .unwrap_or(ObjectKey::EMPTY);
            let tpos = if args.get("target_xyz").is_some() || primary.is_empty() {
                req_vec3(args, "target_xyz")?
            } else {
                [0.0; 3]
            };
            let standoff = args
                .get("standoff_m")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.24) as f32;
            CommandPacket {
                op: CommandOp::InspectView as u32,
                primary,
                target_pos: tpos,
                angle_rad: standoff,
                ..CommandPacket::default()
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(packet))
}

fn req_str<'a>(args: &'a Value, k: &str) -> Result<&'a str, String> {
    args.get(k)
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("Missing required string argument `{k}`"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fulcrum_shm::ShmBus;
    use fulcrum_types::{CommandReceipt, UnlabeledCluster};

    #[test]
    fn mcp_rpc_initialize_tools_and_live_shm_roundtrip() {
        let shm_path =
            std::env::temp_dir().join(format!("fulcrum_mcp_test_{}.shm", std::process::id()));
        let server = ShmBus::create(&shm_path, true).expect("create shm");

        // Publish one unlabeled foreground cluster + one telemetry sample.
        let mut csnap = fulcrum_shm::ClusterTableSnapshot {
            count: 1,
            _pad: 0,
            clusters: [UnlabeledCluster::default(); fulcrum_types::MAX_CLUSTERS],
        };
        csnap.clusters[0].cluster_id = 1;
        csnap.clusters[0].point_count = 64;
        csnap.clusters[0].centroid = [0.42, 0.05, 0.06];
        csnap.clusters[0].half_extents = [0.03, 0.03, 0.05];
        server.publish_clusters(&csnap);

        let mut session = LazyShmSession::new(&shm_path);
        let bimanual = BimanualSession::from_env();
        let jobs = JobQueue::spawn(&shm_path.to_string_lossy());

        let init = handle_rpc(
            &mut session,
            &bimanual,
            &jobs,
            &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
        )
        .expect("init response");
        assert_eq!(init["result"]["serverInfo"]["name"], "fulcrum-mcp");

        let tools = handle_rpc(
            &mut session,
            &bimanual,
            &jobs,
            &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        )
        .expect("tools/list");
        let list = tools["result"]["tools"].as_array().expect("tool array");
        assert!(list.iter().any(|t| t["name"] == "observe_world"));
        assert!(list.iter().any(|t| t["name"] == "inspect_wrist"));
        assert!(list.iter().any(|t| t["name"] == "set_plan"));
        assert!(list.iter().any(|t| t["name"] == "update_plan_step"));
        assert!(list.iter().any(|t| t["name"] == "bimanual_parallel"));

        let obs = handle_rpc(
            &mut session,
            &bimanual,
            &jobs,
            &json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "observe_world", "arguments": {}}}),
        )
        .expect("observe_world");
        let txt = obs["result"]["content"][0]["text"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(txt).unwrap();
        assert_eq!(parsed["clusters"].as_array().unwrap().len(), 1);

        // Simulate daemon replying on SHM for a tag_object call.
        std::thread::scope(|s| {
            s.spawn(|| {
                let cmd = loop {
                    if let Some(c) = server.pop_command() {
                        break c;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                };
                let mut rec = CommandReceipt::default();
                rec.cmd_id = cmd.cmd_id;
                rec.ok = 1;
                server.publish_receipt(rec);
            });
            let tag_resp = handle_rpc(
                &mut session,
                &bimanual,
                &jobs,
                &json!({
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "tag_object", "arguments": {"cluster_id": 1, "label": "mug"}}
                }),
            )
            .expect("tag_object");
            let t_txt = tag_resp["result"]["content"][0]["text"].as_str().unwrap();
            let t_json: Value = serde_json::from_str(t_txt).unwrap();
            assert_eq!(t_json["ok"], true);
        });
    }
}
