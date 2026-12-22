//! Dual-arm bimanual coordinator executing parallel, handoff, and coupled-carry ops
//! directly across two native POSIX shared-memory buses (`FULCRUM_LEFT_SHM` & `FULCRUM_RIGHT_SHM`).

use crate::shm_client::{LazyShmSession, build_tag_cmd, make_key};
use fulcrum_types::{CommandOp, CommandPacket, ObjectKey};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::Duration;

const CMD_TIMEOUT: Duration = Duration::from_secs(60);

pub struct BimanualSession {
    left_path: PathBuf,
    right_path: PathBuf,
}

impl Default for BimanualSession {
    fn default() -> Self {
        Self::from_env()
    }
}

impl BimanualSession {
    pub fn from_env() -> Self {
        let left = std::env::var("FULCRUM_LEFT_SHM")
            .unwrap_or_else(|_| "/tmp/fulcrum_left.shm".to_string());
        let right = std::env::var("FULCRUM_RIGHT_SHM")
            .unwrap_or_else(|_| "/tmp/fulcrum_right.shm".to_string());
        Self {
            left_path: PathBuf::from(left),
            right_path: PathBuf::from(right),
        }
    }

    pub fn handle_tool(&self, name: &str, args: &Value) -> Result<Value, String> {
        if !self.left_path.is_file() || !self.right_path.is_file() {
            return Err(format!(
                "Dual-arm SHM buses not active ({}, {}). Start left and right `fulcrum_daemon` instances first.",
                self.left_path.display(),
                self.right_path.display()
            ));
        }

        match name {
            "bimanual_parallel" => self.run_parallel(args),
            "bimanual_handoff" => self.run_handoff(args),
            "bimanual_coupled_carry" => self.run_coupled_carry(args),
            _ => Err(format!("Unknown bimanual MCP tool: {name}")),
        }
    }

    fn run_parallel(&self, args: &Value) -> Result<Value, String> {
        let l_spec = args.get("left").ok_or("Missing `left` spec")?;
        let r_spec = args.get("right").ok_or("Missing `right` spec")?;
        let min_sep = args
            .get("min_cross_arm_separation_m")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.16);

        let l_skill = l_spec
            .get("skill")
            .and_then(|v| v.as_str())
            .ok_or("Missing left.skill")?;
        let r_skill = r_spec
            .get("skill")
            .and_then(|v| v.as_str())
            .ok_or("Missing right.skill")?;
        let l_args = l_spec.get("args").cloned().unwrap_or_else(|| json!({}));
        let r_args = r_spec.get("args").cloned().unwrap_or_else(|| json!({}));

        let mut left = LazyShmSession::new(&self.left_path);
        let mut right = LazyShmSession::new(&self.right_path);
        let wl = left.observe_world()?;
        let wr = right.observe_world()?;

        if let (Some(l_xy), Some(r_xy)) =
            (resolve_goal_xy(&wl, &l_args), resolve_goal_xy(&wr, &r_args))
        {
            let sep = (l_xy[0] - r_xy[0]).hypot(l_xy[1] - r_xy[1]);
            if sep < min_sep {
                return Ok(json!({
                    "ok": false,
                    "fault": {
                        "kind": "SweptCollision",
                        "reason": "cross_arm_corridor_conflict",
                        "separation_m": (sep * 10000.0).round() / 10000.0,
                        "required_m": min_sep,
                    }
                }));
            }
        }

        std::thread::scope(|s| {
            let h1 = s.spawn(|| dispatch_arm(&mut left, l_skill, &l_args));
            let h2 = s.spawn(|| dispatch_arm(&mut right, r_skill, &r_args));
            let rl = h1
                .join()
                .map_err(|_| "left worker panicked".to_string())??;
            let rr = h2
                .join()
                .map_err(|_| "right worker panicked".to_string())??;
            let ok = rl.get("ok").and_then(|v| v.as_bool()).unwrap_or(false)
                && rr.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
            Ok(json!({ "ok": ok, "left": rl, "right": rr }))
        })
    }

    fn run_handoff(&self, args: &Value) -> Result<Value, String> {
        let from_arm = args
            .get("from_arm")
            .and_then(|v| v.as_str())
            .unwrap_or("left");
        let lbl = args
            .get("label")
            .and_then(|v| v.as_str())
            .ok_or("Missing `label`")?;
        let inst = args
            .get("instance_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as u32;
        let h_xyz = req_vec3(args, "handoff_xyz")?;
        let f_xyz = req_vec3(args, "final_xyz")?;

        let (g_path, r_path) = if from_arm == "left" {
            (&self.left_path, &self.right_path)
        } else {
            (&self.right_path, &self.left_path)
        };
        let mut giver = LazyShmSession::new(g_path);
        let mut receiver = LazyShmSession::new(r_path);

        let r1 = giver.send_command(
            CommandPacket {
                op: CommandOp::Carry as u32,
                primary: make_key(lbl, inst),
                secondary: ObjectKey::EMPTY,
                target_pos: h_xyz,
                allow_auto_clear_blocker: 1,
                ..CommandPacket::default()
            },
            CMD_TIMEOUT,
        )?;
        if !r1.get("ok").and_then(|v| v.as_bool()).unwrap_or(false) {
            return Ok(json!({ "ok": false, "stage": "giver_carry", "giver": r1 }));
        }

        let wr_obs = receiver.observe_world()?;
        let best_cl = wr_obs
            .get("clusters")
            .and_then(|v| v.as_array())
            .and_then(|arr| {
                arr.iter().min_by(|a, b| {
                    let da = cluster_dist_xy(a, h_xyz).unwrap_or(f64::MAX);
                    let db = cluster_dist_xy(b, h_xyz).unwrap_or(f64::MAX);
                    da.total_cmp(&db)
                })
            });

        let Some(cl) = best_cl else {
            return Ok(
                json!({ "ok": false, "stage": "receiver_perceive", "fault": { "kind": "TrackingLost" } }),
            );
        };
        if cluster_dist_xy(cl, h_xyz).unwrap_or(f64::MAX) > 0.08 {
            return Ok(
                json!({ "ok": false, "stage": "receiver_perceive", "fault": { "kind": "TrackingLost" } }),
            );
        }
        let cid = cl.get("cluster_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        receiver.send_command(
            build_tag_cmd(cid, lbl, inst, "unknown", 0.3, false, false),
            CMD_TIMEOUT,
        )?;

        let r2 = receiver.send_command(
            CommandPacket {
                op: CommandOp::Carry as u32,
                primary: make_key(lbl, inst),
                secondary: ObjectKey::EMPTY,
                target_pos: f_xyz,
                allow_auto_clear_blocker: 1,
                ..CommandPacket::default()
            },
            CMD_TIMEOUT,
        )?;
        let ok = r2.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
        Ok(json!({ "ok": ok, "giver": r1, "receiver": r2 }))
    }

    fn run_coupled_carry(&self, args: &Value) -> Result<Value, String> {
        let span = args
            .get("grip_half_span_m")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.14) as f32;
        if 2.0 * span < 0.12 {
            return Ok(json!({
                "ok": false,
                "fault": { "kind": "SweptCollision", "reason": "grip_span_too_narrow" }
            }));
        }
        let left_lbl = args
            .get("left_label")
            .and_then(|v| v.as_str())
            .ok_or("Missing `left_label`")?;
        let right_lbl = args
            .get("right_label")
            .and_then(|v| v.as_str())
            .ok_or("Missing `right_label`")?;
        let dst = req_vec3(args, "target_xyz")?;
        let l_dst = [dst[0], dst[1] + span, dst[2]];
        let r_dst = [dst[0], dst[1] - span, dst[2]];

        let mut left = LazyShmSession::new(&self.left_path);
        let mut right = LazyShmSession::new(&self.right_path);
        std::thread::scope(|s| {
            let h1 = s.spawn(|| {
                left.send_command(
                    CommandPacket {
                        op: CommandOp::Carry as u32,
                        primary: make_key(left_lbl, 1),
                        secondary: ObjectKey::EMPTY,
                        target_pos: l_dst,
                        allow_auto_clear_blocker: 1,
                        ..CommandPacket::default()
                    },
                    CMD_TIMEOUT,
                )
            });
            let h2 = s.spawn(|| {
                right.send_command(
                    CommandPacket {
                        op: CommandOp::Carry as u32,
                        primary: make_key(right_lbl, 1),
                        secondary: ObjectKey::EMPTY,
                        target_pos: r_dst,
                        allow_auto_clear_blocker: 1,
                        ..CommandPacket::default()
                    },
                    CMD_TIMEOUT,
                )
            });
            let rl = h1
                .join()
                .map_err(|_| "left worker panicked".to_string())??;
            let rr = h2
                .join()
                .map_err(|_| "right worker panicked".to_string())??;
            let ok = rl.get("ok").and_then(|v| v.as_bool()).unwrap_or(false)
                && rr.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
            Ok(json!({ "ok": ok, "left": rl, "right": rr }))
        })
    }
}

fn dispatch_arm(client: &mut LazyShmSession, skill: &str, args: &Value) -> Result<Value, String> {
    let inst = args
        .get("instance_id")
        .and_then(|v| v.as_u64())
        .unwrap_or(1) as u32;
    let auto_clr = u8::from(
        args.get("allow_auto_clear")
            .and_then(|v| v.as_bool())
            .unwrap_or(true),
    );
    match skill {
        "carry" => {
            let lbl = req_str(args, "label")?;
            let sec = args
                .get("target_label")
                .and_then(|v| v.as_str())
                .map(|t| {
                    make_key(
                        t,
                        args.get("target_instance")
                            .and_then(|x| x.as_u64())
                            .unwrap_or(1) as u32,
                    )
                })
                .unwrap_or(ObjectKey::EMPTY);
            let tpos = opt_vec3(args, "target_xyz").unwrap_or([0.0; 3]);
            client.send_command(
                CommandPacket {
                    op: CommandOp::Carry as u32,
                    primary: make_key(lbl, inst),
                    secondary: sec,
                    target_pos: tpos,
                    allow_auto_clear_blocker: auto_clr,
                    ..CommandPacket::default()
                },
                CMD_TIMEOUT,
            )
        }
        "pick" => {
            let lbl = req_str(args, "label")?;
            client.send_command(
                CommandPacket {
                    op: CommandOp::Pick as u32,
                    primary: make_key(lbl, inst),
                    allow_auto_clear_blocker: auto_clr,
                    ..CommandPacket::default()
                },
                CMD_TIMEOUT,
            )
        }
        "place" => {
            let xyz = req_vec3(args, "xyz")?;
            client.send_command(
                CommandPacket {
                    op: CommandOp::PlaceAtPose as u32,
                    target_pos: xyz,
                    upright_lock: 1,
                    ..CommandPacket::default()
                },
                CMD_TIMEOUT,
            )
        }
        "push" => {
            let lbl = req_str(args, "label")?;
            let xyz = req_vec3(args, "target_xyz")?;
            client.send_command(
                CommandPacket {
                    op: CommandOp::Push as u32,
                    primary: make_key(lbl, inst),
                    target_pos: xyz,
                    ..CommandPacket::default()
                },
                CMD_TIMEOUT,
            )
        }
        "press" => {
            let lbl = req_str(args, "label")?;
            let axis = opt_vec3(args, "axis").unwrap_or([0.0, 0.0, -1.0]);
            let force_n = args.get("force_n").and_then(|v| v.as_f64()).unwrap_or(5.0) as f32;
            client.send_command(
                CommandPacket {
                    op: CommandOp::Press as u32,
                    primary: make_key(lbl, inst),
                    target_axis: axis,
                    angle_rad: force_n,
                    ..CommandPacket::default()
                },
                CMD_TIMEOUT,
            )
        }
        _ => Err(format!("Unsupported bimanual sub-skill: {skill}")),
    }
}

fn resolve_goal_xy(world: &Value, args: &Value) -> Option<[f64; 2]> {
    for k in ["target_xyz", "xyz"] {
        if let Some(arr) = args.get(k).and_then(|v| v.as_array()) {
            if arr.len() >= 2 {
                return Some([arr[0].as_f64()?, arr[1].as_f64()?]);
            }
        }
    }
    let target_lbl = args
        .get("target_label")
        .or_else(|| args.get("base_label"))
        .or_else(|| args.get("receptacle_label"))
        .or_else(|| args.get("label"))
        .and_then(|v| v.as_str())?;
    for obj in world.get("objects")?.as_array()? {
        if obj.get("label").and_then(|v| v.as_str()) == Some(target_lbl) {
            if let Some(pos) = obj.get("pos_world").and_then(|v| v.as_array()) {
                if pos.len() >= 2 {
                    return Some([pos[0].as_f64()?, pos[1].as_f64()?]);
                }
            }
        }
    }
    None
}

fn cluster_dist_xy(cl: &Value, p: [f32; 3]) -> Option<f64> {
    let arr = cl.get("centroid")?.as_array()?;
    Some((arr.first()?.as_f64()? - p[0] as f64).hypot(arr.get(1)?.as_f64()? - p[1] as f64))
}

fn req_str<'a>(args: &'a Value, k: &str) -> Result<&'a str, String> {
    args.get(k)
        .and_then(|v| v.as_str())
        .ok_or_else(|| format!("Missing required string argument `{k}`"))
}

pub fn req_vec3(args: &Value, k: &str) -> Result<[f32; 3], String> {
    opt_vec3(args, k).ok_or_else(|| format!("Missing or invalid 3D vector `{k}`"))
}

pub fn opt_vec3(args: &Value, k: &str) -> Option<[f32; 3]> {
    let arr = args.get(k)?.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    Some([
        arr[0].as_f64()? as f32,
        arr[1].as_f64()? as f32,
        arr[2].as_f64()? as f32,
    ])
}
