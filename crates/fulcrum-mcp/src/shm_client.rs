//! Zero-copy POSIX shared-memory client for Fulcrum's native Rust MCP server.

use crate::ledger::WorldLedger;
use fulcrum_mujoco::{RenderedCameraFrame, SceneViewer};
use fulcrum_shm::ShmBus;
use fulcrum_types::{
    CommandOp, CommandPacket, CommandReceipt, FaultKind, ObjectKey, ObjectSlot, SafetyFault,
    TRACE_RING_CAPACITY, TraceSummaryJson, UnlabeledCluster, VisibilityState, class_hash,
};
use serde_json::{Value, json};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Attaches lazily to `ShmBus` and transparently re-attaches when `fulcrum_daemon` restarts.
pub struct LazyShmSession {
    path: PathBuf,
    bus: Option<ShmBus>,
    inode: Option<u64>,
    last_delta_seq: u64,
    viewer: Option<(PathBuf, SceneViewer)>,
    pub ledger: Arc<Mutex<WorldLedger>>,
}

impl LazyShmSession {
    pub fn new<P: AsRef<Path>>(path: P) -> Self {
        Self {
            path: path.as_ref().to_path_buf(),
            bus: None,
            inode: None,
            last_delta_seq: 0,
            viewer: None,
            ledger: Arc::new(Mutex::new(WorldLedger::default())),
        }
    }

    pub fn render_camera_view(
        &mut self,
        xml_path: &Path,
        camera: &str,
        width: usize,
        height: usize,
    ) -> Result<(RenderedCameraFrame, Vec<ObjectSlot>, Vec<UnlabeledCluster>), String> {
        let (telem, obj_snap, cluster_snap) = {
            let bus = self.bus()?;
            (
                bus.read_telemetry(),
                bus.read_objects(),
                bus.read_clusters(),
            )
        };
        let n_obj = (obj_snap.count as usize).min(obj_snap.slots.len());
        let objects: Vec<ObjectSlot> = obj_snap.slots[..n_obj]
            .iter()
            .copied()
            .filter(|s| s.visibility != VisibilityState::Empty as u8)
            .collect();
        let n_cl = (cluster_snap.count as usize).min(cluster_snap.clusters.len());
        let clusters: Vec<UnlabeledCluster> = cluster_snap.clusters[..n_cl].to_vec();

        let reload = self
            .viewer
            .as_ref()
            .map(|(p, _)| p != xml_path)
            .unwrap_or(true);
        if reload {
            let v = SceneViewer::open(xml_path)?;
            self.viewer = Some((xml_path.to_path_buf(), v));
        }
        let (_, viewer) = self.viewer.as_mut().expect("viewer initialized");
        let frame = viewer.sync_and_render(camera, width, height, &telem, &objects, &clusters)?;
        Ok((frame, objects, clusters))
    }

    pub fn bus(&mut self) -> Result<&ShmBus, String> {
        let meta = std::fs::metadata(&self.path).map_err(|_| {
            self.bus = None;
            self.inode = None;
            format!(
                "Fulcrum daemon is not running (missing {}). Start `fulcrum_daemon --shm-path {}` first.",
                self.path.display(),
                self.path.display()
            )
        })?;
        let cur_ino = meta.ino();
        if self.bus.is_none() || self.inode != Some(cur_ino) {
            self.bus = None;
            let attached = ShmBus::attach(&self.path).map_err(|e| {
                format!(
                    "Failed to attach to Fulcrum SHM at {}: {e}",
                    self.path.display()
                )
            })?;
            self.ledger
                .lock()
                .expect("ledger lock")
                .enter_scene(cur_ino);
            self.bus = Some(attached);
            self.inode = Some(cur_ino);
        }
        Ok(self.bus.as_ref().expect("bus attached"))
    }

    pub fn observe_world(&mut self) -> Result<Value, String> {
        let last_seq = self.last_delta_seq;
        let (telem, obj_snap, skill_snap, delta_snap, cluster_snap) = {
            let bus = self.bus()?;
            (
                bus.read_telemetry(),
                bus.read_objects(),
                bus.read_skills(),
                bus.read_deltas(),
                bus.read_clusters(),
            )
        };

        let dof = (telem.dof as usize).min(fulcrum_types::MAX_DOF);
        let q: Vec<f64> = telem.q[..dof]
            .iter()
            .map(|&v| round_n(v as f64, 5))
            .collect();

        let n_obj = (obj_snap.count as usize).min(obj_snap.slots.len());
        let mut objects = Vec::new();
        for slot in &obj_snap.slots[..n_obj] {
            if slot.visibility == VisibilityState::Empty as u8 {
                continue;
            }
            objects.push(slot_to_json(slot));
        }

        let n_cl = (cluster_snap.count as usize).min(cluster_snap.clusters.len());
        let mut clusters = Vec::with_capacity(n_cl);
        for cl in &cluster_snap.clusters[..n_cl] {
            clusters.push(json!({
                "cluster_id": cl.cluster_id,
                "point_count": cl.point_count,
                "centroid": round_vec3(&cl.centroid, 4),
                "half_extents": round_vec3(&cl.half_extents, 4),
                "quat_world": [
                    round_n(cl.quat_world[0] as f64, 5),
                    round_n(cl.quat_world[1] as f64, 5),
                    round_n(cl.quat_world[2] as f64, 5),
                    round_n(cl.quat_world[3] as f64, 5),
                ],
                "tagged_key": {
                    "class_hash": format!("0x{:x}", cl.tagged_key.class_hash),
                    "instance_id": cl.tagged_key.instance_id,
                },
            }));
        }

        let n_sk = (skill_snap.count as usize).min(skill_snap.entries.len());
        let mut skills = Vec::with_capacity(n_sk);
        for sk in &skill_snap.entries[..n_sk] {
            if sk.class_hash == 0 {
                continue;
            }
            skills.push(json!({
                "class_hash": format!("0x{:x}", sk.class_hash),
                "preferred_grasp": sk.preferred_grasp,
                "successes": sk.successes,
                "slips": sk.slips,
                "jams": sk.jams,
            }));
        }

        let mut deltas = Vec::new();
        let cap = delta_snap.events.len() as u64;
        let max_seq = delta_snap.write_seq;
        let start_seq = last_seq.saturating_add(1).max(max_seq.saturating_sub(cap));
        let mut newest = self.last_delta_seq;
        for seq in start_seq..=max_seq {
            if seq == 0 {
                continue;
            }
            let ev = delta_snap.events[((seq - 1) % cap) as usize];
            if ev.seq > last_seq {
                newest = newest.max(ev.seq);
                deltas.push(json!({
                    "seq": ev.seq,
                    "kind": ev.kind,
                    "pos": round_vec3(&ev.pos_world, 4),
                }));
            }
        }
        self.last_delta_seq = newest;

        Ok(json!({
            "telemetry": {
                "timestamp_ns": telem.timestamp_ns,
                "dof": dof,
                "q": q,
                "ee_pos": round_vec3(&telem.ee_pos, 4),
                "jaw_width_m": round_n(telem.jaw_width_m as f64, 4),
                "ext_force_world": round_vec3(&telem.ext_force_world, 2),
                "active_fault": fault_to_json(&telem.active_fault),
            },
            "objects": objects,
            "clusters": clusters,
            "skills": skills,
            "recent_deltas": deltas,
        }))
    }

    /// Blocking call: submit `cmd`, then wait for its receipt.
    pub fn send_command(&mut self, cmd: CommandPacket, timeout: Duration) -> Result<Value, String> {
        let cmd_id = self.submit(cmd)?;
        self.wait_receipt(cmd_id, timeout)
    }

    /// Enqueue `cmd` and return immediately with its bus-wide unique id.
    pub fn submit(&mut self, cmd: CommandPacket) -> Result<u64, String> {
        self.bus()?
            .submit_command(cmd)
            .ok_or_else(|| "SHM command ring full or bus contended".to_string())
    }

    pub fn wait_receipt(&mut self, cmd_id: u64, timeout: Duration) -> Result<Value, String> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Some(rec) = self
                .bus()?
                .find_receipt(cmd_id)
                .map_err(|e| e.to_string())?
            {
                return Ok(receipt_to_json(&rec));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        Err(format!(
            "Timed out waiting for SHM receipt of cmd_id={cmd_id}"
        ))
    }

    /// Non-blocking state of `cmd_id`: `done` (with receipt), `running`, `queued`, or `expired`
    /// (finished long ago; its receipt left the history window).
    pub fn command_status(&mut self, cmd_id: u64) -> Result<Value, String> {
        let bus = self.bus()?;
        if let Some(rec) = bus.find_receipt(cmd_id).map_err(|e| e.to_string())? {
            let mut v = receipt_to_json(&rec);
            v["state"] = json!("done");
            return Ok(v);
        }
        let state = if bus.active_cmd() == cmd_id {
            "running"
        } else if bus.is_cancelled(cmd_id) {
            "cancelling"
        } else if cmd_id > bus.latest_receipt_id().map_err(|e| e.to_string())? {
            "queued"
        } else {
            "expired"
        };
        Ok(json!({ "cmd_id": cmd_id, "state": state }))
    }

    /// Request cancellation; the kernel stops the motion (or skips the queued command) and holds.
    pub fn cancel(&mut self, cmd_id: u64) -> Result<(), String> {
        self.bus()?.request_cancel(cmd_id);
        Ok(())
    }

    /// Cancel every command issued before this one (the running motion aborts within a control
    /// tick, queued ones are skipped), then hold position. Callers must also halt their own job
    /// queues so no new motion is submitted afterwards.
    pub fn emergency_stop(&mut self, timeout: Duration) -> Result<Value, String> {
        let cmd = CommandPacket {
            op: CommandOp::EmergencyStop as u32,
            ..CommandPacket::default()
        };
        let cmd_id = self.submit(cmd)?;
        self.bus()?.cancel_all_before(cmd_id);
        self.wait_receipt(cmd_id, timeout)
    }

    pub fn get_traces(
        &mut self,
        cmd_id: u64,
        limit: usize,
    ) -> Result<Vec<TraceSummaryJson>, String> {
        let snap = self.bus()?.read_traces();
        let cap = TRACE_RING_CAPACITY as u64;
        let mut out = Vec::new();
        let start = snap.write_seq.saturating_sub(cap);
        for seq in (start..snap.write_seq).rev() {
            let tr = &snap.traces[(seq % cap) as usize];
            if tr.cmd_id == 0 {
                continue;
            }
            if cmd_id > 0 && tr.cmd_id != cmd_id {
                continue;
            }
            out.push(TraceSummaryJson::from(tr));
            if out.len() >= limit.max(1) {
                break;
            }
        }
        Ok(out)
    }
}

pub fn make_key(label: &str, instance_id: u32) -> ObjectKey {
    ObjectKey {
        class_hash: class_hash(label),
        instance_id,
        _pad: 0,
    }
}

pub fn material_id(name: &str) -> u32 {
    match name.trim().to_ascii_lowercase().as_str() {
        "plastic" | "rigid_plastic" => 1,
        "wood" => 2,
        "metal" => 3,
        "ceramic" => 4,
        "glass" => 5,
        "soft" => 6,
        _ => 0,
    }
}

pub fn build_tag_cmd(
    cluster_id: u32,
    label: &str,
    instance_id: u32,
    material: &str,
    fragility: f64,
    is_container: bool,
    has_liquid: bool,
) -> CommandPacket {
    let mut raw_label = [0u8; 32];
    let bytes = label.trim().as_bytes();
    let n = bytes.len().min(31);
    raw_label[..n].copy_from_slice(&bytes[..n]);
    CommandPacket {
        op: CommandOp::TagObject as u32,
        grasp_mode: material_id(material),
        primary: make_key(label, instance_id),
        secondary: ObjectKey {
            class_hash: 0,
            instance_id: cluster_id,
            _pad: 0,
        },
        upright_lock: u8::from(has_liquid),
        fragility: (fragility * 255.0).round().clamp(0.0, 255.0) as u8,
        is_container: u8::from(is_container),
        label: raw_label,
        ..CommandPacket::default()
    }
}

fn slot_to_json(s: &ObjectSlot) -> Value {
    json!({
        "label": s.label_str(),
        "track_id": s.track_id,
        "class_hash": format!("0x{:x}", s.key.class_hash),
        "instance_id": s.key.instance_id,
        "pos_world": round_vec3(&s.pos_world, 4),
        "half_extents": round_vec3(&s.half_extents, 4),
        "quat_world": [
            round_n(s.quat_world[0] as f64, 5),
            round_n(s.quat_world[1] as f64, 5),
            round_n(s.quat_world[2] as f64, 5),
            round_n(s.quat_world[3] as f64, 5),
        ],
        "top_normal_world": round_vec3(&s.top_normal_world, 3),
        "visibility": visibility_name(s.visibility),
        "is_container": s.is_container != 0,
        "has_liquid": s.has_liquid != 0,
        "fragility": round_n(s.fragility as f64, 2),
        "confidence": round_n(s.confidence as f64, 2),
    })
}

fn receipt_to_json(rec: &CommandReceipt) -> Value {
    json!({
        "cmd_id": rec.cmd_id,
        "ok": rec.ok != 0,
        "auto_cleared_blocker": rec.auto_cleared_blocker != 0,
        "duration_us": rec.duration_us,
        "peak_force_n": round_n(rec.peak_force_n as f64, 2),
        "min_clearance_m": round_n(rec.min_clearance_m as f64, 4),
        "fault": fault_to_json(&rec.fault),
    })
}

pub fn fault_to_json(f: &SafetyFault) -> Value {
    json!({
        "kind": fault_name(f.kind),
        "link_or_code": f.link_or_code,
        "subject": {
            "class_hash": format!("0x{:x}", f.subject.class_hash),
            "instance_id": f.subject.instance_id,
        },
        "blocker": {
            "class_hash": format!("0x{:x}", f.blocker.class_hash),
            "instance_id": f.blocker.instance_id,
        },
        "metric_a": round_n(f.metric_a as f64, 5),
        "metric_b": round_n(f.metric_b as f64, 5),
        "vec_a": round_vec3(&f.vec_a, 4),
    })
}

fn fault_name(kind: FaultKind) -> &'static str {
    match kind {
        FaultKind::None => "None",
        FaultKind::BlockedBy => "BlockedBy",
        FaultKind::SweptCollision => "SweptCollision",
        FaultKind::TrackingLost => "TrackingLost",
        FaultKind::ForceLimitExceeded => "ForceLimitExceeded",
        FaultKind::SlipDetected => "SlipDetected",
        FaultKind::UnstableStack => "UnstableStack",
        FaultKind::UnreachablePose => "UnreachablePose",
        FaultKind::InvalidTarget => "InvalidTarget",
        FaultKind::GripperEmpty => "GripperEmpty",
        FaultKind::GripperOccupied => "GripperOccupied",
        FaultKind::EmergencyStop => "EmergencyStop",
        FaultKind::MotionStalled => "MotionStalled",
        FaultKind::Cancelled => "Cancelled",
    }
}

fn visibility_name(v: u8) -> &'static str {
    match v {
        0 => "Empty",
        1 => "Visible",
        2 => "Occluded",
        3 => "MovedUnconfirmed",
        4 => "HeldByGripper",
        5 => "TrackingLost",
        _ => "Unknown",
    }
}

fn round_n(v: f64, decimals: i32) -> f64 {
    let scale = 10f64.powi(decimals);
    (v * scale).round() / scale
}

fn round_vec3(v: &[f32; 3], decimals: i32) -> [f64; 3] {
    [
        round_n(v[0] as f64, decimals),
        round_n(v[1] as f64, decimals),
        round_n(v[2] as f64, decimals),
    ]
}
