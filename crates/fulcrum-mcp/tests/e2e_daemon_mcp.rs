//! End-to-end cross-process Rust integration tests driving compiled `fulcrum_daemon` +
//! `fulcrum_mcp` binaries over zero-copy POSIX SHM and stdio JSON-RPC (zero Python).

use fulcrum_shm::ShmBus;
use fulcrum_types::{VisibilityState, class_hash};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn daemon_binary() -> PathBuf {
    let mcp_exe = PathBuf::from(env!("CARGO_BIN_EXE_fulcrum_mcp"));
    if let Some(dir) = mcp_exe.parent() {
        let cand = dir.join("fulcrum_daemon");
        if cand.is_file() {
            return cand;
        }
        if let Some(parent) = dir.parent() {
            let cand2 = parent.join("fulcrum_daemon");
            if cand2.is_file() {
                return cand2;
            }
        }
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    for profile in ["release", "debug"] {
        let cand = root.join("target").join(profile).join("fulcrum_daemon");
        if cand.is_file() {
            return cand;
        }
    }
    panic!("Missing fulcrum_daemon binary; run `cargo build --release --workspace` first");
}

fn spawn_daemon(scene: &str, perception: &str, shm_path: &Path, xml_path: &Path) -> ChildGuard {
    // Each test owns its episode log and skill memory (never the user's ~/.fulcrum).
    let dir = shm_path.parent().expect("test dir");
    let bin = daemon_binary();
    let mut child = Command::new(bin)
        .args([
            "--trace-log",
            &dir.join("trace.jsonl").to_string_lossy(),
            "--skill-memory",
            &dir.join("skills.json").to_string_lossy(),
            "--scene",
            scene,
            "--perception",
            perception,
            "--shm-path",
            &shm_path.to_string_lossy(),
            "--export-xml",
            &xml_path.to_string_lossy(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn fulcrum_daemon");

    let stdout = child.stdout.take().expect("daemon stdout");
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        line.clear();
        if let Ok(n) = reader.read_line(&mut line) {
            if n > 0 && line.contains("fulcrum-daemon ready") {
                break;
            }
        }
        if Instant::now() >= deadline {
            panic!("Timed out waiting for fulcrum_daemon ({scene}/{perception})");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    ChildGuard(child)
}

struct McpProc {
    _guard: ChildGuard,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl McpProc {
    fn spawn(shm_path: &Path, xml_path: Option<&Path>, bimanual: Option<(&Path, &Path)>) -> Self {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_fulcrum_mcp"));
        cmd.args(["--shm-path", &shm_path.to_string_lossy()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(xml) = xml_path {
            cmd.env("FULCRUM_SCENE_XML", xml);
        }
        if let Some(dir) = shm_path.parent() {
            cmd.env("FULCRUM_TRACE_LOG", dir.join("trace.jsonl"));
        }
        if let Some((l, r)) = bimanual {
            cmd.env("FULCRUM_LEFT_SHM", l).env("FULCRUM_RIGHT_SHM", r);
        }
        let mut child = cmd.spawn().expect("spawn fulcrum_mcp");
        let stdin = child.stdin.take().expect("mcp stdin");
        let stdout = BufReader::new(child.stdout.take().expect("mcp stdout"));
        let mut proc = Self {
            _guard: ChildGuard(child),
            stdin,
            stdout,
            next_id: 1,
        };
        // Complete MCP startup handshake so process spawn/exec does not skew tool latencies.
        let _ = proc.rpc("initialize", json!({}));
        proc
    }

    fn rpc(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        let req = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        writeln!(self.stdin, "{req}").expect("write rpc");
        self.stdin.flush().expect("flush rpc");
        let mut line = String::new();
        self.stdout.read_line(&mut line).expect("read rpc response");
        serde_json::from_str(&line).expect("parse rpc json")
    }

    fn call_tool(&mut self, name: &str, args: Value) -> Value {
        let resp = self.rpc("tools/call", json!({"name": name, "arguments": args}));
        assert!(resp.get("result").is_some(), "MCP `{name}` error: {resp}");
        resp
    }

    fn call_tool_json(&mut self, name: &str, args: Value) -> Value {
        let resp = self.call_tool(name, args);
        let txt = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("text content");
        serde_json::from_str(txt).expect("parse tool json")
    }
}

fn decode_base64(input: &str) -> Vec<u8> {
    let val = |b: u8| -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some((b - b'A') as u32),
            b'a'..=b'z' => Some((b - b'a' + 26) as u32),
            b'0'..=b'9' => Some((b - b'0' + 52) as u32),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    for chunk in bytes.chunks(4) {
        if chunk.len() < 4 {
            break;
        }
        let a = val(chunk[0]).unwrap();
        let b = val(chunk[1]).unwrap();
        out.push(((a << 2) | (b >> 4)) as u8);
        if chunk[2] != b'=' {
            let c = val(chunk[2]).unwrap();
            out.push((((b & 0xf) << 4) | (c >> 2)) as u8);
            if chunk[3] != b'=' {
                let d = val(chunk[3]).unwrap();
                out.push((((c & 0x3) << 6) | d) as u8);
            }
        }
    }
    out
}

fn temp_paths(tag: &str) -> (PathBuf, PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("fulcrum_e2e_{tag}_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    (dir.clone(), dir.join("bus.shm"), dir.join("scene.xml"))
}

#[test]
fn shm_latency_and_mcp_stack_and_trace() {
    let (dir, shm, xml) = temp_paths("stack");
    let _daemon = spawn_daemon("stack", "oracle", &shm, &xml);
    let bus = ShmBus::attach(&shm).expect("attach shm");

    let t0 = Instant::now();
    for _ in 0..500 {
        let _ = bus.read_telemetry();
        let _ = bus.read_objects();
    }
    let avg_us = t0.elapsed().as_secs_f64() * 1e6 / 500.0;
    assert!(
        avg_us < 200.0,
        "expected sub-200us SHM read, got {avg_us:.2}us"
    );

    let mut mcp = McpProc::spawn(&shm, Some(&xml), None);
    let init = mcp.rpc("initialize", json!({}));
    assert_eq!(init["result"]["serverInfo"]["name"], "fulcrum-mcp");

    let list = mcp.rpc("tools/list", json!({}));
    let names: Vec<&str> = list["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    for req in [
        "observe_world",
        "capture_view",
        "pick",
        "place",
        "stack",
        "flip",
        "emergency_stop",
        "get_trace",
    ] {
        assert!(names.contains(&req), "missing tool {req}");
    }

    let rec = mcp.call_tool_json(
        "stack",
        json!({"top_label": "top_cube", "base_label": "base_block"}),
    );
    assert_eq!(rec["ok"], true, "stack failed: {rec}");
    assert_eq!(rec["fault"]["kind"], "None");

    let objs = bus.read_objects();
    let mut top_z = 0.0f32;
    let mut base_z = 0.0f32;
    for s in &objs.slots[..objs.count as usize] {
        if s.label_str() == "top_cube" {
            top_z = s.pos_world[2];
        } else if s.label_str() == "base_block" {
            base_z = s.pos_world[2];
        }
    }
    assert!(
        top_z > base_z + 0.03,
        "expected top_cube elevated: top={top_z}, base={base_z}"
    );

    let tr = &mcp.call_tool_json("get_trace", json!({"limit": 1}))["traces"][0];
    assert_eq!(tr["ok"], true);
    assert_eq!(tr["dof"], 7);
    assert!(tr["tick_count"].as_u64().unwrap() > 50);
    assert!(tr["tick_avg_us"].as_u64().unwrap() < 1000);
    assert!(tr["ccd_checks"].as_u64().unwrap() > 0);
    drop(mcp);
    drop(_daemon);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn mcp_flip_180_and_blocker_refusal_auto_clear() {
    let (dir_f, shm_f, xml_f) = temp_paths("flip");
    let _df = spawn_daemon("flip", "oracle", &shm_f, &xml_f);
    let mut mcp_f = McpProc::spawn(&shm_f, Some(&xml_f), None);
    let rec_f = mcp_f.call_tool_json(
        "flip",
        json!({"label": "brick_a", "axis": [1.0, 0.0, 0.0], "angle_rad": std::f64::consts::PI}),
    );
    assert_eq!(rec_f["ok"], true, "flip failed: {rec_f}");
    let world_f = mcp_f.call_tool_json("observe_world", json!({}));
    let brick = world_f["objects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["label"] == "brick_a")
        .unwrap();
    assert!(brick["top_normal_world"][2].as_f64().unwrap() < -0.5);
    drop(mcp_f);
    drop(_df);
    let _ = std::fs::remove_dir_all(dir_f);

    let (dir_b, shm_b, xml_b) = temp_paths("blocker");
    let _db = spawn_daemon("blocker", "oracle", &shm_b, &xml_b);
    let mut mcp_b = McpProc::spawn(&shm_b, Some(&xml_b), None);
    let strict = mcp_b.call_tool_json(
        "pick",
        json!({"label": "target_cube", "allow_auto_clear": false}),
    );
    assert_eq!(strict["ok"], false);
    assert_eq!(strict["fault"]["kind"], "BlockedBy");
    assert_eq!(
        strict["fault"]["blocker"]["class_hash"],
        format!("0x{:x}", class_hash("tall_blocker"))
    );

    let cleared = mcp_b.call_tool_json(
        "pick",
        json!({"label": "target_cube", "allow_auto_clear": true}),
    );
    assert_eq!(cleared["ok"], true, "auto clear failed: {cleared}");
    assert_eq!(cleared["auto_cleared_blocker"], true);
    drop(mcp_b);
    drop(_db);
    let _ = std::fs::remove_dir_all(dir_b);
}

#[test]
fn open_world_native_capture_view_tag_push_pull_pour_and_rotated_pick() {
    let (dir, shm, xml) = temp_paths("benchmark");
    let _daemon = spawn_daemon("benchmark", "oracle", &shm, &xml);
    let bus = ShmBus::attach(&shm).expect("attach");
    let mut mcp = McpProc::spawn(&shm, Some(&xml), None);

    let world0 = mcp.call_tool_json("observe_world", json!({}));
    assert_eq!(world0["objects"].as_array().unwrap().len(), 0);
    let clusters = world0["clusters"].as_array().unwrap().clone();
    assert_eq!(
        clusters.len(),
        5,
        "expected 5 unlabeled clusters: {clusters:?}"
    );

    for cam in ["overhead_cam", "wrist_cam"] {
        let resp = mcp.call_tool("capture_view", json!({"camera": cam}));
        let blocks = resp["result"]["content"].as_array().unwrap();
        assert_eq!(blocks[0]["type"], "image");
        assert_eq!(blocks[0]["mimeType"], "image/png");
        let png = decode_base64(blocks[0]["data"].as_str().unwrap());
        assert!(
            png.starts_with(b"\x89PNG\r\n\x1a\n") && png.len() > 10_000,
            "invalid PNG len={}",
            png.len()
        );
        let meta: Value = serde_json::from_str(blocks[1]["text"].as_str().unwrap()).unwrap();
        assert_eq!(meta["camera"], cam);
        if cam == "overhead_cam" {
            let proj_count = meta["clusters"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|c| !c["pixel_uv"].is_null())
                .count();
            assert!(
                proj_count >= 4,
                "expected >=4 projected SoM clusters, got {meta}"
            );
        }
    }

    let he = |c: &Value| -> [f64; 3] {
        let a = c["half_extents"].as_array().unwrap();
        [
            a[0].as_f64().unwrap(),
            a[1].as_f64().unwrap(),
            a[2].as_f64().unwrap(),
        ]
    };
    let bowl = clusters
        .iter()
        .find(|c| {
            let h = he(c);
            h[0].max(h[1]) > 0.072
        })
        .unwrap();
    let crate_cl = clusters
        .iter()
        .find(|c| {
            let h = he(c);
            c["cluster_id"] != bowl["cluster_id"] && h[0].min(h[1]) > 0.045
        })
        .unwrap();
    let pitcher = clusters
        .iter()
        .find(|c| {
            let h = he(c);
            h[2] > 0.030 && h[0].max(h[1]) < 0.040
        })
        .unwrap();
    let bar = clusters
        .iter()
        .find(|c| {
            let h = he(c);
            h[0].max(h[1]) > 0.045 && h[0].min(h[1]) < 0.025
        })
        .unwrap();
    let handle = clusters
        .iter()
        .find(|c| (he(c)[2] - 0.014).abs() < 0.004)
        .unwrap();

    for (cid, lbl, is_cont, has_liq) in [
        (
            crate_cl["cluster_id"].as_u64().unwrap(),
            "heavy_box",
            false,
            false,
        ),
        (bar["cluster_id"].as_u64().unwrap(), "red_bar", false, false),
        (
            handle["cluster_id"].as_u64().unwrap(),
            "cabinet_handle",
            false,
            false,
        ),
        (
            pitcher["cluster_id"].as_u64().unwrap(),
            "water_pitcher",
            true,
            true,
        ),
        (
            bowl["cluster_id"].as_u64().unwrap(),
            "catch_bowl",
            true,
            false,
        ),
    ] {
        let t = mcp.call_tool_json(
            "tag_object",
            json!({
                "cluster_id": cid, "label": lbl, "material": "wood",
                "is_container": is_cont, "has_liquid": has_liq
            }),
        );
        assert_eq!(t["ok"], true, "tag failed for {lbl}: {t}");
    }

    let c0 = crate_cl["centroid"].as_array().unwrap();
    let c0x = c0[0].as_f64().unwrap();
    let c0y = c0[1].as_f64().unwrap();
    let c0z = c0[2].as_f64().unwrap();
    let push_rec = mcp.call_tool_json(
        "push",
        json!({"label": "heavy_box", "target_xyz": [c0x, c0y - 0.08, c0z]}),
    );
    assert_eq!(push_rec["ok"], true, "push failed: {push_rec}");

    let h0 = handle["centroid"].as_array().unwrap();
    let pull_rec = mcp.call_tool_json(
        "pull_articulated",
        json!({"handle_label": "cabinet_handle", "pull_axis_hint": [0.0, -1.0, 0.0], "distance_m": 0.11}),
    );
    assert_eq!(pull_rec["ok"], true, "pull failed: {pull_rec}");
    let after_pull = mcp.call_tool_json("observe_world", json!({}));
    let h_after = after_pull["objects"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["label"] == "cabinet_handle")
        .unwrap();
    let hdx = h_after["pos_world"][0].as_f64().unwrap() - h0[0].as_f64().unwrap();
    let hdy = h_after["pos_world"][1].as_f64().unwrap() - h0[1].as_f64().unwrap();
    assert!(hdx.hypot(hdy) >= 0.05);

    assert_eq!(
        mcp.call_tool_json(
            "pour",
            json!({"source_label": "water_pitcher", "target_label": "catch_bowl"})
        )["ok"],
        true
    );
    let p0 = &pitcher["centroid"];
    assert_eq!(mcp.call_tool_json("place", json!({"xyz": p0}))["ok"], true);

    let pick_bar = mcp.call_tool_json("pick", json!({"label": "red_bar"}));
    assert_eq!(pick_bar["ok"], true, "rotated bar pick failed: {pick_bar}");
    let objs = bus.read_objects();
    let bar_slot = objs.slots[..objs.count as usize]
        .iter()
        .find(|s| s.label_str() == "red_bar")
        .unwrap();
    assert_eq!(bar_slot.visibility, VisibilityState::HeldByGripper as u8);
    assert!(bar_slot.pos_world[2] > 0.065);

    drop(mcp);
    drop(_daemon);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn pure_rgbd_daemon_carry_dry_run_and_press_and_bimanual() {
    let (dir, shm, xml) = temp_paths("rgbd");
    let _daemon = spawn_daemon("benchmark", "rgbd", &shm, &xml);
    let mut mcp = McpProc::spawn(&shm, Some(&xml), None);

    let world0 = mcp.call_tool_json("observe_world", json!({}));
    assert_eq!(world0["objects"].as_array().unwrap().len(), 0);
    let clusters = world0["clusters"].as_array().unwrap();
    assert!(clusters.len() >= 3);

    let bar_cl = clusters
        .iter()
        .find(|c| {
            let h = c["half_extents"].as_array().unwrap();
            let hx = h[0].as_f64().unwrap();
            let hy = h[1].as_f64().unwrap();
            let cy = c["centroid"][1].as_f64().unwrap();
            hx.max(hy) > 0.035 && hx.min(hy) < 0.032 && cy.abs() < 0.12
        })
        .unwrap();
    assert_eq!(
        mcp.call_tool_json(
            "tag_object",
            json!({"cluster_id": bar_cl["cluster_id"], "label": "depth_bar"})
        )["ok"],
        true
    );

    let bad = mcp.call_tool_json(
        "carry",
        json!({"label": "depth_bar", "target_xyz": [1.85, 0.0, 0.05]}),
    );
    assert_eq!(bad["ok"], false);
    assert_eq!(bad["fault"]["kind"], "UnreachablePose");
    let tr_bad =
        &mcp.call_tool_json("get_trace", json!({"cmd_id": bad["cmd_id"], "limit": 1}))["traces"][0];
    assert_eq!(tr_bad["tick_count"], 0);

    let c0 = bar_cl["centroid"].as_array().unwrap();
    let goal = [
        c0[0].as_f64().unwrap() - 0.05,
        c0[1].as_f64().unwrap() + 0.03,
        c0[2].as_f64().unwrap(),
    ];
    assert_eq!(
        mcp.call_tool_json("carry", json!({"label": "depth_bar", "target_xyz": goal}))["ok"],
        true
    );
    assert_eq!(
        mcp.call_tool_json("press", json!({"label": "depth_bar", "force_n": 4.5}))["ok"],
        true
    );
    drop(mcp);
    drop(_daemon);
    let _ = std::fs::remove_dir_all(dir);

    // Dual-daemon bimanual corridor conflict refusal + parallel execution.
    let (dl, shml, xmll) = temp_paths("bim_l");
    let (dr, shmr, xmlr) = temp_paths("bim_r");
    let _dl = spawn_daemon("stack", "oracle", &shml, &xmll);
    let _dr = spawn_daemon("stack", "oracle", &shmr, &xmlr);
    let mut mcp_b = McpProc::spawn(&shml, Some(&xmll), Some((&shml, &shmr)));

    let conflict = mcp_b.call_tool_json(
        "bimanual_parallel",
        json!({
            "left": {"skill": "carry", "args": {"label": "top_cube", "target_xyz": [0.45, 0.02, 0.08]}},
            "right": {"skill": "carry", "args": {"label": "top_cube", "target_xyz": [0.45, 0.05, 0.08]}},
        }),
    );
    assert_eq!(conflict["ok"], false);
    assert_eq!(conflict["fault"]["kind"], "SweptCollision");

    let ok = mcp_b.call_tool_json(
        "bimanual_parallel",
        json!({
            "left": {"skill": "carry", "args": {"label": "top_cube", "target_xyz": [0.42, 0.22, 0.08]}},
            "right": {"skill": "carry", "args": {"label": "top_cube", "target_xyz": [0.42, -0.22, 0.08]}},
        }),
    );
    assert_eq!(ok["ok"], true, "bimanual_parallel failed: {ok}");

    drop(mcp_b);
    drop(_dl);
    drop(_dr);
    let _ = std::fs::remove_dir_all(dl);
    let _ = std::fs::remove_dir_all(dr);
}

fn wait_job(mcp: &mut McpProc, job_id: u64, timeout: Duration) -> Value {
    let deadline = Instant::now() + timeout;
    loop {
        let st = mcp.call_tool_json("status", json!({ "job_id": job_id }));
        if matches!(
            st["state"].as_str(),
            Some("succeeded" | "failed" | "cancelled")
        ) {
            return st;
        }
        assert!(
            Instant::now() < deadline,
            "job {job_id} did not finish: {st}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn async_submit_observe_while_moving_reconcile_and_cancel() {
    let (dir, shm, xml) = temp_paths("async");
    let _daemon = spawn_daemon("stack", "oracle", &shm, &xml);
    let mut mcp = McpProc::spawn(&shm, Some(&xml), None);

    // 1. Submit returns at once; the VLM keeps observing while the arm moves; cancel stops the
    //    motion in flight.
    let carry = json!({"skill": "carry", "args": {"label": "top_cube", "target_xyz": [0.40, -0.25, 0.024]}});
    let t0 = Instant::now();
    let job1 = mcp.call_tool_json("submit", carry)["job_id"]
        .as_u64()
        .expect("job_id");
    assert!(
        t0.elapsed() < Duration::from_millis(500),
        "submit blocked: {:?}",
        t0.elapsed()
    );
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let st = mcp.call_tool_json("status", json!({ "job_id": job1 }));
        let world = mcp.call_tool_json("observe_world", json!({}));
        assert!(
            world["objects"].as_array().is_some(),
            "observe_world must work mid-motion"
        );
        if !st["active_cmd_id"].is_null() {
            break;
        }
        assert!(Instant::now() < deadline, "carry never started: {st}");
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(Duration::from_millis(150));
    let t_cancel = Instant::now();
    mcp.call_tool_json("cancel", json!({ "job_id": job1 }));
    let cancelled = wait_job(&mut mcp, job1, Duration::from_secs(10));
    assert!(
        t_cancel.elapsed() < Duration::from_secs(2),
        "cancel too slow: {:?}",
        t_cancel.elapsed()
    );
    assert_eq!(cancelled["state"], "cancelled", "{cancelled}");
    assert_eq!(cancelled["steps_executed"][0]["fault"]["kind"], "Cancelled");

    // 2. Emergency stop halts the running job AND everything queued behind it.
    let carry = json!({"skill": "carry", "args": {"label": "top_cube", "target_xyz": [0.40, -0.25, 0.024]}});
    let running = mcp.call_tool_json("submit", carry.clone())["job_id"]
        .as_u64()
        .unwrap();
    let queued = mcp.call_tool_json("submit", carry)["job_id"]
        .as_u64()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while mcp.call_tool_json("status", json!({ "job_id": running }))["active_cmd_id"].is_null() {
        assert!(Instant::now() < deadline, "carry never started");
        std::thread::sleep(Duration::from_millis(10));
    }
    mcp.call_tool_json("emergency_stop", json!({}));
    for job in [running, queued] {
        let st = wait_job(&mut mcp, job, Duration::from_secs(10));
        assert_eq!(
            st["state"], "cancelled",
            "job {job} kept going after e-stop: {st}"
        );
    }
    let mode_after = mcp.call_tool_json("observe_world", json!({}))["telemetry"]["mode"].clone();
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(
        mcp.call_tool_json("status", json!({}))["jobs"][0]["active_cmd_id"],
        Value::Null
    );
    assert_eq!(
        mcp.call_tool_json("observe_world", json!({}))["telemetry"]["mode"],
        mode_after
    );

    // 3. After a cancel/e-stop the arm accepts new work; a duplicated step whose goal already holds is
    //    reconciled away instead of re-executed.
    let stack =
        json!({"skill": "stack", "args": {"top_label": "top_cube", "base_label": "base_block"}});
    let job2 = mcp.call_tool_json("submit", json!({ "steps": [stack.clone(), stack] }))["job_id"]
        .as_u64()
        .unwrap();
    let done = wait_job(&mut mcp, job2, Duration::from_secs(120));
    assert_eq!(done["state"], "succeeded", "{done}");
    let steps = done["steps_executed"].as_array().unwrap();
    assert_eq!(steps[0]["ok"], true);
    assert_eq!(
        steps[1]["skipped"], true,
        "second stack must be reconciled away: {}",
        steps[1]
    );

    // 4. Unstacking: the top block is grasped clear of the block beneath it.
    let unstack = mcp.call_tool_json(
        "carry",
        json!({"label": "top_cube", "target_xyz": [0.40, -0.20, 0.024]}),
    );
    assert_eq!(unstack["ok"], true, "pick-from-stack failed: {unstack}");

    drop(mcp);
    drop(_daemon);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn skill_memory_survives_restart_and_episode_report_ranks_failures() {
    let (dir, shm, xml) = temp_paths("persist");
    let top_hash = format!("0x{:x}", class_hash("top_cube"));
    {
        let _daemon = spawn_daemon("stack", "oracle", &shm, &xml);
        let mut mcp = McpProc::spawn(&shm, Some(&xml), None);
        let rec = mcp.call_tool_json(
            "stack",
            json!({"top_label": "top_cube", "base_label": "base_block"}),
        );
        assert_eq!(rec["ok"], true, "stack failed: {rec}");
        let bad = mcp.call_tool_json("pick", json!({"label": "ghost_object"}));
        assert_eq!(bad["ok"], false);

        let resp = mcp.call_tool("get_harness_report", json!({}));
        let md = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("markdown");
        assert!(md.contains("| stack | 1 | 100 |"), "{md}");
        assert!(md.contains("pick → InvalidTarget"), "{md}");
    }

    // Learned grasp priors were written to disk and come back after a daemon restart.
    let saved: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(dir.join("skills.json")).unwrap()).unwrap();
    assert!(
        saved
            .iter()
            .any(|e| e["successes"].as_u64().unwrap_or(0) >= 1),
        "{saved:?}"
    );
    let _daemon = spawn_daemon("stack", "oracle", &shm, &xml);
    let mut mcp = McpProc::spawn(&shm, Some(&xml), None);
    let world = mcp.call_tool_json("observe_world", json!({}));
    let restored = world["skills"]
        .as_array()
        .unwrap()
        .iter()
        .any(|s| s["class_hash"] == top_hash && s["successes"].as_u64() >= Some(1));
    assert!(restored, "skill memory not restored: {}", world["skills"]);

    // The same report is available offline to a coding agent.
    let out = Command::new(daemon_binary())
        .args([
            "--report",
            "--trace-log",
            &dir.join("trace.jsonl").to_string_lossy(),
        ])
        .output()
        .expect("run --report");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && text.contains("## Failure clusters"),
        "{text}"
    );

    drop(mcp);
    drop(_daemon);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn e2e_wrist_inspection_and_long_horizon_plan_ledger() {
    let dir = std::env::temp_dir().join(format!("fulcrum_e2e_ledger_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let shm = dir.join("bus.shm");
    let xml = dir.join("scene.xml");

    let _daemon = spawn_daemon("stack", "oracle", &shm, &xml);
    let mut mcp = McpProc::spawn(&shm, Some(&xml), None);

    let initial_world = mcp.call_tool_json("observe_world", json!({}));
    assert!(initial_world["workspace_blockers"].is_array());
    assert!(initial_world["stored_relations"].is_array());

    // 1. Register a persistent multi-step semantic `<plan>`.
    let steps = json!([
        {"description": "Inspect top_cube closely with wrist_cam", "skill": "inspect_wrist", "args": {"label": "top_cube", "standoff_m": 0.24}},
        {"description": "Stack top_cube on base_block", "skill": "stack", "args": {"top_label": "top_cube", "base_label": "base_block"}},
        {"description": "Verify idempotent stack is skipped when already ON", "skill": "stack", "args": {"top_label": "top_cube", "base_label": "base_block"}}
    ]);
    let plan0 = mcp.call_tool_json(
        "set_plan",
        json!({"goal": "Inspect and stack tabletop cubes", "steps": steps}),
    );
    assert_eq!(plan0["total_steps"], 3);
    assert_eq!(plan0["completed_count"], 0);
    assert_eq!(plan0["next_pending_step"]["step_index"], 0);

    // 2. Call `inspect_wrist` standalone and verify BOTH SoM PNG image + structured readout.
    let insp_resp = mcp.call_tool(
        "inspect_wrist",
        json!({"label": "top_cube", "standoff_m": 0.24}),
    );
    let content = insp_resp["result"]["content"].as_array().unwrap();
    assert_eq!(content.len(), 2, "inspect_wrist must return PNG + JSON");
    assert_eq!(content[0]["type"], "image");
    assert_eq!(content[0]["mimeType"], "image/png");
    let insp_json: Value = serde_json::from_str(content[1]["text"].as_str().unwrap()).unwrap();
    assert_eq!(insp_json["ok"], true, "inspect_wrist failed: {insp_json}");
    assert_eq!(insp_json["view"]["camera"], "wrist_cam");

    // 3. Execute multi-step plan and verify step ledger updates + idempotent skip on step 2.
    let exec_res = mcp.call_tool_json("execute_plan", json!({"steps": steps}));
    assert_eq!(exec_res["ok"], true, "execute_plan failed: {exec_res}");
    assert_eq!(exec_res["steps_executed"][2]["skipped"], true);

    let after_world = mcp.call_tool_json("observe_world", json!({}));
    assert_eq!(
        after_world["plan"]["all_done"], true,
        "plan={}",
        after_world["plan"]
    );
    assert_eq!(after_world["plan"]["completed_count"], 3);
    assert!(
        after_world["stored_relations"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["subject"] == "top_cube"
                && r["relation"] == "ON"
                && r["target"] == "base_block"),
        "expected persisted ON relation in stored_relations: {}",
        after_world["stored_relations"]
    );

    drop(mcp);
    drop(_daemon);
    let _ = std::fs::remove_dir_all(dir);
}
