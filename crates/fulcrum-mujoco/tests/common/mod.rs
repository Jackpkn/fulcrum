//! Shared helpers for simulator-in-the-loop harness tests: drive the kernel exactly as a VLM does
//! over MCP (perceive, tag a discovered cluster, issue skills) and read simulator ground truth.

#[allow(dead_code)]
pub mod disturbed;

use fulcrum_control::{ManipulationKernel, RobotBackend};
use fulcrum_mujoco::MujocoBackend;
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{CommandOp, CommandPacket, ObjectKey};

/// Perceive, then tag the unlabeled cluster nearest `near_xy` as `label` (open-world flow).
pub fn tag_nearest(
    kernel: &mut ManipulationKernel,
    backend: &mut dyn RobotBackend,
    label: &str,
    near_xy: [f64; 2],
) -> ObjectKey {
    let mut scratch = PointCloudSoA::with_capacity(4096);
    backend.perceive_into_memory(&mut kernel.mem, &mut scratch);
    let d = |c: [f32; 3]| (c[0] as f64 - near_xy[0]).hypot(c[1] as f64 - near_xy[1]);
    let cluster = kernel
        .mem
        .clusters
        .iter()
        .filter(|c| c.tagged_key.is_empty())
        .min_by(|a, b| d(a.centroid).total_cmp(&d(b.centroid)))
        .unwrap_or_else(|| panic!("no cluster to tag as {label}"));
    let key = ObjectKey::from_label(label, 1);
    let mut tag = CommandPacket {
        cmd_id: 1,
        op: CommandOp::TagObject as u32,
        primary: key,
        secondary: ObjectKey::new(0, cluster.cluster_id),
        ..Default::default()
    };
    tag.label[..label.len()].copy_from_slice(label.as_bytes());
    let rec = kernel.execute_command(backend, tag, None);
    assert_eq!(rec.ok, 1, "tag {label} failed: {}", rec.fault);
    key
}

/// Simulator ground-truth center of scene object `name` (independent of the harness's belief).
pub fn body_center(mj: &MujocoBackend, name: &str) -> [f32; 3] {
    let body = format!("obj_{name}");
    mj.inspect_scene_bodies()
        .iter()
        .find(|b| b.name_str() == body)
        .unwrap_or_else(|| panic!("{body} missing"))
        .center
}
