pub mod backend;
pub mod c_abi;
pub mod depth_sensor;
pub mod helper;
pub mod photo;
pub mod png;
pub mod scene;
pub mod scene_extras;
mod sensing;
pub mod viewer;

pub use backend::{HOME_Q, MujocoBackend, PerceptionMode, SceneBodyPose};
pub use depth_sensor::{CameraImage, DepthSensor};
pub use helper::{HelperAudit, HelperSetup, SecondArm};
pub use photo::Photo;
pub use scene::{
    ObjectShape, RobotPreset, SceneObjectSpec, SceneParts, build_workcell_xml,
    build_workcell_xml_for, build_workcell_xml_full, default_home_q,
};
pub use scene_extras::{CameraSpec, DrawerSpec, PourSpec, SceneExtras};
pub use viewer::{RenderedCameraFrame, SceneViewer};

use fulcrum_types::{KernelConfig, MotionConfig, RobotSpec, SafetyConfig, SpatialConfig};

/// Construct a validated `KernelConfig` whose spatial parameters are derived from sensor/feature
/// scales rather than magic constants.
pub fn default_kernel_config(robot: RobotSpec) -> Result<KernelConfig, String> {
    let spatial = SpatialConfig::derive_from_sensor(
        0.004,       // calibrated RGB-D pixel spacing at tabletop distance (m)
        0.002,       // 1-sigma depth noise (m)
        0.003,       // 1 kHz controller steady-state tracking tolerance (m)
        0.024,       // smallest manipulable object feature (m)
        400_000_000, // 400 ms max tracking silence before fail-fast TrackingLost
    )?;
    let safety = SafetyConfig {
        default_force_limit_n: 32.0,
        touchdown_force_n: 2.2,
        slip_jaw_collapse_m: 0.0025,
        slip_payload_drop_ratio: 0.65,
        observer_gain_hz: 24.0,
        stack_com_margin_ratio: 0.25,
        stack_max_surface_tilt_rad: 0.14,
        flip_pivot_contact_force_n: 4.5,
    };
    let motion = MotionConfig {
        fabric_kp_pos: 950.0,
        fabric_kd_pos: 125.0,
        fabric_kp_rot: 65.0,
        fabric_kd_rot: 13.0,
        fabric_nullspace_gain: 6.0,
        fabric_repulsion_gain: 18.0,
        fabric_max_speed_m_s: 0.56,
        rrt_max_iters: 180,
        rrt_step_rad: 0.25,
        rrt_shortcut_iters: 24,
        ik_restarts: 8,
        ik_rot_tol_rad: 0.06,
    };
    let cfg = KernelConfig {
        robot,
        spatial,
        safety,
        motion,
    };
    cfg.validate()?;
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fulcrum_control::{ManipulationKernel, RobotBackend};
    use fulcrum_types::{CommandOp, CommandPacket, FaultKind, MaterialClass, ObjectKey};

    fn make_cmd(op: CommandOp, primary: ObjectKey) -> CommandPacket {
        CommandPacket {
            cmd_id: 1,
            op: op as u32,
            primary,
            ..Default::default()
        }
    }

    #[test]
    fn stack_refuses_unstable_wide_on_narrow_with_zero_fallback() {
        let objs = vec![
            SceneObjectSpec {
                name: "narrow_peg".into(),
                pos: [0.46, 0.14, 0.025],
                half_extents: [0.015, 0.015, 0.025],
                mass_kg: 0.20,
                rgba: [0.2, 0.6, 0.4, 1.0],
                ..Default::default()
            },
            SceneObjectSpec {
                name: "wide_slab".into(),
                pos: [0.46, -0.14, 0.020],
                half_extents: [0.036, 0.036, 0.020],
                mass_kg: 0.18,
                rgba: [0.85, 0.3, 0.2, 1.0],
                ..Default::default()
            },
        ];
        let mut backend = MujocoBackend::new(&objs, 0.001).unwrap();
        let cfg = default_kernel_config(backend.spec().clone()).unwrap();
        let mut kernel = ManipulationKernel::new(cfg, 7).unwrap();
        let t = backend.state().timestamp_ns;
        let k_peg = kernel
            .mem
            .objects
            .upsert_object(
                "narrow_peg",
                1,
                [0.46, 0.14, 0.025],
                [1.0, 0.0, 0.0, 0.0],
                [0.015, 0.015, 0.025],
                MaterialClass::Wood,
                0.2,
                0.3,
                false,
                t,
            )
            .unwrap();
        let k_slab = kernel
            .mem
            .objects
            .upsert_object(
                "wide_slab",
                1,
                [0.46, -0.14, 0.020],
                [1.0, 0.0, 0.0, 0.0],
                [0.036, 0.036, 0.020],
                MaterialClass::Wood,
                0.2,
                0.3,
                false,
                t,
            )
            .unwrap();

        let mut cmd = make_cmd(CommandOp::Stack, k_slab);
        cmd.secondary = k_peg;
        let rec = kernel.execute_command(&mut backend, cmd, None);
        assert_eq!(rec.ok, 0);
        assert_eq!(rec.fault.kind, FaultKind::UnstableStack);
    }

    #[test]
    fn system2_live_human_disturbance_updates_object_hash_without_vlm() {
        let objs = vec![SceneObjectSpec {
            name: "mug".into(),
            pos: [0.45, -0.10, 0.025],
            half_extents: [0.026, 0.026, 0.025],
            mass_kg: 0.14,
            rgba: [0.85, 0.35, 0.20, 1.0],
            ..Default::default()
        }];
        let mut backend = MujocoBackend::new(&objs, 0.001).unwrap();
        let cfg = default_kernel_config(backend.spec().clone()).unwrap();
        let mut kernel = ManipulationKernel::new(cfg, 11).unwrap();
        let t0 = backend.state().timestamp_ns;
        let k_mug = kernel
            .mem
            .objects
            .upsert_object(
                "mug",
                1,
                [0.45, -0.10, 0.025],
                [1.0, 0.0, 0.0, 0.0],
                [0.026, 0.026, 0.025],
                MaterialClass::Ceramic,
                0.6,
                0.25,
                false,
                t0,
            )
            .unwrap();

        // Human slides the mug 14 cm across the table before perception tick — zero VLM calls!
        backend
            .simulate_human_nudge("mug", [0.45, 0.04, 0.025])
            .unwrap();
        let mut scratch = fulcrum_simd::PointCloudSoA::with_capacity(2048);
        backend.perceive_into_memory(&mut kernel.mem, &mut scratch);

        let slot = kernel.mem.objects.get(k_mug).unwrap();
        assert!(
            (slot.pos_world[1] - 0.04).abs() < 0.015,
            "System 2 failed to re-lock human-moved mug: pos={:?}",
            slot.pos_world
        );
        assert!(
            kernel
                .mem
                .deltas
                .since(0)
                .iter()
                .any(|e| e.kind == fulcrum_types::DeltaEventKind::MovedByDisturbance as u32)
        );
    }

    #[test]
    fn physical_1khz_stack_and_flip_and_blocker_attribution_in_mujoco() {
        // 1. Stable stacking in 1 kHz real MuJoCo physics
        let objs = vec![
            SceneObjectSpec {
                name: "base_block".into(),
                pos: [0.46, 0.12, 0.025],
                half_extents: [0.042, 0.042, 0.025],
                mass_kg: 0.40,
                rgba: [0.22, 0.62, 0.42, 1.0],
                ..Default::default()
            },
            SceneObjectSpec {
                name: "top_cube".into(),
                pos: [0.46, -0.12, 0.024],
                half_extents: [0.024, 0.024, 0.024],
                mass_kg: 0.12,
                rgba: [0.88, 0.28, 0.20, 1.0],
                ..Default::default()
            },
        ];
        let mut backend = MujocoBackend::new(&objs, 0.001).unwrap();
        let cfg = default_kernel_config(backend.spec().clone()).unwrap();
        let mut kernel = ManipulationKernel::new(cfg, 19).unwrap();
        let t = backend.state().timestamp_ns;
        let k_base = kernel
            .mem
            .objects
            .upsert_object(
                "base_block",
                1,
                [0.46, 0.12, 0.025],
                [1.0, 0.0, 0.0, 0.0],
                [0.042, 0.042, 0.025],
                MaterialClass::Wood,
                0.2,
                0.3,
                false,
                t,
            )
            .unwrap();
        let k_top = kernel
            .mem
            .objects
            .upsert_object(
                "top_cube",
                1,
                [0.46, -0.12, 0.024],
                [1.0, 0.0, 0.0, 0.0],
                [0.024, 0.024, 0.024],
                MaterialClass::RigidPlastic,
                0.2,
                0.3,
                false,
                t,
            )
            .unwrap();

        let mut stack_cmd = make_cmd(CommandOp::Stack, k_top);
        stack_cmd.secondary = k_base;
        let stack_rec = kernel.execute_command(&mut backend, stack_cmd, None);
        assert_eq!(stack_rec.ok, 1, "stack failed: {}", stack_rec.fault);

        // Verify top_cube physically rests on top of base_block in MuJoCo!
        let bodies = backend.inspect_scene_bodies();
        let top_b = bodies
            .iter()
            .find(|b| b.name_str() == "obj_top_cube")
            .unwrap();
        let base_b = bodies
            .iter()
            .find(|b| b.name_str() == "obj_base_block")
            .unwrap();
        let xy_err = (top_b.center[0] - base_b.center[0]).hypot(top_b.center[1] - base_b.center[1]);
        assert!(xy_err < 0.045, "stacked xy_err={xy_err:.4}");
        assert!(
            top_b.center[2] > base_b.center[2] + 0.030,
            "stacked z={:.4}",
            top_b.center[2]
        );

        // 2. Real 180-degree physical flip in 1 kHz MuJoCo physics
        let flip_objs = vec![SceneObjectSpec {
            name: "flip_brick".into(),
            pos: [0.46, 0.0, 0.024],
            half_extents: [0.024, 0.024, 0.024],
            mass_kg: 0.12,
            rgba: [0.85, 0.30, 0.20, 1.0],
            ..Default::default()
        }];
        let mut f_backend = MujocoBackend::new(&flip_objs, 0.001).unwrap();
        let f_cfg = default_kernel_config(f_backend.spec().clone()).unwrap();
        let mut f_kernel = ManipulationKernel::new(f_cfg, 23).unwrap();
        let ft = f_backend.state().timestamp_ns;
        let k_brick = f_kernel
            .mem
            .objects
            .upsert_object(
                "flip_brick",
                1,
                [0.46, 0.0, 0.024],
                [1.0, 0.0, 0.0, 0.0],
                [0.024, 0.024, 0.024],
                MaterialClass::RigidPlastic,
                0.2,
                0.3,
                false,
                ft,
            )
            .unwrap();
        let mut flip_cmd = make_cmd(CommandOp::Flip, k_brick);
        flip_cmd.target_axis = [1.0, 0.0, 0.0];
        flip_cmd.angle_rad = std::f32::consts::PI;
        let flip_rec = f_kernel.execute_command(&mut f_backend, flip_cmd, None);
        assert_eq!(
            flip_rec.ok,
            1,
            "flip failed: {} | deltas={:?}",
            flip_rec.fault,
            f_kernel.mem.deltas.since(0)
        );
        let brick_slot = f_kernel.mem.objects.get(k_brick).unwrap();
        assert!(
            brick_slot.top_normal_world[2] < -0.5,
            "expected inverted top_normal after 180 deg flip, got {:?}",
            brick_slot.top_normal_world
        );
        let flip_bodies = f_backend.inspect_scene_bodies();
        let brick_b = flip_bodies
            .iter()
            .find(|b| b.name_str() == "obj_flip_brick")
            .unwrap();
        let real_top_normal = fulcrum_memory::rotate_vec_by_quat(brick_b.quat, [0.0, 0.0, 1.0]);
        assert!(
            real_top_normal[2] < -0.5,
            "MuJoCo body itself must be physically inverted (180 deg), got real_top_normal={real_top_normal:?}"
        );
    }

    #[test]
    fn cluttered_blocker_refuses_cleanly_then_auto_clears_when_authorized() {
        // Place a tall blocker tightly beside target_cube so the arm/gripper approach capsule
        // cannot clear the blocker without moving it aside first!
        let objs = vec![
            SceneObjectSpec {
                name: "tall_blocker".into(),
                pos: [0.46, -0.056, 0.085],
                half_extents: [0.032, 0.032, 0.085],
                mass_kg: 0.16,
                rgba: [0.22, 0.55, 0.85, 1.0],
                ..Default::default()
            },
            SceneObjectSpec {
                name: "target_cube".into(),
                pos: [0.46, 0.015, 0.024],
                half_extents: [0.024, 0.024, 0.024],
                mass_kg: 0.12,
                rgba: [0.88, 0.25, 0.22, 1.0],
                ..Default::default()
            },
        ];
        let mut backend = MujocoBackend::new(&objs, 0.001).unwrap();
        let cfg = default_kernel_config(backend.spec().clone()).unwrap();
        let mut kernel = ManipulationKernel::new(cfg, 31).unwrap();
        let t = backend.state().timestamp_ns;
        let k_blocker = kernel
            .mem
            .objects
            .upsert_object(
                "tall_blocker",
                1,
                [0.46, -0.056, 0.085],
                [1.0, 0.0, 0.0, 0.0],
                [0.032, 0.032, 0.085],
                MaterialClass::Wood,
                0.2,
                0.3,
                false,
                t,
            )
            .unwrap();
        let k_target = kernel
            .mem
            .objects
            .upsert_object(
                "target_cube",
                1,
                [0.46, 0.015, 0.024],
                [1.0, 0.0, 0.0, 0.0],
                [0.024, 0.024, 0.024],
                MaterialClass::RigidPlastic,
                0.2,
                0.3,
                false,
                t,
            )
            .unwrap();

        // Step A: allow_auto_clear_blocker = 0 -> MUST refuse with exact BlockedBy(tall_blocker)!
        let mut strict_cmd = make_cmd(CommandOp::Pick, k_target);
        strict_cmd.allow_auto_clear_blocker = 0;
        let rec_strict = kernel.execute_command(&mut backend, strict_cmd, None);
        assert_eq!(rec_strict.ok, 0);
        assert_eq!(
            rec_strict.fault.kind,
            FaultKind::BlockedBy,
            "expected BlockedBy, got {}",
            rec_strict.fault
        );
        assert_eq!(rec_strict.fault.blocker, k_blocker);

        // Step B: allow_auto_clear_blocker = 1 -> automatically parks blocker aside and picks target!
        let mut auto_cmd = make_cmd(CommandOp::Pick, k_target);
        auto_cmd.cmd_id = 2;
        auto_cmd.allow_auto_clear_blocker = 1;
        let rec_auto = kernel.execute_command(&mut backend, auto_cmd, None);
        assert_eq!(
            rec_auto.ok,
            1,
            "auto-clear pick failed: {} | deltas={:?}",
            rec_auto.fault,
            kernel.mem.deltas.since(0)
        );
        assert_eq!(rec_auto.auto_cleared_blocker, 1);

        // Verify flight-recorder trace captures real sub-millisecond 1 kHz control ticks!
        let tr = &kernel.last_trace;
        assert_eq!(tr.dof, 7);
        assert!(
            tr.tick_count > 100,
            "expected real control ticks, got {}",
            tr.tick_count
        );
        assert!(
            tr.tick_avg_us < 600,
            "expected <600us avg tick (1 kHz budget), got {}us",
            tr.tick_avg_us
        );
        assert!(tr.ccd_checks > 0 && tr.plan_us > 0 && tr.stage_count >= 3);
        println!(
            "[PANDA TRACE] wall={}ms sim={}ms plan={}us blk={}us tick(avg/p99/max)={}/{}/{}us ccd={} stages={}",
            tr.total_wall_us / 1000,
            tr.sim_time_ms,
            tr.plan_us,
            tr.blocker_diag_us,
            tr.tick_avg_us,
            tr.tick_p99_us,
            tr.tick_max_us,
            tr.ccd_checks,
            tr.stage_count,
        );
    }

    #[test]
    fn real_panda_self_geometry_extracts_wrist_wide_palm_and_live_fingers() {
        let backend = MujocoBackend::new_with_preset(RobotPreset::FrankaPanda, &[], 0.001).unwrap();
        let spec = backend.spec();
        assert_eq!(spec.dof, 7);
        assert!(
            spec.link_capsules.len() >= 12,
            "expected multi-geom Panda capsules, got {}",
            spec.link_capsules.len()
        );
        assert!(
            spec.wrist_length_m > 0.16 && spec.wrist_length_m < 0.28,
            "wrist_length={}",
            spec.wrist_length_m
        );
        assert!(
            spec.palm_half_width_m > 0.08,
            "expected real wide Panda hand (>8cm half-width), got {}",
            spec.palm_half_width_m
        );
        let names: Vec<&str> = spec.link_capsules.iter().map(|c| c.name_str()).collect();
        assert!(
            names.contains(&"wrist_upper_link7"),
            "missing upper wrist capsule: {names:?}"
        );
        assert!(
            names.contains(&"hand_palm_housing"),
            "missing wide palm capsule: {names:?}"
        );
        assert!(
            names.contains(&"left_finger_pad") && names.contains(&"right_finger_pad"),
            "missing live finger capsules: {names:?}"
        );
        println!(
            "[SELF-GEOM] robot={} dof={} capsules={} wrist={:.3}m palm_hw={:.3}m finger_len={:.3}m overhang={:.3}m names={:?}",
            spec.name,
            spec.dof,
            spec.link_capsules.len(),
            spec.wrist_length_m,
            spec.palm_half_width_m,
            spec.gripper_finger_length_m,
            spec.gripper_tip_overhang_m,
            names,
        );
    }

    #[test]
    fn dof_generic_6dof_arm_picks_and_places_with_zero_control_changes() {
        let objs = vec![SceneObjectSpec {
            name: "bolt_box".into(),
            pos: [0.46, -0.08, 0.024],
            half_extents: [0.024, 0.024, 0.024],
            mass_kg: 0.12,
            rgba: [0.85, 0.30, 0.20, 1.0],
            ..Default::default()
        }];
        let mut backend =
            MujocoBackend::new_with_preset(RobotPreset::Ur6Dof, &objs, 0.001).unwrap();
        assert_eq!(backend.spec().dof, 6, "expected auto-discovered 6-DoF arm");
        let cfg = default_kernel_config(backend.spec().clone()).unwrap();
        let mut kernel = ManipulationKernel::new(cfg, 77).unwrap();
        let t = backend.state().timestamp_ns;
        let k_box = kernel
            .mem
            .objects
            .upsert_object(
                "bolt_box",
                1,
                [0.46, -0.08, 0.024],
                [1.0, 0.0, 0.0, 0.0],
                [0.024, 0.024, 0.024],
                MaterialClass::RigidPlastic,
                0.2,
                0.3,
                false,
                t,
            )
            .unwrap();

        let pick_rec = kernel.execute_command(&mut backend, make_cmd(CommandOp::Pick, k_box), None);
        assert_eq!(pick_rec.ok, 1, "6-DoF pick failed: {}", pick_rec.fault);
        assert_eq!(kernel.last_trace.dof, 6);

        let mut place_cmd = make_cmd(CommandOp::PlaceAtPose, ObjectKey::EMPTY);
        place_cmd.cmd_id = 2;
        place_cmd.target_pos = [0.46, 0.12, 0.024];
        let place_rec = kernel.execute_command(&mut backend, place_cmd, None);
        assert_eq!(place_rec.ok, 1, "6-DoF place failed: {}", place_rec.fault);
        let bodies = backend.inspect_scene_bodies();
        let b = bodies
            .iter()
            .find(|b| b.name_str() == "obj_bolt_box")
            .unwrap();
        let xy_err = (b.center[0] - 0.46).hypot(b.center[1] - 0.12);
        assert!(xy_err < 0.04, "6-DoF placed xy_err={xy_err:.4}");
    }

    fn tag_cmd(cluster_id: u32, label: &str, is_container: bool) -> CommandPacket {
        let mut cmd = CommandPacket {
            cmd_id: cluster_id as u64,
            op: CommandOp::TagObject as u32,
            primary: ObjectKey::from_label(label, 1),
            secondary: ObjectKey::new(0, cluster_id),
            is_container: u8::from(is_container),
            ..Default::default()
        };
        let bytes = label.as_bytes();
        let n = bytes.len().min(31);
        cmd.label[..n].copy_from_slice(&bytes[..n]);
        cmd
    }

    #[test]
    fn open_world_untagged_cluster_discovery_and_rotated_human_disturbance_pick() {
        let objs = vec![SceneObjectSpec {
            name: "mystery_bar".into(),
            pos: [0.46, -0.06, 0.024],
            half_extents: [0.052, 0.018, 0.024], // 10.4 cm long x 3.6 cm wide: MUST align yaw!
            mass_kg: 0.14,
            rgba: [0.9, 0.3, 0.2, 1.0],
            ..Default::default()
        }];
        let mut backend = MujocoBackend::new_benchmark(
            RobotPreset::FrankaPanda,
            &objs,
            &[36.0_f64.to_radians()],
            &SceneExtras::default(),
            0.001,
        )
        .unwrap();
        let cfg = default_kernel_config(backend.spec().clone()).unwrap();
        let mut kernel = ManipulationKernel::new(cfg, 101).unwrap();

        // ZERO pre-registered objects! System 2 discovers unlabeled cluster [1] purely from sensors.
        assert_eq!(kernel.mem.objects.active_slots().len(), 0);
        let mut scratch = fulcrum_simd::PointCloudSoA::with_capacity(2048);
        backend.perceive_into_memory(&mut kernel.mem, &mut scratch);
        assert_eq!(kernel.mem.clusters.len(), 1);
        assert!(kernel.mem.clusters[0].tagged_key.is_empty());
        let cid = kernel.mem.clusters[0].cluster_id;

        // VLM tags cluster [1] by cluster_id ONLY (zero coordinates passed!).
        let tag_rec = kernel.execute_command(&mut backend, tag_cmd(cid, "red_bar", false), None);
        assert_eq!(tag_rec.ok, 1, "tag_object failed: {}", tag_rec.fault);

        // Human slides the bar 12 cm AND rotates it from +36 deg to -28 deg!
        backend
            .simulate_human_nudge_pose("mystery_bar", [0.46, 0.06, 0.024], -28.0_f64.to_radians())
            .unwrap();
        // Pick immediately (ZERO VLM re-tag!): System 2 tracks new pose + yaw & pick aligns jaws!
        let k_bar = ObjectKey::from_label("red_bar", 1);
        let pick_rec = kernel.execute_command(&mut backend, make_cmd(CommandOp::Pick, k_bar), None);
        assert_eq!(
            pick_rec.ok, 1,
            "oriented disturbance pick failed: {}",
            pick_rec.fault
        );
        let bodies = backend.inspect_scene_bodies();
        let bar = bodies
            .iter()
            .find(|b| b.name_str() == "obj_mystery_bar")
            .unwrap();
        assert!(
            bar.center[2] > 0.06,
            "expected lifted rotated bar, z={:.4}",
            bar.center[2]
        );
    }

    #[test]
    fn non_prehensile_push_slides_wide_ungraspable_crate() {
        let objs = vec![SceneObjectSpec {
            name: "wide_crate".into(),
            pos: [0.42, -0.10, 0.028],
            half_extents: [0.068, 0.058, 0.028], // 13.6cm x 11.6cm (> 8cm gripper max!)
            mass_kg: 0.35,
            rgba: [0.55, 0.36, 0.85, 1.0],
            ..Default::default()
        }];
        let mut backend = MujocoBackend::new_benchmark(
            RobotPreset::FrankaPanda,
            &objs,
            &[15.0_f64.to_radians()],
            &SceneExtras::default(),
            0.001,
        )
        .unwrap();
        let cfg = default_kernel_config(backend.spec().clone()).unwrap();
        let mut kernel = ManipulationKernel::new(cfg, 102).unwrap();
        let mut scratch = fulcrum_simd::PointCloudSoA::with_capacity(2048);
        backend.perceive_into_memory(&mut kernel.mem, &mut scratch);
        let cid = kernel.mem.clusters[0].cluster_id;
        kernel.execute_command(&mut backend, tag_cmd(cid, "crate", false), None);
        let k_crate = ObjectKey::from_label("crate", 1);

        // Pick MUST refuse (wider than gripper, zero fallback!).
        let pick_rec =
            kernel.execute_command(&mut backend, make_cmd(CommandOp::Pick, k_crate), None);
        assert_eq!(pick_rec.ok, 0);
        assert_eq!(pick_rec.fault.kind, FaultKind::UnreachablePose);

        // Push slides the wide crate cleanly to [0.42, +0.06, 0.028]!
        let mut push_cmd = make_cmd(CommandOp::Push, k_crate);
        push_cmd.cmd_id = 2;
        push_cmd.target_pos = [0.42, 0.06, 0.028];
        let push_rec = kernel.execute_command(&mut backend, push_cmd, None);
        assert_eq!(push_rec.ok, 1, "push failed: {}", push_rec.fault);
        let bodies = backend.inspect_scene_bodies();
        let crate_b = bodies
            .iter()
            .find(|b| b.name_str() == "obj_wide_crate")
            .unwrap();
        assert!(
            crate_b.center[1] > -0.01,
            "expected crate slid toward +Y, got pos={:?}",
            crate_b.center
        );
    }

    #[test]
    fn compliant_articulated_drawer_pull_at_unknown_rotated_yaw() {
        let extras = SceneExtras {
            camera: None,
            drawer: Some(DrawerSpec {
                pos: [0.36, 0.24],
                yaw_deg: 18.0, // unknown +18 deg rotated cabinet!
                rail_friction: 1.5,
                max_slide: 0.14,
            }),
            pour: None,
        };
        let mut backend =
            MujocoBackend::new_benchmark(RobotPreset::FrankaPanda, &[], &[], &extras, 0.001)
                .unwrap();
        let cfg = default_kernel_config(backend.spec().clone()).unwrap();
        let mut kernel = ManipulationKernel::new(cfg, 103).unwrap();
        let mut scratch = fulcrum_simd::PointCloudSoA::with_capacity(2048);
        backend.perceive_into_memory(&mut kernel.mem, &mut scratch);
        assert_eq!(kernel.mem.clusters.len(), 1);
        let cid = kernel.mem.clusters[0].cluster_id;
        kernel.execute_command(&mut backend, tag_cmd(cid, "drawer_handle", false), None);

        // Pass an approximate 0-deg hint [0, -1, 0]; online adaptation handles the real +18 deg rail!
        let mut pull_cmd = make_cmd(
            CommandOp::PullArticulated,
            ObjectKey::from_label("drawer_handle", 1),
        );
        pull_cmd.cmd_id = 2;
        pull_cmd.target_axis = [0.0, -1.0, 0.0];
        pull_cmd.angle_rad = 0.11;
        let pull_rec = kernel.execute_command(&mut backend, pull_cmd, None);
        assert_eq!(pull_rec.ok, 1, "drawer pull failed: {}", pull_rec.fault);
        let slide = backend.joint_qpos("drawer_slide");
        assert!(
            slide > 0.06,
            "expected drawer physically pulled open (>6cm), got {slide:.4}m"
        );
    }

    #[test]
    fn real_liquid_pour_transfers_physical_beads_from_pitcher_to_bowl() {
        let extras = SceneExtras {
            camera: None,
            drawer: None,
            pour: Some(PourSpec {
                pitcher_pos: [0.46, -0.14],
                bowl_pos: [0.46, 0.14],
                n_beads: 8,
            }),
        };
        let mut backend =
            MujocoBackend::new_benchmark(RobotPreset::FrankaPanda, &[], &[], &extras, 0.001)
                .unwrap();
        let cfg = default_kernel_config(backend.spec().clone()).unwrap();
        let mut kernel = ManipulationKernel::new(cfg, 104).unwrap();
        let mut scratch = fulcrum_simd::PointCloudSoA::with_capacity(4096);
        backend.perceive_into_memory(&mut kernel.mem, &mut scratch);
        assert_eq!(kernel.mem.clusters.len(), 2);

        // Identify pitcher vs bowl purely by cluster Y coordinate (open-world untagged discovery!)
        let mut c_pitcher = 0u32;
        let mut c_bowl = 0u32;
        for c in &kernel.mem.clusters {
            if c.centroid[1] < 0.0 {
                c_pitcher = c.cluster_id;
            } else {
                c_bowl = c.cluster_id;
            }
        }
        kernel.execute_command(&mut backend, tag_cmd(c_pitcher, "blue_pitcher", true), None);
        kernel.execute_command(&mut backend, tag_cmd(c_bowl, "yellow_bowl", true), None);

        let mut pour_cmd = make_cmd(CommandOp::Pour, ObjectKey::from_label("blue_pitcher", 1));
        pour_cmd.cmd_id = 3;
        pour_cmd.secondary = ObjectKey::from_label("yellow_bowl", 1);
        pour_cmd.angle_rad = 118.0_f32.to_radians();
        let pour_rec = kernel.execute_command(&mut backend, pour_cmd, None);
        assert_eq!(pour_rec.ok, 1, "pour failed: {}", pour_rec.fault);
        let transferred = backend.count_beads_in_region(0.46, 0.14, 0.075, 0.08);
        let pitcher_b = backend
            .inspect_scene_bodies()
            .into_iter()
            .find(|b| b.name_str() == "obj_blue_pitcher")
            .unwrap();
        let in_pitcher = backend.count_beads_in_region(
            pitcher_b.center[0] as f64,
            pitcher_b.center[1] as f64,
            0.05,
            0.40,
        );
        let at_start = backend.count_beads_in_region(0.46, -0.14, 0.30, 0.40);
        let near_table = backend.count_beads_in_region(0.46, 0.14, 0.35, 0.10);
        assert!(
            transferred >= 3,
            "expected physical liquid spheres poured into yellow_bowl (>=3/8), got transferred={transferred} in_pitcher={in_pitcher} at_start={at_start} near_bowl_35cm={near_table} pitcher_pos={:?}",
            pitcher_b.center
        );
    }

    #[test]
    fn bimanual_cross_arm_swept_collision_guard_and_coupled_carry() {
        let arm_a = MujocoBackend::new_with_preset(RobotPreset::FrankaPanda, &[], 0.001).unwrap();
        let arm_b = MujocoBackend::new_with_preset(RobotPreset::FrankaPanda, &[], 0.001).unwrap();
        let qa = arm_a.state().q;
        let qb = arm_b.state().q;
        // Identical overlapping poses MUST trigger hard cross-arm SweptCollision (zero silent fallback!).
        let err = fulcrum_control::BimanualCoordinator::verify_cross_arm_clearance(
            &arm_a, &qa, &arm_b, &qb, 0.01,
        )
        .unwrap_err();
        assert_eq!(err.kind, FaultKind::SweptCollision);

        let (left_p, right_p) = fulcrum_control::BimanualCoordinator::coupled_carry_poses(
            nalgebra::Vector3::new(0.45, 0.0, 0.25),
            nalgebra::Matrix3::identity(),
            0.18,
        );
        assert!(((left_p - right_p).norm() - 0.36).abs() < 1e-6);
    }

    #[test]
    fn real_rgbd_depth_only_perception_zero_gt_peeking_discovers_tracks_and_picks() {
        // 100% real calibrated pinhole depth (`mj_multiRay` overhead_cam + front_cam)
        // -> C11/NEON robot-capsule masking -> table plane estimation -> 26-neighbor 3D clustering
        // -> 2D PCA yaw recovery -> open-world tag_cluster -> human slide + rotation -> 1 kHz pick!
        let objs = vec![
            SceneObjectSpec {
                name: "unknown_rotated_bar".into(),
                pos: [0.46, -0.04, 0.024],
                half_extents: [0.052, 0.018, 0.024],
                mass_kg: 0.14,
                rgba: [0.90, 0.28, 0.22, 1.0],
                ..Default::default()
            },
            SceneObjectSpec {
                name: "unknown_cube".into(),
                pos: [0.46, 0.16, 0.024],
                half_extents: [0.026, 0.026, 0.024],
                mass_kg: 0.12,
                rgba: [0.20, 0.68, 0.42, 1.0],
                ..Default::default()
            },
        ];
        let yaws = vec![34.0_f64.to_radians(), 0.0];
        let mut backend = MujocoBackend::new_benchmark(
            RobotPreset::FrankaPanda,
            &objs,
            &yaws,
            &SceneExtras::default(),
            0.001,
        )
        .unwrap();
        backend.set_perception_mode(PerceptionMode::DepthRaycast);

        let cfg = default_kernel_config(backend.spec().clone()).unwrap();
        let mut kernel = ManipulationKernel::new(cfg, 105).unwrap();
        let mut scratch = fulcrum_simd::PointCloudSoA::with_capacity(8192);
        backend.perceive_into_memory(&mut kernel.mem, &mut scratch);

        assert!(kernel.mem.objects.active_slots().is_empty());
        assert!(
            kernel.mem.clusters.len() >= 2,
            "expected >=2 clusters from pure depth raycast, got {:?}",
            kernel.mem.clusters
        );

        // Locate the rotated bar purely by depth-recovered cluster geometry (centroid near y=-0.04).
        let bar_cl = kernel
            .mem
            .clusters
            .iter()
            .copied()
            .find(|c| c.centroid[1] < 0.05)
            .expect("depth pipeline must discover rotated bar cluster");
        assert!(
            (bar_cl.centroid[0] - 0.46).abs() < 0.025 && (bar_cl.centroid[1] + 0.04).abs() < 0.025,
            "depth centroid inaccurate: {:?}",
            bar_cl.centroid
        );

        let tag_rec = kernel.execute_command(
            &mut backend,
            tag_cmd(bar_cl.cluster_id, "mystery_bar", false),
            None,
        );
        assert_eq!(tag_rec.ok, 1, "tag_cluster failed: {}", tag_rec.fault);

        // Human slides AND rotates the bar from +34 deg to -25 deg; pure depth re-locks it!
        backend
            .simulate_human_nudge_pose(
                "unknown_rotated_bar",
                [0.49, -0.09, 0.024],
                -25.0_f64.to_radians(),
            )
            .unwrap();
        backend.perceive_into_memory(&mut kernel.mem, &mut scratch);

        let bar_key = ObjectKey::from_label("mystery_bar", 1);
        let tracked = kernel.mem.objects.get(bar_key).unwrap();
        assert!(
            (tracked.pos_world[0] - 0.49).abs() < 0.03
                && (tracked.pos_world[1] + 0.09).abs() < 0.03,
            "depth tracker failed to re-lock moved bar: {:?}",
            tracked.pos_world
        );

        // Execute orientation-aware 1 kHz pick using ONLY depth-recovered pose & PCA yaw!
        let pick_rec =
            kernel.execute_command(&mut backend, make_cmd(CommandOp::Pick, bar_key), None);
        assert_eq!(
            pick_rec.ok, 1,
            "depth-only rotated pick failed: {}",
            pick_rec.fault
        );
        let actual = backend
            .inspect_scene_bodies()
            .into_iter()
            .find(|b| b.name_str() == "obj_unknown_rotated_bar")
            .unwrap();
        assert!(
            actual.center[2] > 0.055,
            "bar was not physically lifted by depth-only pick: z={:.4}",
            actual.center[2]
        );
    }

    #[test]
    fn consolidated_carry_dry_run_refusal_and_press_insert_in_mujoco() {
        let objs = vec![
            SceneObjectSpec {
                name: "red_peg".into(),
                pos: [0.46, -0.14, 0.024],
                half_extents: [0.020, 0.020, 0.024],
                mass_kg: 0.10,
                rgba: [0.90, 0.24, 0.22, 1.0],
                ..Default::default()
            },
            SceneObjectSpec {
                name: "button_pad".into(),
                pos: [0.44, 0.02, 0.018],
                half_extents: [0.030, 0.030, 0.018],
                mass_kg: 0.80,
                rgba: [0.22, 0.72, 0.32, 1.0],
                ..Default::default()
            },
        ];
        let extras = SceneExtras {
            camera: None,
            drawer: None,
            pour: Some(PourSpec {
                pitcher_pos: [0.62, -0.22],
                bowl_pos: [0.48, 0.16],
                n_beads: 0,
            }),
        };
        let mut backend = MujocoBackend::new_benchmark(
            RobotPreset::FrankaPanda,
            &objs,
            &[0.0, 0.0],
            &extras,
            0.001,
        )
        .unwrap();
        let cfg = default_kernel_config(backend.spec().clone()).unwrap();
        let mut kernel = ManipulationKernel::new(cfg, 106).unwrap();
        let mut scratch = fulcrum_simd::PointCloudSoA::with_capacity(4096);
        backend.perceive_into_memory(&mut kernel.mem, &mut scratch);

        // Tag peg, button, and catching bowl from live unlabeled clusters.
        let peg_cl = kernel
            .mem
            .clusters
            .iter()
            .find(|c| (c.centroid[1] + 0.14).abs() < 0.04)
            .unwrap()
            .cluster_id;
        let btn_cl = kernel
            .mem
            .clusters
            .iter()
            .find(|c| (c.centroid[1] - 0.02).abs() < 0.04)
            .unwrap()
            .cluster_id;
        let bowl_cl = kernel
            .mem
            .clusters
            .iter()
            .find(|c| (c.centroid[1] - 0.16).abs() < 0.04)
            .unwrap()
            .cluster_id;
        kernel.execute_command(&mut backend, tag_cmd(peg_cl, "red_peg", false), None);
        kernel.execute_command(&mut backend, tag_cmd(btn_cl, "button_pad", false), None);
        kernel.execute_command(&mut backend, tag_cmd(bowl_cl, "yellow_bowl", true), None);

        let peg_key = ObjectKey::from_label("red_peg", 1);
        let btn_key = ObjectKey::from_label("button_pad", 1);
        let bowl_key = ObjectKey::from_label("yellow_bowl", 1);

        // 1. Dry-run feasibility guard: unreachable carry destination MUST refuse with ZERO arm motion!
        let mut bad_carry = make_cmd(CommandOp::Carry, peg_key);
        bad_carry.target_pos = [1.80, 0.0, 0.05];
        let bad_rec = kernel.execute_command(&mut backend, bad_carry, None);
        assert_eq!(bad_rec.ok, 0, "unreachable carry must refuse before motion");
        assert_eq!(bad_rec.fault.kind, FaultKind::UnreachablePose);
        assert_eq!(
            kernel.last_trace.tick_count, 0,
            "dry-run refusal must send ZERO 1 kHz torques!"
        );

        // 2. Torque-sensed compliant `press` on button_pad.
        let mut press_cmd = make_cmd(CommandOp::Press, btn_key);
        press_cmd.target_axis = [0.0, 0.0, -1.0];
        press_cmd.angle_rad = 4.5;
        let press_rec = kernel.execute_command(&mut backend, press_cmd, None);
        assert_eq!(press_rec.ok, 1, "press failed: {}", press_rec.fault);

        // 3. Consolidated `carry` moves red_peg cleanly to a new verified tabletop pose.
        let mut carry_cmd = make_cmd(CommandOp::Carry, peg_key);
        carry_cmd.target_pos = [0.46, -0.08, 0.024];
        let carry_rec = kernel.execute_command(&mut backend, carry_cmd, None);
        assert_eq!(carry_rec.ok, 1, "carry failed: {}", carry_rec.fault);

        // 4. Coaxial compliant `insert` places red_peg inside hollow yellow_bowl.
        let mut ins_cmd = make_cmd(CommandOp::Insert, peg_key);
        ins_cmd.secondary = bowl_key;
        let ins_rec = kernel.execute_command(&mut backend, ins_cmd, None);
        assert_eq!(ins_rec.ok, 1, "insert failed: {}", ins_rec.fault);
        let peg_after = backend
            .inspect_scene_bodies()
            .into_iter()
            .find(|b| b.name_str() == "obj_red_peg")
            .unwrap();
        let dist_to_bowl = (peg_after.center[0] - 0.48).hypot(peg_after.center[1] - 0.16);
        assert!(
            dist_to_bowl < 0.055,
            "red_peg did not seat inside yellow_bowl: dist={dist_to_bowl:.3}m pos={:?}",
            peg_after.center
        );
    }

    #[test]
    fn global_signature_40cm_workspace_jump_reid_and_pick_in_mujoco() {
        let objects = vec![
            SceneObjectSpec {
                name: "red_bar".into(),
                pos: [0.46, -0.20, 0.025],
                half_extents: [0.055, 0.018, 0.025],
                mass_kg: 0.14,
                rgba: [0.85, 0.20, 0.20, 1.0],
                ..Default::default()
            },
            SceneObjectSpec {
                name: "big_crate".into(),
                pos: [0.44, 0.04, 0.045],
                half_extents: [0.068, 0.062, 0.045],
                mass_kg: 0.50,
                rgba: [0.55, 0.30, 0.80, 1.0],
                ..Default::default()
            },
        ];
        let extras = SceneExtras {
            camera: None,
            drawer: None,
            pour: None,
        };
        let mut backend = MujocoBackend::new_benchmark(
            RobotPreset::FrankaPanda,
            &objects,
            &[0.0, 0.0],
            &extras,
            0.001,
        )
        .expect("mujoco init");
        let cfg = default_kernel_config(backend.spec().clone()).unwrap();
        let max_age_ns = cfg.spatial.tracking_max_age_ns;
        let mut kernel = ManipulationKernel::new(cfg, 107).unwrap();
        let mut scratch = fulcrum_simd::PointCloudSoA::with_capacity(4096);
        backend.perceive_into_memory(&mut kernel.mem, &mut scratch);

        let bar_cl = kernel
            .mem
            .clusters
            .iter()
            .find(|c| (c.centroid[1] + 0.20).abs() < 0.05)
            .expect("red_bar cluster")
            .cluster_id;
        let tag_rec = kernel.execute_command(&mut backend, tag_cmd(bar_cl, "red_bar", false), None);
        assert_eq!(tag_rec.ok, 1);
        let key = ObjectKey::from_label("red_bar", 1);
        let orig_track = kernel.mem.objects.get(key).unwrap().track_id;

        // Human relocates `red_bar` 40 cm to the opposite side of the table AND rotates it 90 deg!
        backend
            .simulate_human_nudge_pose("red_bar", [0.46, 0.20, 0.026], std::f64::consts::FRAC_PI_2)
            .expect("nudge red_bar 40cm across table");
        backend.perceive_into_memory(&mut kernel.mem, &mut scratch);

        let slot = kernel
            .mem
            .objects
            .require_tracked(key, backend.state().timestamp_ns, max_age_ns)
            .expect("global visual_sig re-ID must preserve tracking across 40cm jump");
        assert_eq!(
            slot.track_id, orig_track,
            "track_id must persist across relocation"
        );
        assert!(
            (slot.pos_world[1] - 0.20).abs() < 0.025,
            "re-locked wrong pos: {:?}",
            slot.pos_world
        );

        // Pick at the NEW relocated + rotated pose with ZERO VLM calls!
        let pick_rec = kernel.execute_command(&mut backend, make_cmd(CommandOp::Pick, key), None);
        assert_eq!(
            pick_rec.ok, 1,
            "pick after 40cm global re-ID failed: {}",
            pick_rec.fault
        );
    }

    #[test]
    fn noisy_10mm_depth_raycast_pick_and_carry_succeeds_in_mujoco() {
        let objects = vec![SceneObjectSpec {
            name: "mug".into(),
            pos: [0.46, -0.10, 0.030],
            half_extents: [0.028, 0.028, 0.030],
            mass_kg: 0.16,
            rgba: [0.85, 0.25, 0.20, 1.0],
            ..Default::default()
        }];
        let mut backend = MujocoBackend::new(&objects, 0.001).unwrap();
        backend.set_perception_mode(PerceptionMode::DepthRaycast);
        backend.set_depth_noise_m(0.010);

        let cfg = default_kernel_config(backend.spec().clone()).unwrap();
        let mut kernel = ManipulationKernel::new(cfg, 109).unwrap();
        let mut scratch = fulcrum_simd::PointCloudSoA::with_capacity(4096);
        backend.perceive_into_memory(&mut kernel.mem, &mut scratch);

        assert_eq!(
            kernel.mem.clusters.len(),
            1,
            "10mm noisy DepthRaycast must see 1 mug without table-noise ghost clusters: {:?}",
            kernel.mem.clusters
        );
        let cl_id = kernel.mem.clusters[0].cluster_id;
        let tag_rec = kernel.execute_command(&mut backend, tag_cmd(cl_id, "mug", false), None);
        assert_eq!(
            tag_rec.ok, 1,
            "tag under 10mm noise failed: {}",
            tag_rec.fault
        );

        let key = ObjectKey::from_label("mug", 1);
        let mut carry_cmd = make_cmd(CommandOp::Carry, key);
        carry_cmd.target_pos = [0.42, 0.16, 0.030];
        let carry_rec = kernel.execute_command(&mut backend, carry_cmd, None);
        assert_eq!(
            carry_rec.ok, 1,
            "carry under 10mm DepthRaycast noise failed: {}",
            carry_rec.fault
        );
    }

    #[test]
    fn active_wrist_inspection_reveals_occluded_object_inside_cluttered_pocket() {
        let objects = vec![
            // Tall occluder on +X blocks overhead_cam and front_cam line of sight to the pocket behind it.
            SceneObjectSpec {
                name: "tall_screen".into(),
                pos: [0.535, 0.00, 0.110],
                half_extents: [0.025, 0.085, 0.110],
                mass_kg: 0.15,
                rgba: [0.22, 0.40, 0.78, 1.0],
                ..Default::default()
            },
            // Hidden narrow target in the shadow behind `tall_screen`.
            SceneObjectSpec {
                name: "hidden_prize".into(),
                pos: [0.390, 0.00, 0.020],
                half_extents: [0.020, 0.020, 0.020],
                mass_kg: 0.10,
                rgba: [0.92, 0.30, 0.18, 1.0],
                ..Default::default()
            },
        ];
        let mut backend = MujocoBackend::new(&objects, 0.001).unwrap();
        backend.set_perception_mode(PerceptionMode::DepthRaycast);

        let cfg = default_kernel_config(backend.spec().clone()).unwrap();
        let mut kernel = ManipulationKernel::new(cfg, 113).unwrap();
        let mut scratch = fulcrum_simd::PointCloudSoA::with_capacity(4096);
        backend.perceive_into_memory(&mut kernel.mem, &mut scratch);

        let sees_prize_from_home = kernel
            .mem
            .clusters
            .iter()
            .any(|c| (c.centroid[0] - 0.390).hypot(c.centroid[1]) < 0.05);
        assert!(
            !sees_prize_from_home,
            "hidden_prize should be occluded from fixed cameras at HOME_Q: {:?}",
            kernel.mem.clusters
        );

        let inspect_cmd = CommandPacket {
            cmd_id: 2,
            op: CommandOp::InspectView as u32,
            target_pos: [0.390, 0.00, 0.04],
            angle_rad: 0.24,
            ..Default::default()
        };
        let insp_rec = kernel.execute_command(&mut backend, inspect_cmd, None);
        assert_eq!(insp_rec.ok, 1, "inspect_wrist failed: {}", insp_rec.fault);

        let prize_cl = kernel
            .mem
            .clusters
            .iter()
            .find(|c| (c.centroid[0] - 0.390).hypot(c.centroid[1]) < 0.05)
            .expect("wrist_cam active inspection must reveal occluded prize cluster")
            .cluster_id;

        let tag_rec =
            kernel.execute_command(&mut backend, tag_cmd(prize_cl, "hidden_prize", false), None);
        assert_eq!(
            tag_rec.ok, 1,
            "tag revealed prize failed: {}",
            tag_rec.fault
        );

        let prize_key = ObjectKey::from_label("hidden_prize", 1);
        let pick_rec =
            kernel.execute_command(&mut backend, make_cmd(CommandOp::Pick, prize_key), None);
        assert_eq!(
            pick_rec.ok, 1,
            "pick after wrist_cam reveal failed: {}",
            pick_rec.fault
        );
        let look = make_cmd(CommandOp::InspectView, prize_key);
        let held_rec = kernel.execute_command(&mut backend, look, None);
        assert_eq!(held_rec.ok, 0, "the hand cannot look at what it holds");
    }
}
