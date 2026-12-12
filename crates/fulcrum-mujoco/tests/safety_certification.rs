use fulcrum_control::{
    GeometricFabricController, ObstacleScope, ObstacleSet, RobotBackend, SafetyShield,
    ShieldAction, SweptVerifier,
};
use fulcrum_memory::WorldMemory;
use fulcrum_mujoco::{HOME_Q, MujocoBackend, default_kernel_config};
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{FaultKind, MaterialClass, VisibilityState};

#[test]
fn conservative_swept_verifier_catches_thin_obstacle_without_tunneling() {
    let backend = MujocoBackend::new(&[], 0.001).unwrap();
    let cfg = default_kernel_config(backend.spec().clone()).unwrap();
    let mut verifier = SweptVerifier::new();

    let mut q_a = HOME_Q.to_vec();
    let mut q_b = HOME_Q.to_vec();
    q_a[0] = -0.35;
    q_b[0] = 0.35;
    let q_mid: Vec<f64> = q_a.iter().zip(&q_b).map(|(a, b)| 0.5 * (a + b)).collect();
    let ee_mid = backend.forward_kinematics(&q_mid).ee_pos;

    let mut obs = ObstacleSet::with_capacity(4);
    obs.table_z = Some(0.0);
    obs.quantization_m = 0.5 * 3.0f32.sqrt() * cfg.spatial.voxel_size_m;
    obs.strict
        .push([ee_mid.x as f32, ee_mid.y as f32, ee_mid.z as f32]);

    assert!(
        verifier
            .check_config(&backend, &q_a, &obs, None, &cfg.spatial)
            .is_ok()
    );
    assert!(
        verifier
            .check_config(&backend, &q_b, &obs, None, &cfg.spatial)
            .is_ok()
    );

    let err = verifier
        .verify_segment(&backend, &q_a, &q_b, &obs, None, &cfg.spatial)
        .expect_err("thin obstacle on segment midpoint must not be tunneled");
    assert_eq!(err.kind, FaultKind::SweptCollision);
}

#[test]
fn safety_shield_brakes_before_surprise_obstacle_and_uncertainty_inflates_margin() {
    let mut backend = MujocoBackend::new(&[], 0.001).unwrap();
    let cfg = default_kernel_config(backend.spec().clone()).unwrap();
    let mut mem = WorldMemory::new(cfg.spatial);
    let mut verifier = SweptVerifier::new();
    mem.esdf.set_table_z(0.0);

    let (st0, fk0, _, _) = backend.live_kin_and_dyn();
    let obj_pos = [
        (fk0.ee_pos.x + 0.095) as f32,
        fk0.ee_pos.y as f32,
        fk0.ee_pos.z as f32,
    ];
    let k_obs = mem
        .objects
        .upsert_object(
            "dynamic_block",
            1,
            obj_pos,
            [1.0, 0.0, 0.0, 0.0],
            [0.015, 0.015, 0.015],
            MaterialClass::RigidPlastic,
            0.2,
            0.3,
            false,
            st0.timestamp_ns,
        )
        .unwrap();
    let mut cloud = PointCloudSoA::with_capacity(8);
    cloud.push(obj_pos);
    mem.last_tick_ns = st0.timestamp_ns;
    mem.esdf
        .update_from_cloud(&cloud, mem.objects.active_slots(), st0.timestamp_ns);

    let fresh_obs = ObstacleSet::from_memory(&mem, ObstacleScope::default(), None);
    assert!(fresh_obs.uncertain.is_empty());
    let c_fresh = verifier.clearance_at(&backend, &st0.q, &fresh_obs, None, &cfg.spatial);

    if let Some(s) = mem.objects.get_mut(k_obs) {
        s.visibility = VisibilityState::Occluded as u8;
        s.confidence = 0.4;
        s.vel_world = [0.20, 0.0, 0.0];
    }
    mem.last_tick_ns = st0.timestamp_ns + 200_000_000;
    let unc_obs = ObstacleSet::from_memory(&mem, ObstacleScope::default(), None);
    assert_eq!(unc_obs.uncertain.len(), 1);
    let c_unc = verifier.clearance_at(&backend, &st0.q, &unc_obs, None, &cfg.spatial);
    assert!(c_unc.env_margin_m < c_fresh.env_margin_m - 0.04);

    // Surprise obstacle directly ahead of gripper palm: shield must brake before contact.
    cloud.clear();
    mem.esdf.update_from_cloud(&cloud, &[], st0.timestamp_ns);
    let mut shield = SafetyShield::arm(
        &mem,
        ObstacleScope::default(),
        None,
        &backend,
        &mut verifier,
    );
    cloud.push([
        (fk0.ee_pos.x + 0.065) as f32,
        fk0.ee_pos.y as f32,
        (fk0.ee_pos.z + 0.065) as f32,
    ]);
    mem.esdf.update_from_cloud(&cloud, &[], st0.timestamp_ns);
    shield.refresh(&mem, ObstacleScope::default(), None);

    let target_ahead = fk0.ee_pos + nalgebra::Vector3::new(0.25, 0.0, 0.0);
    let mut intervened = false;
    let mut min_dist_m = f32::MAX;
    for _ in 0..300 {
        let (st, fk, m_mat, h_bias) = backend.live_kin_and_dyn();
        let c_now = verifier.clearance_at(&backend, &st.q, shield.obstacles(), None, &cfg.spatial);
        min_dist_m = min_dist_m.min(c_now.min_distance_m);
        let tau_nom = GeometricFabricController::compute_torque(
            &cfg.robot,
            &cfg.motion,
            &fk,
            &m_mat,
            &h_bias,
            &st.q,
            &st.qdot,
            target_ahead,
            fk0.ee_rot,
            None,
            &mem,
            &[],
        );
        let (tau, action) = shield.filter(
            &backend,
            &mut verifier,
            &cfg.spatial,
            &st,
            &m_mat,
            &h_bias,
            &tau_nom,
            None,
        );
        if !matches!(action, ShieldAction::Nominal) {
            intervened = true;
        }
        backend.step_torque(&tau, cfg.robot.gripper_max_width_m);
    }
    assert!(intervened && shield.interventions > 0);
    assert!(
        min_dist_m > 0.0,
        "arm penetrated surprise obstacle: min_dist={min_dist_m:.4}m"
    );

    let base_c = cfg.spatial.safety_clearance_m;
    mem.skills.record_contact_fault(
        k_obs.class_hash,
        FaultKind::ForceLimitExceeded,
        cfg.safety.default_force_limit_n as f32,
        base_c,
        cfg.spatial.voxel_size_m,
        cfg.robot.gripper_finger_length_m as f32 * 2.0,
    );
    let learned = mem.skills.get(k_obs.class_hash).unwrap();
    assert_eq!(learned.jams, 1);
    assert!(learned.approach_clearance_m > base_c);
}
