use fulcrum_control::{
    GeometricFabricController, HeldVolume, ObstacleScope, ObstacleSet, RobotBackend, SafetyShield,
    ShieldAction, SweptVerifier,
};
use fulcrum_memory::WorldMemory;
use fulcrum_mujoco::{HOME_Q, MujocoBackend, default_kernel_config};
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{FaultKind, MaterialClass, ObjectKey, VisibilityState};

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

/// A carry was refused because the way out came a hundredth of a millimetre closer to a neighbour than the start.
#[test]
fn a_way_out_of_a_tight_place_may_differ_by_less_than_can_be_measured() {
    let backend = MujocoBackend::new(&[], 0.001).unwrap();
    let cfg = default_kernel_config(backend.spec().clone()).unwrap();
    let mut verifier = SweptVerifier::new();
    let turned = |by: f64| {
        let mut q = HOME_Q.to_vec();
        q[0] += by;
        q
    };
    // A point beside the hand, a little nearer than the usual distance.
    let hand = backend.forward_kinematics(&HOME_Q).ee_pos;
    let obstacle_at = |y: f64| {
        let mut obs = ObstacleSet::with_capacity(4);
        obs.strict
            .push([hand.x, y, hand.z + 0.06].map(|v| v as f32));
        obs
    };
    let margin = |v: &mut SweptVerifier, q: &[f64], y: f64| {
        v.clearance_at(&backend, q, &obstacle_at(y), None, &cfg.spatial)
            .env_margin_m
    };
    let y = (0..400)
        .map(|i| hand.y + 0.25 - 0.0005 * f64::from(i))
        .find(|&y| margin(&mut verifier, &HOME_Q, y) < -0.0002)
        .expect("near enough");
    let start = margin(&mut verifier, &HOME_Q, y);
    let mut allowed = |by: f64| {
        let q = turned(by);
        let lost = start - margin(&mut verifier, &q, y);
        let obs = obstacle_at(y);
        let ok = verifier.verify_segment(&backend, &HOME_Q, &q, &obs, None, &cfg.spatial);
        (lost, ok.is_ok())
    };
    let (lost, ok) = allowed(0.0004);
    assert!((0.00005..0.001).contains(&lost), "{lost}");
    assert!(ok, "{lost} m closer is the same");
    let (lost, ok) = allowed(0.006);
    assert!(lost > 0.002, "{lost}");
    assert!(!ok, "{lost} m closer is closer");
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

/// A phantom beside the way stopped a hand with a can in it within two milliseconds, and the can flew out.
#[test]
fn a_full_hand_stops_gently_unless_it_would_touch() {
    let backend = MujocoBackend::new(&[], 0.001).unwrap();
    let cfg = default_kernel_config(backend.spec().clone()).unwrap();
    let mem = WorldMemory::new(cfg.spatial);
    let held = HeldVolume {
        key: ObjectKey::from_label("can", 1),
        radius_m: 0.02,
        half_z_m: 0.03,
        half_extents_local: [0.02, 0.02, 0.03],
        grip_cmd_width_m: 0.03,
        empty_jaw_m: 0.035,
        offset_ee_local: [0.0; 3],
        quat_ee_local: [1.0, 0.0, 0.0, 0.0],
    };
    let (mut st, fk, m, h) = backend.live_kin_and_dyn();
    // The hand moves sideways at 0.25 m/s.
    st.qdot = vec![0.0; st.q.len()];
    st.qdot[0] = 0.25 / fk.ee_pos.x.hypot(fk.ee_pos.y);
    let v = &fk.jac_p * nalgebra::DVector::from_column_slice(&st.qdot);
    let way = v.normalize();
    let slows_by = |held: Option<HeldVolume>, gap_m: f64| {
        let mut verifier = SweptVerifier::new();
        let scope = ObstacleScope::default();
        let free = ObstacleSet::from_memory(&mem, scope, held);
        let at =
            |d: f64| [0, 1, 2].map(|k| (fk.ee_pos[k] + way[k] * d + [0.0, 0.0, 0.06][k]) as f32);
        // Something is there all of a sudden, so far from the arm.
        let nearest = |v: &mut SweptVerifier, d: f64| {
            let mut obs = free.clone();
            obs.strict.push(at(d));
            let c = v.clearance_at(&backend, &st.q, &obs, held, &cfg.spatial);
            f64::from(c.min_distance_m)
        };
        let d = (0..300)
            .map(|i| 0.001 * f64::from(i))
            .find(|&d| nearest(&mut verifier, d) > gap_m)
            .expect("some place");
        let mut cloud = PointCloudSoA::with_capacity(8);
        cloud.push(at(d));
        let mut seen = WorldMemory::new(cfg.spatial);
        seen.esdf.update_from_cloud(&cloud, &[], st.timestamp_ns);
        let mut shield = SafetyShield::arm(&seen, scope, held, &backend, &mut verifier);
        let onward: Vec<f64> = h.iter().copied().collect();
        let (tau, action) = shield.filter(
            &backend,
            &mut verifier,
            &cfg.spatial,
            &st,
            &m,
            &h,
            &onward,
            held,
        );
        assert!(!matches!(action, ShieldAction::Nominal), "{gap_m}");
        let qdd = m
            .clone()
            .cholesky()
            .unwrap()
            .solve(&(nalgebra::DVector::from_vec(tau) - &h));
        (&fk.jac_p * qdd).norm()
    };
    let full = slows_by(Some(held), 0.0125);
    assert!((1.0..5.0).contains(&full), "{full} m/s2");
    assert!(slows_by(None, 0.0125) > 20.0, "an empty hand");
    assert!(slows_by(Some(held), 0.002) > 20.0, "it would touch");
}
