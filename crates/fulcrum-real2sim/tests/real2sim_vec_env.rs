use fulcrum_real2sim::{
    ArticulationSpec, CompositeReward, ContactForcePenalty, FragileForcePenalty, GeomShape,
    GripperProbeSpec, Interval, JointKind, JointTargetReward, MaterialKind, MujocoXmlCompiler,
    ObjectSpec, OpticalMaterial, PhysicsBand, PhysicsSweepSampler, ReachBodyReward, Real2SimError,
    RewardTerm, SceneCompiler, SceneSpec, SupportSpec, VecSimEnv,
};

fn sample_table_scene() -> SceneSpec {
    SceneSpec {
        scene_name: "kitchen_counter".into(),
        timestep_s: 0.002,
        gravity_z: -9.81,
        support: SupportSpec {
            name: "counter".into(),
            center_xyz: [0.5, 0.0, 0.35],
            half_extents: [0.45, 0.55, 0.05],
            friction: Interval {
                min: 0.25,
                max: 0.90,
            },
            rgba: [0.76, 0.70, 0.60, 1.0],
        },
        objects: vec![
            ObjectSpec {
                id: "soda_can".into(),
                category: "aluminum_beverage_can".into(),
                pos_xyz: [0.45, 0.12, 0.465],
                quat_wxyz: [1.0, 0.0, 0.0, 0.0],
                shape: GeomShape::Cylinder {
                    radius: 0.033,
                    half_height: 0.061,
                },
                physics: PhysicsBand {
                    mass_kg: Interval {
                        min: 0.02,
                        max: 0.38,
                    },
                    friction: Interval {
                        min: 0.20,
                        max: 0.85,
                    },
                    pose_jitter_xy_m: 0.03,
                    yaw_jitter_rad: 0.5,
                },
                movable: true,
                rgba: [0.85, 0.12, 0.15, 1.0],
                material: None,
                inside_of: None,
                articulation: None,
                source_note: Some("355ml standard beverage can".into()),
            },
            ObjectSpec {
                id: "cabinet_base".into(),
                category: "storage_drawer".into(),
                pos_xyz: [0.65, -0.20, 0.48],
                quat_wxyz: [1.0, 0.0, 0.0, 0.0],
                shape: GeomShape::Box {
                    half_extents: [0.12, 0.14, 0.08],
                },
                physics: PhysicsBand {
                    mass_kg: Interval::fixed(4.5),
                    friction: Interval::fixed(0.6),
                    pose_jitter_xy_m: 0.0,
                    yaw_jitter_rad: 0.0,
                },
                movable: false,
                rgba: [0.45, 0.38, 0.30, 1.0],
                material: None,
                inside_of: None,
                articulation: Some(ArticulationSpec {
                    joint_name: "drawer_slide".into(),
                    kind: JointKind::Slide,
                    axis: [-1.0, 0.0, 0.0],
                    anchor_local: [0.0, 0.0, 0.0],
                    range: Interval {
                        min: 0.0,
                        max: 0.22,
                    },
                    damping: Interval { min: 1.5, max: 4.5 },
                    motorized: true,
                    max_effort: 25.0,
                    child_shape: GeomShape::Box {
                        half_extents: [0.10, 0.11, 0.05],
                    },
                    child_offset_local: [-0.02, 0.0, 0.0],
                    child_mass_kg: 1.1,
                    child_rgba: [0.65, 0.55, 0.45, 1.0],
                }),
                source_note: None,
            },
        ],
        cameras: vec![],
        gripper_probe: Some(GripperProbeSpec {
            start_xyz: [0.30, 0.0, 0.58],
            workspace_min: [0.10, -0.45, 0.38],
            workspace_max: [0.85, 0.45, 0.85],
            max_force_n: 30.0,
        }),
    }
}

#[test]
fn rejects_invalid_physics_bounds_without_silent_fallback() {
    let mut bad = sample_table_scene();
    bad.objects[0].physics.mass_kg = Interval { min: 0.0, max: 0.5 };
    let err = MujocoXmlCompiler.compile(&bad, None).unwrap_err();
    assert!(matches!(err, Real2SimError::Validation(_)));

    let mut dup = sample_table_scene();
    let cloned = dup.objects[0].clone();
    dup.objects.push(cloned);
    let err2 = dup.validate().unwrap_err();
    assert!(matches!(err2, Real2SimError::Validation(_)));
}

#[test]
fn compiles_parallel_vec_env_steps_articulation_and_evaluates_rewards() {
    let spec = sample_table_scene();
    let n_envs = 8usize;
    let mut vec_env = VecSimEnv::from_spec(&spec, n_envs, 4).expect("compile parallel worlds");
    let meta = vec_env.meta();
    assert_eq!(meta.num_envs as usize, n_envs);
    // 1 drawer actuator + 3 probe XYZ actuators = 4 actuators
    assert_eq!(meta.nu, 4);

    vec_env.reset_all().expect("reset");
    for env_i in 0..n_envs {
        let variant = PhysicsSweepSampler::sample(&spec, 100 + env_i as u64).expect("sample");
        vec_env
            .apply_variant(env_i, &spec.support.name, &variant)
            .expect("apply variant");
    }

    let drawer_qadr = vec_env
        .joint_qpos_adr("drawer_slide")
        .expect("drawer qpos adr");
    let probe_bid = vec_env.body_id("r2s_probe").expect("probe body id");
    let can_bid = vec_env.body_id("soda_can").expect("can body id");

    // Step with wrong action dimension fails fast
    let bad_err = vec_env.step(&[0.0; 3], 1).unwrap_err();
    assert!(matches!(bad_err, Real2SimError::DimensionMismatch(_)));

    // Command drawer motor open (+12 N) and move probe toward +x/+y
    let mut actions = vec![0.0; n_envs * meta.nu as usize];
    for e in 0..n_envs {
        actions[e * 4] = 12.0; // drawer_slide_motor
        actions[e * 4 + 1] = 8.0; // probe +x
        actions[e * 4 + 2] = 4.0; // probe +y
        actions[e * 4 + 3] = -2.0; // probe -z
    }

    let mut last_batch = vec_env.reset_all().expect("re-reset");
    for e in 0..n_envs {
        let variant = PhysicsSweepSampler::sample(&spec, 200 + e as u64).expect("sample");
        vec_env
            .apply_variant(e, &spec.support.name, &variant)
            .expect("apply");
    }
    for _ in 0..30 {
        last_batch = vec_env.step(&actions, 5).expect("parallel step");
    }

    let can_pos = last_batch.view(0).unwrap().body_pos(can_bid).unwrap();
    // Can dropped onto table top (counter center_z=0.35 + half_z=0.05 = 0.40, + half_h=0.061 => ~0.461)
    assert!(
        can_pos[2] > 0.42 && can_pos[2] < 0.50,
        "can settled at {can_pos:?}"
    );

    let mut dampings_open_pos = Vec::new();
    let reward_fn = CompositeReward::new(vec![
        Box::new(JointTargetReward {
            qpos_adr: drawer_qadr,
            target_qpos: 0.18,
            tol: 0.08,
            scale: 1.0,
        }),
        Box::new(ReachBodyReward {
            moving_body_id: probe_bid,
            target_xyz: [0.45, 0.12, 0.48],
            success_radius_m: 0.25,
            scale: 1.0,
        }),
        Box::new(ContactForcePenalty {
            threshold_n: 50.0,
            penalty_per_newton: 0.01,
        }),
    ]);

    for e in 0..n_envs {
        let v = last_batch.view(e).unwrap();
        dampings_open_pos.push(v.qpos[drawer_qadr]);
        assert!(
            v.qpos[drawer_qadr] > 0.05,
            "drawer qpos={} in env {e} (expected > 0.05); qpos={:?}",
            v.qpos[drawer_qadr],
            v.qpos
        );
        let eval = reward_fn.evaluate(&v);
        assert!(eval.reward.is_finite());
    }
    // Varying damping across envs must produce distinct travel distances
    let spread = dampings_open_pos
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        - dampings_open_pos
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
    assert!(
        spread > 1e-4,
        "expected physical damping variation across envs, spread={spread}"
    );
}

#[test]
fn hollow_containers_bottle_and_glass_material_physics() {
    let spec = SceneSpec {
        scene_name: "hollow_and_glass_test".into(),
        timestep_s: 0.002,
        gravity_z: -9.81,
        support: SupportSpec {
            name: "table".into(),
            center_xyz: [0.0, 0.0, 0.40],
            half_extents: [0.60, 0.60, 0.04],
            friction: Interval::fixed(0.6),
            rgba: [0.78, 0.72, 0.62, 1.0],
        },
        objects: vec![
            ObjectSpec {
                id: "wire_basket".into(),
                category: "basket".into(),
                // table top = 0.44; half_z = 0.045 -> center z = 0.485
                pos_xyz: [-0.20, 0.0, 0.485],
                quat_wxyz: [1.0, 0.0, 0.0, 0.0],
                shape: GeomShape::HollowBox {
                    half_extents: [0.12, 0.10, 0.045],
                    wall_thickness: 0.008,
                },
                physics: PhysicsBand {
                    mass_kg: Interval { min: 0.3, max: 0.8 },
                    friction: Interval { min: 0.4, max: 0.7 },
                    pose_jitter_xy_m: 0.0,
                    yaw_jitter_rad: 0.0,
                },
                movable: true,
                rgba: [0.55, 0.58, 0.62, 1.0],
                material: Some(OpticalMaterial {
                    kind: MaterialKind::Metal,
                    specular: 0.85,
                    shininess: 0.80,
                    max_safe_force_n: None,
                }),
                inside_of: None,
                articulation: None,
                source_note: None,
            },
            ObjectSpec {
                id: "canned_drink".into(),
                category: "soda_can".into(),
                // Spawn inside basket floor (0.44 + wall 0.008 = 0.448) + half_height 0.055 + small drop
                pos_xyz: [-0.20, 0.0, 0.515],
                quat_wxyz: [1.0, 0.0, 0.0, 0.0],
                shape: GeomShape::Cylinder {
                    radius: 0.032,
                    half_height: 0.055,
                },
                physics: PhysicsBand {
                    mass_kg: Interval {
                        min: 0.25,
                        max: 0.36,
                    },
                    friction: Interval { min: 0.3, max: 0.6 },
                    pose_jitter_xy_m: 0.0,
                    yaw_jitter_rad: 0.0,
                },
                movable: true,
                rgba: [0.88, 0.12, 0.12, 1.0],
                material: Some(OpticalMaterial {
                    kind: MaterialKind::Metal,
                    specular: 0.8,
                    shininess: 0.75,
                    max_safe_force_n: None,
                }),
                inside_of: Some("wire_basket".into()),
                articulation: None,
                source_note: None,
            },
            ObjectSpec {
                id: "glass_jar".into(),
                category: "jar".into(),
                pos_xyz: [0.20, 0.0, 0.525],
                quat_wxyz: [1.0, 0.0, 0.0, 0.0],
                shape: GeomShape::HollowCylinder {
                    radius: 0.075,
                    half_height: 0.085,
                    wall_thickness: 0.007,
                    segments: 14,
                },
                physics: PhysicsBand {
                    mass_kg: Interval {
                        min: 0.35,
                        max: 0.65,
                    },
                    friction: Interval {
                        min: 0.15,
                        max: 0.35,
                    },
                    pose_jitter_xy_m: 0.0,
                    yaw_jitter_rad: 0.0,
                },
                movable: true,
                rgba: [0.80, 0.94, 0.98, 0.34],
                material: Some(OpticalMaterial {
                    kind: MaterialKind::Glass,
                    specular: 0.95,
                    shininess: 0.92,
                    max_safe_force_n: Some(15.0),
                }),
                inside_of: None,
                articulation: None,
                source_note: None,
            },
            ObjectSpec {
                id: "pepsi_inside_jar".into(),
                category: "pepsi_bottle".into(),
                pos_xyz: [0.20, 0.0, 0.525],
                quat_wxyz: [1.0, 0.0, 0.0, 0.0],
                shape: GeomShape::Bottle {
                    body_radius: 0.028,
                    body_half_height: 0.055,
                    neck_radius: 0.012,
                    neck_half_height: 0.022,
                },
                physics: PhysicsBand {
                    mass_kg: Interval::fixed(0.32),
                    friction: Interval::fixed(0.35),
                    pose_jitter_xy_m: 0.0,
                    yaw_jitter_rad: 0.0,
                },
                movable: true,
                rgba: [0.70, 0.85, 0.98, 0.45],
                material: Some(OpticalMaterial {
                    kind: MaterialKind::ClearPlastic,
                    specular: 0.9,
                    shininess: 0.88,
                    max_safe_force_n: Some(25.0),
                }),
                inside_of: Some("glass_jar".into()),
                articulation: None,
                source_note: None,
            },
            ObjectSpec {
                id: "pepsi_bottle".into(),
                category: "plastic_bottle".into(),
                // bottom = -0.068 - 0.028 = -0.096; table top = 0.44 -> 0.536
                pos_xyz: [0.0, 0.22, 0.536],
                quat_wxyz: [1.0, 0.0, 0.0, 0.0],
                shape: GeomShape::Bottle {
                    body_radius: 0.034,
                    body_half_height: 0.068,
                    neck_radius: 0.014,
                    neck_half_height: 0.028,
                },
                physics: PhysicsBand {
                    mass_kg: Interval {
                        min: 0.05,
                        max: 0.52,
                    },
                    friction: Interval {
                        min: 0.2,
                        max: 0.45,
                    },
                    pose_jitter_xy_m: 0.0,
                    yaw_jitter_rad: 0.0,
                },
                movable: true,
                rgba: [0.70, 0.85, 0.98, 0.52],
                material: Some(OpticalMaterial {
                    kind: MaterialKind::ClearPlastic,
                    specular: 0.90,
                    shininess: 0.88,
                    max_safe_force_n: Some(20.0),
                }),
                inside_of: None,
                articulation: None,
                source_note: None,
            },
        ],
        cameras: vec![],
        gripper_probe: None,
    };

    let xml = MujocoXmlCompiler
        .compile(&spec, None)
        .expect("compile XML with hollow containers & glass");
    assert!(xml.contains("wire_basket_vis_c00"));
    assert!(xml.contains("glass_jar_hollow_vis_mesh"));
    assert!(xml.contains("pepsi_bottle_bottle_vis_mesh"));
    assert!(xml.contains("rgba=\"0.800 0.940 0.980 0.340\""));

    let mut vec_env = VecSimEnv::from_spec(&spec, 2, 2).expect("create vec_env");
    vec_env.reset_all().expect("reset");
    for e in 0..2 {
        let variant = PhysicsSweepSampler::sample(&spec, 42 + e as u64).expect("sample");
        vec_env
            .apply_variant(e, &spec.support.name, &variant)
            .expect("apply variant to multi-geom bodies");
    }

    let mut batch = vec_env.reset_all().expect("reset");
    for _ in 0..100 {
        batch = vec_env.step(&[], 4).expect("step");
    }

    let basket_bid = vec_env.body_id("wire_basket").unwrap();
    let can_bid = vec_env.body_id("canned_drink").unwrap();
    let jar_bid = vec_env.body_id("glass_jar").unwrap();
    let inner_bottle_bid = vec_env.body_id("pepsi_inside_jar").unwrap();
    let bottle_bid = vec_env.body_id("pepsi_bottle").unwrap();

    let v0 = batch.view(0).unwrap();
    let basket_p = v0.body_pos(basket_bid).unwrap();
    let can_p = v0.body_pos(can_bid).unwrap();
    let jar_p = v0.body_pos(jar_bid).unwrap();
    let inner_bottle_p = v0.body_pos(inner_bottle_bid).unwrap();
    let bottle_p = v0.body_pos(bottle_bid).unwrap();

    let basket_dx = (can_p[0] - basket_p[0]).hypot(can_p[1] - basket_p[1]);
    assert!(
        basket_dx < 0.04 && can_p[2] > 0.48 && can_p[2] < 0.55,
        "can ejected or fell through hollow basket! can={can_p:?} basket={basket_p:?}"
    );

    // Pepsi bottle MUST remain inside wide empty glass jar!
    let jar_dx = (inner_bottle_p[0] - jar_p[0]).hypot(inner_bottle_p[1] - jar_p[1]);
    assert!(
        jar_dx < 0.03 && inner_bottle_p[2] > 0.50 && inner_bottle_p[2] < 0.56,
        "bottle escaped glass jar! inner_bottle={inner_bottle_p:?} jar={jar_p:?}"
    );

    // Bottle stays upright on table top (~0.536)
    assert!(
        (bottle_p[2] - 0.536).abs() < 0.015,
        "bottle collapsed or floated: {bottle_p:?}"
    );

    let fragile = FragileForcePenalty {
        max_safe_force_n: 15.0,
        penalty_per_newton: 0.5,
    };
    let f_ok = fragile.evaluate(&v0);
    assert!(f_ok.reward.is_finite());
}
