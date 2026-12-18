#![cfg(feature = "ompl")]

use fulcrum_control::{GlobalPlanner, ObstacleScope, ObstacleSet, RobotBackend, SweptVerifier};
use fulcrum_memory::WorldMemory;
use fulcrum_mujoco::{HOME_Q, MujocoBackend, default_kernel_config};
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::FaultKind;
use std::time::Duration;

#[test]
fn blocked_reach_requires_opt_in_and_every_returned_edge_passes() {
    let backend = MujocoBackend::new(&[], 0.001).unwrap();
    let mut cfg = default_kernel_config(backend.spec().clone()).unwrap();
    // Isolate fallback, rather than hoping a particular native seed fails.
    cfg.motion.rrt_max_iters = 0;
    let mut mem = WorldMemory::new(cfg.spatial);
    mem.esdf.set_table_z(0.0);
    let mut start = HOME_Q.to_vec();
    let mut goal = start.clone();
    start[0] = -0.35;
    goal[0] = 0.35;
    let mid = backend.forward_kinematics(&HOME_Q).ee_pos;
    let mut cloud = PointCloudSoA::with_capacity(1);
    // Place the obstacle above the tool reference point, in the palm.
    cloud.push([mid.x as f32, mid.y as f32, (mid.z + 0.065) as f32]);
    mem.esdf.update_from_cloud(&cloud, &[], 0);
    let mut planner = GlobalPlanner::new(42);
    let mut verifier = SweptVerifier::new();
    let plan = |planner: &mut GlobalPlanner, verifier: &mut SweptVerifier, target: &[f64]| {
        planner.plan_path(
            &backend,
            &mem,
            verifier,
            &cfg.motion,
            &start,
            target,
            ObstacleScope::default(),
            None,
        )
    };
    assert_eq!(
        plan(&mut planner, &mut verifier, &goal).unwrap_err().kind,
        FaultKind::SweptCollision
    );
    planner.set_ompl_budget(Duration::from_secs(2));
    let obs = ObstacleSet::from_memory(&mem, ObstacleScope::default(), None);
    assert!(
        verifier
            .check_config(&backend, &HOME_Q, &obs, None, &cfg.spatial)
            .is_err()
    );
    assert!(plan(&mut planner, &mut verifier, &HOME_Q).is_err());
    let path = plan(&mut planner, &mut verifier, &goal).unwrap();
    assert!(path.len() > 2);
    assert_eq!(path.first(), Some(&start));
    assert_eq!(path.last(), Some(&goal));
    for pair in path.windows(2) {
        verifier
            .verify_segment(&backend, &pair[0], &pair[1], &obs, None, &cfg.spatial)
            .unwrap();
    }
}
