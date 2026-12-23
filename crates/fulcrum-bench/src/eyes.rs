//! The eye test: how many loose things does one look at the start show as one thing each?
//!
//! It takes seconds where a full run takes minutes, so perception can be improved before any robot moves.

use crate::runner::Job;
use crate::world::World;
use fulcrum_control::{ManipulationKernel, RobotBackend};
use fulcrum_mujoco::default_kernel_config;
use fulcrum_simd::PointCloudSoA;
use std::time::Instant;

/// A thing counts as seen when one cluster has its centre and size within these errors.
const CENTRE_TOL_M: f64 = 0.012;
const SIZE_TOL_M: f64 = 0.012;

#[derive(Clone, Copy, Debug, Default)]
pub struct Eyes {
    pub things: usize,
    pub seen: usize,
    pub clusters: usize,
    pub look_ms: f64,
}

/// Look once at the settled scene of `job` and compare with the truth.
pub fn test(job: Job<'_>) -> Result<Eyes, String> {
    let ep = job.task.build(job.seed, job.cell.disturbed);
    let world = World::new(&ep, &job.realism(), job.seed)?;
    let mut kernel = ManipulationKernel::new(default_kernel_config(world.spec().clone())?, 7)?;
    let mut cloud = PointCloudSoA::with_capacity(8192);
    let t0 = Instant::now();
    world.perceive_into_memory(&mut kernel.mem, &mut cloud);
    let look_ms = t0.elapsed().as_secs_f64() * 1e3;
    let clusters: Vec<([f64; 2], [f64; 2])> = kernel
        .mem
        .clusters
        .iter()
        .map(|c| {
            let at = [c.centroid[0].into(), c.centroid[1].into()];
            (at, sides(c.half_extents.map(f64::from)))
        })
        .collect();
    let things = world.loose_things();
    let seen = things
        .iter()
        .filter(|(at, half)| {
            let want = sides(*half);
            clusters.iter().any(|(c, has)| {
                (c[0] - at[0]).hypot(c[1] - at[1]) < CENTRE_TOL_M
                    && (0..2).all(|i| 2.0 * (want[i] - has[i]).abs() < SIZE_TOL_M)
            })
        })
        .count();
    Ok(Eyes {
        things: things.len(),
        seen,
        clusters: clusters.len(),
        look_ms,
    })
}

/// The two larger half sizes: the third one is often hidden.
fn sides(half: [f64; 3]) -> [f64; 2] {
    let mut h = half;
    h.sort_by(|a, b| b.total_cmp(a));
    [h[0], h[1]]
}
