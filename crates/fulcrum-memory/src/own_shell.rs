//! Pieces of the robot that the camera shows beside where the robot believes itself to be.
//!
//! The arm is cut out of every picture with a margin. A camera that is a little off still leaves thin slices of the
//! arm standing in the air next to it, and an arm that takes them for obstacles cannot move any more. Nothing
//! floats: a small piece high in the air, all of it close to the arm and touching nothing else, is the arm. Anything
//! that reaches farther out, stands on something or is near the fingers stays an obstacle.

use crate::transparent::point_capsule_distance;
use fulcrum_simd::{CapsuleSetSoA, PointCloudSoA};
use std::collections::{HashMap, HashSet};

/// The whole piece lies this close to the arm (m).
const CLOSE_M: f32 = 0.035;
/// Lower than this over the table it may stand on something (m).
const HIGH_M: f32 = 0.12;
/// Pieces nearer to each other than one to two of these belong together (m).
const CELL_M: f32 = 0.015;

type Cell = (i32, i32, i32);

fn cell(p: [f32; 3]) -> Cell {
    let c = p.map(|v| (v / CELL_M).floor() as i32);
    (c[0], c[1], c[2])
}

fn is_beside_arm(p: [f32; 3], robot: &CapsuleSetSoA) -> bool {
    let distance = |c: usize| {
        point_capsule_distance(
            p,
            [robot.ax[c], robot.ay[c], robot.az[c]],
            [robot.bx[c], robot.by[c], robot.bz[c]],
            robot.rad[c],
        )
    };
    let close = |fingers: bool| {
        (0..robot.len()).any(|c| (robot.is_finger[c] != 0) == fingers && distance(c) < CLOSE_M)
    };
    close(false) && !close(true)
}

/// Remove such pieces from the cloud.
pub fn drop_own_shell(cloud: &mut PointCloudSoA, robot: &CapsuleSetSoA, table_z: f32) {
    let points: Vec<[f32; 3]> = (0..cloud.len())
        .map(|i| [cloud.x[i], cloud.y[i], cloud.z[i]])
        .collect();
    // Whether everything in a cell could be the arm.
    let mut cells: HashMap<Cell, bool> = HashMap::new();
    for &p in &points {
        let own = p[2] > table_z + HIGH_M && is_beside_arm(p, robot);
        *cells.entry(cell(p)).or_insert(true) &= own;
    }
    let mut done: HashSet<Cell> = HashSet::new();
    let mut shell: HashSet<Cell> = HashSet::new();
    for (&start, &own) in &cells {
        if !own || !done.insert(start) {
            continue;
        }
        let mut piece = vec![start];
        let mut alone = true;
        let mut next = 0;
        while next < piece.len() {
            let (x, y, z) = piece[next];
            next += 1;
            for n in (0..27).map(|i| (x + i % 3 - 1, y + i / 3 % 3 - 1, z + i / 9 - 1)) {
                match cells.get(&n) {
                    Some(true) if done.insert(n) => piece.push(n),
                    Some(false) => alone = false,
                    _ => {}
                }
            }
        }
        if alone {
            shell.extend(piece);
        }
    }
    if shell.is_empty() {
        return;
    }
    cloud.clear();
    for p in points.into_iter().filter(|p| !shell.contains(&cell(*p))) {
        cloud.push(p);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An upright arm at x = 0.4 with fingers below it.
    fn arm() -> CapsuleSetSoA {
        let mut c = CapsuleSetSoA::default();
        c.push_tagged([0.4, 0.0, 0.3], [0.4, 0.0, 0.6], 0.05, 1, false);
        c.push_tagged([0.4, 0.0, 0.2], [0.4, 0.0, 0.25], 0.01, 2, true);
        c
    }

    fn left(points: &[[f32; 3]]) -> usize {
        let mut cloud = PointCloudSoA::default();
        points.iter().for_each(|p| cloud.push(*p));
        drop_own_shell(&mut cloud, &arm(), 0.0);
        cloud.len()
    }

    #[test]
    fn a_slice_beside_the_arm_is_the_arm() {
        assert_eq!(
            left(&[[0.47, 0.0, 0.40], [0.47, 0.005, 0.41], [0.475, 0.0, 0.42]]),
            0
        );
    }

    #[test]
    fn what_reaches_farther_out_is_not() {
        // A person's hand that comes near the arm.
        let hand: Vec<[f32; 3]> = (0..12)
            .map(|i| [0.47 + 0.01 * i as f32, 0.0, 0.4])
            .collect();
        assert_eq!(left(&hand), hand.len());
    }

    #[test]
    fn low_things_and_things_in_the_fingers_stay() {
        assert_eq!(left(&[[0.47, 0.0, 0.05], [0.42, 0.0, 0.22]]), 2);
    }
}
