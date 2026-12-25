//! Things that the robot's own arm covers in the pictures.
//!
//! The arm and a margin round it are cut out of every picture. What stands behind or right beside it shows only in
//! part, picture after picture the same part, and looks smaller than it is. Where the arm is, the robot knows.

use crate::registry::rotate_vec_by_quat;
use fulcrum_simd::{CapsuleSetSoA, DepthCameraSpec, seg_seg_dist_sq};
use fulcrum_types::ObjectSlot;

/// Whether no camera has a free view of the whole top of `slot`. `pad_m` is the margin that is cut out with the arm.
pub(crate) fn is_behind_arm<'a>(
    slot: &ObjectSlot,
    cameras: impl Iterator<Item = &'a DepthCameraSpec>,
    robot: &CapsuleSetSoA,
    pad_m: f32,
) -> bool {
    let [hx, hy, hz] = slot.half_extents;
    let corners = [[hx, hy], [hx, -hy], [-hx, hy], [-hx, -hy]].map(|[x, y]| {
        let off = rotate_vec_by_quat(slot.quat_world, [x, y, hz]);
        [0, 1, 2].map(|k| slot.pos_world[k] + off[k])
    });
    let is_cut_off = |from: [f32; 3], to: [f32; 3]| {
        (0..robot.len()).any(|c| {
            let a = [robot.ax[c], robot.ay[c], robot.az[c]];
            let b = [robot.bx[c], robot.by[c], robot.bz[c]];
            seg_seg_dist_sq(from, to, a, b) < (robot.rad[c] + pad_m).powi(2)
        })
    };
    let mut cameras = cameras.peekable();
    cameras.peek().is_some()
        && cameras.all(|cam| corners.iter().any(|&p| is_cut_off(cam.cam_pos, p)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera(x: f32) -> DepthCameraSpec {
        DepthCameraSpec {
            width: 640,
            height: 480,
            stride_px: 1,
            fx: 600.0,
            fy: 600.0,
            cx: 320.0,
            cy: 240.0,
            z_sign: -1.0,
            cam_rot: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            cam_pos: [x, 0.0, 1.0],
        }
    }

    fn hidden_by_hand_at(x: f32, cameras: &[DepthCameraSpec]) -> bool {
        let slot = ObjectSlot {
            pos_world: [0.5, 0.0, 0.036],
            half_extents: [0.021, 0.021, 0.036],
            quat_world: [1.0, 0.0, 0.0, 0.0],
            ..Default::default()
        };
        let mut hand = CapsuleSetSoA::default();
        hand.push_tagged([x, -0.1, 0.2], [x, 0.1, 0.2], 0.04, 0, false);
        is_behind_arm(&slot, cameras.iter(), &hand, 0.02)
    }

    #[test]
    fn a_hand_over_a_thing_hides_a_part_of_it() {
        assert!(hidden_by_hand_at(0.5, &[camera(0.5)]));
        // It covers one edge.
        assert!(hidden_by_hand_at(0.56, &[camera(0.5)]));
    }

    #[test]
    fn a_hand_elsewhere_hides_nothing() {
        assert!(!hidden_by_hand_at(0.7, &[camera(0.5)]));
    }

    #[test]
    fn one_free_view_is_enough() {
        assert!(!hidden_by_hand_at(0.5, &[camera(0.5), camera(1.5)]));
    }

    #[test]
    fn without_cameras_nothing_is_known_to_be_hidden() {
        assert!(!hidden_by_hand_at(0.5, &[]));
    }
}
