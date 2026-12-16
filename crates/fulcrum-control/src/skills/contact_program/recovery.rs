//! Only retreat along an already traversed approach with the fingers open.
use super::{PULL_STANDOFF_M, V3, dot, scale, sub};

pub(super) fn axial_stall(delta: V3, axis: V3, jaw_span: f64) -> bool {
    let shortfall = dot(delta, axis);
    let lateral = sub(delta, scale(axis, shortfall));
    // A sideways miss needs new perception. Never widen the grasp tolerance.
    shortfall > 0.0
        && shortfall < PULL_STANDOFF_M.min(jaw_span * 0.5)
        && dot(lateral, lateral).sqrt() < 0.006
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_near_axial_miss_allows_a_new_angle() {
        let axis = [0., 1., 0.];
        assert!(axial_stall([0.003, 0.02, 0.002], axis, 0.08));
        for miss in [
            [0.02, 0.02, 0.],
            [0., -0.01, 0.],
            [0., 0.06, 0.],
            [f64::NAN, 0., 0.],
        ] {
            assert!(!axial_stall(miss, axis, 0.08));
        }
    }
}
