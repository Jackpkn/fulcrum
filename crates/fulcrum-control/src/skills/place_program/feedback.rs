//! Measured feedback only. A jaw opening is necessary but does not prove detachment.
use super::TagView;

pub(super) fn opened(width: f64, capacity: f64) -> bool {
    capacity.is_finite() && capacity > 0. && width.is_finite() && width >= 0.90 * capacity
}

pub(super) fn stable(first: [[f64; 3]; 2], source: &TagView, target: &TagView) -> bool {
    first.iter().zip([source, target]).all(|(prev, tag)| {
        let tolerance = (0.20 * tag.half_extents[0].min(tag.half_extents[1])).clamp(0.003, 0.010);
        prev.iter()
            .zip(tag.pos_world)
            .map(|(p, q)| (p - q).powi(2))
            .sum::<f64>()
            <= tolerance.powi(2)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pinched_and_missing_jaw_feedback_fail_closed() {
        assert!(!opened(0.03, 0.08));
        assert!(!opened(f64::NAN, 0.08));
        assert!(!opened(0., 0.));
        assert!(opened(0.078, 0.08));
    }
    #[test]
    fn support_and_payload_must_both_settle() {
        let mut obj = TagView {
            pos_world: [0.; 3],
            half_extents: [0.03; 3],
            visibility: Some("Visible".into()),
        };
        let before = [obj.pos_world; 2];
        let other = obj.clone();
        obj.pos_world[0] = 0.002;
        assert!(stable(before, &obj, &other));
        obj.pos_world[0] = 0.02;
        assert!(!stable(before, &obj, &other));
        assert!(!stable(before, &other, &obj));
    }
}
