//! Contact must settle on both fingers before transport begins.
pub(super) fn balanced(pads: [f64; 2], target: f64) -> bool {
    let low = pads[0].min(pads[1]);
    let high = pads[0].max(pads[1]);
    pads.iter().all(|f| f.is_finite())
        && low > target * 0.4
        && high <= 1.6 * target
        && high - low <= 0.65 * target
}

#[test]
fn reject_one_sided_or_excessive_pinch() {
    assert!(balanced([0.71, 0.68], 0.7));
    assert!(!balanced([0.3, 1.0], 0.7));
    assert!(!balanced([1.9, 1.8], 0.7));
    assert!(!balanced([f64::NAN, 0.7], 0.7));
}
