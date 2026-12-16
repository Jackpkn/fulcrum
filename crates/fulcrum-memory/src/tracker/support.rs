//! Preserve a stationary support when a released item joins its depth component.
use super::{ClusterObservation, TAG_CONTAINER, TAG_RELEASE_PENDING, TagObservation};

pub(super) fn confirmed(tag: &TagObservation, c: &ClusterObservation) -> bool {
    if tag.flags & (TAG_CONTAINER | TAG_RELEASE_PENDING) != TAG_CONTAINER {
        return false;
    }
    let base = tag.pos[2] - tag.half_extents[2];
    let observed = c.centroid[2] - c.half_extents[2];
    // The composite can grow upward. Its underside and footprint must persist.
    (base - observed).abs() < 0.008
        && (0..2).all(|i| {
            let extent = tag.half_extents[i];
            extent > 0.
                && (c.centroid[i] - tag.pos[i]).abs() < extent * 0.25
                && (0.8..=1.2).contains(&(c.half_extents[i] / extent))
        })
}
