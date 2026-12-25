//! Does a place still show the colour of the thing that is believed to be there?
//!
//! Depth alone cannot tell a thing from what lay below it: points still fill the place after a person took the thing
//! away. The average colour of a body cannot tell either, since shadows and neighbours are mixed into it. But a thing
//! that is in view shows its colour somewhere. Where enough is seen and next to nothing has its colour, it is not.

use crate::by_colour::{ColourView, has_hue_of, is_shade_of, points_coloured};
use crate::registry::quat_to_world_to_local_rows;
use crate::tracker::ObservedCluster;
use crate::tracker::assign::colour_of;
use crate::{DepthPerceptionConfig, WorldMemory};
use fulcrum_simd::CapsuleSetSoA;
use fulcrum_types::{ObjectKey, ObjectSlot, VisibilityState};

/// Fewer coloured points than this show nothing either way.
const FEWEST: usize = 12;
/// One pixel of so many in a row is enough to tell shares.
const EVERY: i32 = 2;
/// A thing in view shows its colour on more than this share of what is seen at its place.
const HARDLY_ANY: f32 = 0.05;
/// Its colour is known for certain once this share of its place has shown it.
const MOST: f32 = 0.5;

/// Points of one picture, all of them and those with the colour of each thing.
#[derive(Default)]
pub struct OwnColours {
    all: Vec<[f32; 3]>,
    own: Vec<(ObjectKey, Vec<[f32; 3]>)>,
    /// Things whose colour was seen at their place.
    certain: Vec<ObjectKey>,
}

/// The points in the order that `inside` needs.
fn in_order(mut points: Vec<[f32; 3]>) -> Vec<[f32; 3]> {
    points.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
    points
}

/// How many of the points, which are ordered along x, lie in this box.
fn inside(points: &[[f32; 3]], middle: [f32; 3], quat: [f32; 4], half: [f32; 3]) -> usize {
    let rows = quat_to_world_to_local_rows(quat);
    let is_in = |p: &&[f32; 3]| {
        (0..3).all(|r| {
            let along: f32 = (0..3).map(|k| rows[3 * r + k] * (p[k] - middle[k])).sum();
            along.abs() <= half[r]
        })
    };
    let reach = half.iter().map(|h| h * h).sum::<f32>().sqrt();
    let from = points.partition_point(|p| p[0] < middle[0] - reach);
    let near = &points[from..];
    let to = near.partition_point(|p| p[0] <= middle[0] + reach);
    near[..to].iter().filter(is_in).count()
}

impl OwnColours {
    /// Share of what is seen in this box that has the colour of `key`, if enough is seen.
    fn share(
        &self,
        key: ObjectKey,
        middle: [f32; 3],
        quat: [f32; 4],
        half: [f32; 3],
    ) -> Option<f32> {
        let (_, own) = self.own.iter().find(|(k, _)| *k == key)?;
        let all = inside(&self.all, middle, quat, half);
        (all >= FEWEST).then(|| inside(own, middle, quat, half) as f32 / all as f32)
    }

    /// Whether its place shows something else, or nothing at all although it is `in_view`.
    pub(crate) fn is_gone(&self, slot: &ObjectSlot, in_view: bool) -> bool {
        let (at, turn, half) = (slot.pos_world, slot.quat_world, slot.half_extents);
        let bare = || {
            let own = self.own.iter().find(|(k, _)| *k == slot.key);
            in_view && own.is_some_and(|(_, own)| inside(own, at, turn, half) == 0)
        };
        let share = self.share(slot.key, at, turn, half);
        self.certain.contains(&slot.key) && share.map_or_else(bare, |s| s < HARDLY_ANY)
    }

    /// Whether `c` shows nothing of this thing.
    pub(crate) fn is_not(&self, slot: &ObjectSlot, c: &ObservedCluster) -> bool {
        let quat = c.quat.unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let share = self.share(slot.key, c.centroid, quat, c.half_extents);
        self.certain.contains(&slot.key) && share.is_some_and(|s| s < HARDLY_ANY)
    }

    /// The next picture. What was certain stays so.
    fn next(self, all: Vec<[f32; 3]>, own: Vec<(ObjectKey, Vec<[f32; 3]>)>) -> Self {
        Self {
            all: in_order(all),
            own: own.into_iter().map(|(k, p)| (k, in_order(p))).collect(),
            certain: self.certain,
        }
    }

    /// The picture is used up; only what is certain is kept.
    pub(crate) fn end_picture(&mut self) {
        self.all.clear();
        self.own.clear();
    }

    /// Learn which colours are certain from things that are where they are believed to be.
    fn confirm(&mut self, slots: &[ObjectSlot]) {
        for s in slots {
            let share = self.share(s.key, s.pos_world, s.quat_world, s.half_extents);
            if share.is_some_and(|v| v > MOST) && !self.certain.contains(&s.key) {
                self.certain.push(s.key);
            }
        }
    }
}

impl WorldMemory {
    /// Tell the next `tick` what has which colour. Without this, colours are compared on average only.
    pub fn note_colours(
        &mut self,
        views: &[ColourView<'_>],
        robot: &CapsuleSetSoA,
        cfg: &DepthPerceptionConfig,
    ) {
        let slots = self.objects.active_slots();
        let held = VisibilityState::HeldByGripper as u8;
        let own: Vec<_> = slots
            .iter()
            .filter(|s| s.visibility != held)
            .filter_map(|s| Some((s.key, colour_of(&s.visual_sig)?)))
            .map(|(key, colour)| {
                // The dark proves no colour.
                let sure = self.colours.certain.contains(&key);
                let fits = |c| {
                    if sure {
                        has_hue_of(c, colour)
                    } else {
                        is_shade_of(c, colour)
                    }
                };
                (key, points_coloured(views, fits, EVERY, robot, cfg))
            })
            .collect();
        let all = match own.is_empty() {
            true => Vec::new(),
            false => points_coloured(views, |_| true, EVERY, robot, cfg),
        };
        let mut colours = std::mem::take(&mut self.colours).next(all, own);
        // In the hand a thing may be turned, and shows another side afterwards.
        let free = |k: &ObjectKey| slots.iter().any(|s| s.key == *k && s.visibility != held);
        colours.certain.retain(free);
        colours.confirm(slots);
        self.colours = colours;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HALF: [f32; 3] = [0.02; 3];

    fn thing() -> ObjectSlot {
        ObjectSlot {
            key: ObjectKey::from_label("thing", 1),
            pos_world: [0.5, 0.0, 0.06],
            half_extents: HALF,
            quat_world: [1.0, 0.0, 0.0, 0.0],
            ..Default::default()
        }
    }

    fn body(x: f32) -> ObservedCluster {
        ObservedCluster {
            centroid: [x, 0.0, 0.06],
            half_extents: HALF,
            quat: None,
            point_count: 100,
            mean_rgb: None,
        }
    }

    fn patch(x: f32, n: usize) -> Vec<[f32; 3]> {
        (0..n)
            .map(|i| [x - 0.018 + 0.036 * i as f32 / n as f32, 0.0, 0.07])
            .collect()
    }

    /// The thing was seen, then a picture with these points at its place, `own` of them in its colour.
    fn after(all: usize, own: usize) -> OwnColours {
        let key = thing().key;
        let mut c = OwnColours::default().next(patch(0.5, 60), vec![(key, patch(0.5, 50))]);
        c.confirm(&[thing()]);
        c.next(patch(0.5, all), vec![(key, patch(0.5, own))])
    }

    #[test]
    fn a_place_without_its_colour_does_not_show_the_thing() {
        assert!(after(60, 0).is_gone(&thing(), false));
        assert!(after(60, 0).is_not(&thing(), &body(0.5)));
    }

    #[test]
    fn a_shaded_or_half_hidden_thing_is_still_there() {
        assert!(!after(60, 10).is_gone(&thing(), true));
        assert!(!after(60, 10).is_not(&thing(), &body(0.5)));
    }

    #[test]
    fn what_is_out_of_view_says_nothing() {
        assert!(!after(10, 0).is_gone(&thing(), false));
        assert!(!after(60, 0).is_not(&thing(), &body(0.8)));
    }

    /// A few stray points are left of it.
    #[test]
    fn an_empty_place_in_view_is_empty() {
        assert!(after(10, 0).is_gone(&thing(), true));
        assert!(!after(10, 5).is_gone(&thing(), true));
    }

    /// Its colour was measured wrongly, or it has several: nothing follows from not seeing it.
    #[test]
    fn a_colour_never_seen_at_its_place_is_no_evidence() {
        let own = vec![(thing().key, Vec::new())];
        let mut c = OwnColours::default().next(patch(0.5, 60), own);
        c.confirm(&[thing()]);
        assert!(!c.is_gone(&thing(), true));
    }
}
