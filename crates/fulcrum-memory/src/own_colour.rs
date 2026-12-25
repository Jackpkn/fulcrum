//! Does a place still show the colour of the thing that is believed to be there?
//!
//! Depth alone cannot tell a thing from what lay below it: points still fill the place after a person took the thing
//! away. The average colour of a body cannot tell either, since shadows and neighbours are mixed into it. But a thing
//! that is in view shows its colour somewhere. Where enough is seen and next to nothing has its colour, it is not.

use crate::by_colour::{ColourView, has_hue_of, is_shade_of, points_coloured};
use crate::registry::quat_to_world_to_local_rows;
use crate::tracker::ObservedCluster;
use crate::tracker::assign::colour_of;
use crate::twins::Twins;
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
/// Its own points may be measured this far outside of its box (m). Farther off is another thing.
const FRINGE_M: f32 = 0.02;
/// A colour that is seen on this many times more elsewhere, like that of the table, tells nothing.
const EVERYWHERE: usize = 10;
/// What lies below a thing is looked for this far within its outline (m), so that neighbours do not count.
const WITHIN_M: f32 = 0.003;
/// The thing and what it lies on meet: no more than this lies between their colours (m).
const SEAM_M: f32 = 0.016;
/// Nothing is thinner than this (m).
const THINNEST_M: f32 = 0.006;

/// Points of one picture, all of them and those with the colour of each thing.
#[derive(Default)]
pub struct OwnColours {
    all: Vec<[f32; 3]>,
    own: Vec<(ObjectKey, Vec<[f32; 3]>)>,
    /// Things whose colour was seen at their place.
    certain: Vec<ObjectKey>,
    /// Things that hung from the hand once: since then it is known how far down they reach.
    lifted: Vec<ObjectKey>,
    twins: Twins,
}

/// The points in the order that `inside` needs.
fn in_order(mut points: Vec<[f32; 3]>) -> Vec<[f32; 3]> {
    points.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]));
    points
}

/// How many of the points, which are ordered along x, lie in this box.
fn inside(points: &[[f32; 3]], middle: [f32; 3], quat: [f32; 4], half: [f32; 3]) -> usize {
    those_inside(points, middle, quat, half).count()
}

/// Whether a point lies in this box.
fn is_in(middle: [f32; 3], quat: [f32; 4], half: [f32; 3]) -> impl Fn(&[f32; 3]) -> bool {
    let rows = quat_to_world_to_local_rows(quat);
    move |p| {
        (0..3).all(|r| {
            let along: f32 = (0..3).map(|k| rows[3 * r + k] * (p[k] - middle[k])).sum();
            along.abs() <= half[r]
        })
    }
}

fn those_inside(
    points: &[[f32; 3]],
    middle: [f32; 3],
    quat: [f32; 4],
    half: [f32; 3],
) -> impl Iterator<Item = &[f32; 3]> {
    let reach = half.iter().map(|h| h * h).sum::<f32>().sqrt();
    let from = points.partition_point(|p| p[0] < middle[0] - reach);
    let near = &points[from..];
    let to = near.partition_point(|p| p[0] <= middle[0] + reach);
    let is_in = is_in(middle, quat, half);
    near[..to].iter().filter(move |p| is_in(p))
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

    /// Whether most of what is seen at its place has its colour.
    pub(crate) fn shows(&self, slot: &ObjectSlot) -> bool {
        let share = self.share(slot.key, slot.pos_world, slot.quat_world, slot.half_extents);
        share.is_some_and(|s| s > MOST)
    }

    /// Whether `c` shows nothing of this thing.
    pub(crate) fn is_not(&self, slot: &ObjectSlot, c: &ObservedCluster) -> bool {
        let quat = c.quat.unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let share = self.share(slot.key, c.centroid, quat, c.half_extents);
        self.certain.contains(&slot.key) && share.is_some_and(|s| s < HARDLY_ANY)
    }

    /// Whether `c` had the colour of this thing already while the thing was seen somewhere else.
    pub(crate) fn is_twin(&self, slot: &ObjectSlot, c: &ObservedCluster) -> bool {
        let Some((_, own)) = self.own.iter().find(|(k, _)| *k == slot.key) else {
            return false;
        };
        let quat = c.quat.unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let seen: Vec<_> = those_inside(own, c.centroid, quat, c.half_extents)
            .copied()
            .collect();
        self.twins.is_one(slot.key, &seen)
    }

    /// Remember what has the colour of a thing that is in view at its place, and is not there.
    fn note_twins(&mut self, slots: &[ObjectSlot]) {
        let elsewhere: Vec<_> = slots
            .iter()
            .filter(|s| s.visibility == VisibilityState::Visible as u8)
            .filter_map(|s| {
                let (_, own) = self.own.iter().find(|(k, _)| *k == s.key)?;
                let (at, turn) = (s.pos_world, s.quat_world);
                let shown = inside(own, at, turn, s.half_extents);
                let is_itself = is_in(at, turn, s.half_extents.map(|h| h + FRINGE_M));
                let others = || own.iter().filter(|p| !is_itself(p));
                let tells = shown >= FEWEST && others().count() < EVERYWHERE * shown;
                tells.then(|| (s.key, others().copied().collect()))
            })
            .collect();
        self.twins.retain(|k| slots.iter().any(|s| s.key == k));
        self.twins.note(&elsewhere, &self.all);
    }

    fn note_lifted(&mut self, slots: &[ObjectSlot]) {
        self.lifted.retain(|k| slots.iter().any(|s| s.key == *k));
        for s in slots {
            let held = s.visibility == VisibilityState::HeldByGripper as u8;
            if held && !self.lifted.contains(&s.key) {
                self.lifted.push(s.key);
            }
        }
    }

    /// How far down a thing reaches if its colour ends within its box and another one begins there: what is below is
    /// what it lies on. Whoever pointed at it saw its top only, and it was believed to reach down to the ground.
    /// If its colour goes past its middle nothing is concluded: a thing may have two colours, like a plug with metal
    /// prongs. The hand grips it in the middle, and how far down it reaches shows as soon as it hangs from the hand.
    /// `own` are all points that may have its colour, however dark.
    fn end_of(&self, slot: &ObjectSlot, own: &[[f32; 3]]) -> Option<f32> {
        let ([x, y, z], [a, b, h]) = (slot.pos_world, slot.half_extents);
        let half = [a - WITHIN_M, b - WITHIN_M, h];
        let lowest = those_inside(own, [x, y, z], slot.quat_world, slot.half_extents)
            .map(|p| p[2])
            .fold(f32::MAX, f32::min);
        let below: Vec<f32> = those_inside(&self.all, [x, y, z], slot.quat_world, half)
            .map(|p| p[2])
            .filter(|z| *z < lowest)
            .collect();
        let end = below.iter().copied().fold(f32::MIN, f32::max);
        let found =
            below.len() >= FEWEST && lowest - end < SEAM_M && end > z && end < z + h - THINNEST_M;
        found.then_some(end)
    }

    /// The next picture. What was certain stays so.
    fn next(self, all: Vec<[f32; 3]>, own: Vec<(ObjectKey, Vec<[f32; 3]>)>) -> Self {
        Self {
            all: in_order(all),
            own: own.into_iter().map(|(k, p)| (k, in_order(p))).collect(),
            certain: self.certain,
            lifted: self.lifted,
            twins: self.twins,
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
            if self.shows(s) && !self.certain.contains(&s.key) {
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
        colours.note_twins(slots);
        colours.note_lifted(slots);
        let ends: Vec<_> = slots
            .iter()
            .filter(|s| s.visibility == VisibilityState::Visible as u8 && s.is_container == 0)
            .filter(|s| !colours.lifted.contains(&s.key))
            .filter_map(|s| {
                let (_, own) = colours.own.iter().find(|(k, _)| *k == s.key)?;
                // First with what certainly has its colour, which is at hand.
                colours.end_of(s, own)?;
                let colour = colour_of(&s.visual_sig)?;
                let own = points_coloured(views, |c| has_hue_of(c, colour), EVERY, robot, cfg);
                Some((s.key, colours.end_of(s, &in_order(own))?))
            })
            .collect();
        for (key, end) in ends {
            self.end_at(key, end);
        }
        self.colours = colours;
    }

    /// A thing reaches no lower than `end`. Its top stays where it is.
    fn end_at(&mut self, key: ObjectKey, end: f32) {
        if let Some(slot) = self.objects.get_mut(key) {
            let top = slot.pos_world[2] + slot.half_extents[2];
            slot.pos_world[2] = 0.5 * (top + end);
            slot.half_extents[2] = 0.5 * (top - end);
            self.settled.forget(key);
        }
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
        assert!(after(60, 40).shows(&thing()) && !after(60, 10).shows(&thing()));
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

    /// Points on the sides of a column, from `lo` to `hi`.
    fn column(lo: f32, hi: f32) -> Vec<[f32; 3]> {
        let n = ((hi - lo) / 0.004) as usize;
        (0..=n)
            .flat_map(|k| [-0.015, 0.0, 0.015].map(|y| [0.485, y, lo + 0.004 * k as f32]))
            .collect()
    }

    #[test]
    fn a_thing_ends_where_the_colour_of_another_begins() {
        // Believed to stand on the table: a slab of 2 cm on a block of 6 cm.
        let tall = ObjectSlot {
            pos_world: [0.5, 0.0, 0.04],
            half_extents: [0.02, 0.02, 0.04],
            ..thing()
        };
        let (block, slab) = (column(0.002, 0.058), column(0.062, 0.08));
        let end = |below: &[[f32; 3]], own: &[[f32; 3]]| {
            let all = in_order([below, own].concat());
            let c = OwnColours::default().next(all, Vec::new());
            c.end_of(&tall, &in_order(own.to_vec()))
        };
        let seen = end(&block, &slab).expect("two colours");
        assert!((seen - 0.058).abs() < 0.005, "{seen}");
        assert_eq!(end(&[], &column(0.002, 0.08)), None, "one colour");
        let (prongs, plug) = (column(0.002, 0.022), column(0.026, 0.08));
        assert_eq!(end(&prongs, &plug), None, "a thing of two colours");
        assert_eq!(end(&[], &slab), None, "nobody sees what is below");
        let stray = &block[block.len() - 5..];
        assert_eq!(end(stray, &slab), None, "a few stray points");
    }

    #[test]
    fn an_equal_thing_seen_beside_it_is_not_the_lost_one() {
        let key = thing().key;
        let both = [patch(0.5, 50), patch(0.7, 50)].concat();
        let mut c = OwnColours::default();
        let there = ObjectSlot {
            visibility: VisibilityState::Visible as u8,
            ..thing()
        };
        for _ in 0..10 {
            c = c.next(both.clone(), vec![(key, both.clone())]);
            c.note_twins(&[there]);
        }
        assert!(c.is_twin(&thing(), &body(0.7)));
        assert!(!c.is_twin(&thing(), &body(0.5)), "its own place");
        let new = [both, patch(0.3, 50)].concat();
        let c = c.next(new.clone(), vec![(key, new)]);
        assert!(!c.is_twin(&thing(), &body(0.3)), "it was not there before");

        // A white thing on a white table.
        let table = [patch(0.5, 50), patch(0.7, 600)].concat();
        let mut c = OwnColours::default();
        for _ in 0..10 {
            c = c.next(table.clone(), vec![(key, table.clone())]);
            c.note_twins(&[there]);
        }
        assert!(!c.is_twin(&thing(), &body(0.7)));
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
