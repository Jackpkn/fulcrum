//! Which thing is which, decided for the whole scene at once.
//!
//! Every known thing gets one cluster of the picture or none ("hidden", "gone"), and no cluster is given twice. The
//! cheapest way to explain the whole picture is taken: costs grow with the distance from where a thing should be
//! by now, and with every difference in size and colour. An object nobody claims costs something too, because
//! things do not appear from nothing. A pairing is believed only if doing without it is clearly worse; two things
//! that could be swapped stay undecided.

use super::partial::is_full_view;
use super::{ObservedCluster, compute_visual_signature, sort3_extents_desc};
use crate::own_colour::OwnColours;
use fulcrum_types::{ObjectKey, ObjectSlot, VisibilityState};

/// Distance (m) that costs 1 for a thing seen a moment ago, and its growth while it is out of view (m/s).
const PLACE_M: f32 = 0.008;
const DRIFT_M_S: f32 = 0.02;
/// After this long (s) nothing more is gained: a place far away stays far away.
const DRIFT_S: f32 = 1.0;
/// Being somewhere else entirely, as after a person moved it.
const ELSEWHERE: f32 = 7.5;
/// Size differences up to `SIZE_FREE_M` are measuring errors; each further `SIZE_M` costs 1.
const SIZE_FREE_M: f32 = 0.002;
const SIZE_M: f32 = 0.002;
/// A view of a part costs this much.
const PARTIAL: f32 = 1.0;
/// Colour difference (root of summed squares, channels 0 to 1) that is noise, and what each further one costs.
const HUE_FREE: f32 = 0.08;
const HUE: f32 = 0.06;
/// The hand and its shadow turn a colour grey, a difference up to this. More than that is another thing's colour.
const SHADED: f32 = 0.5;
const HUE_BEYOND: f32 = 0.025;
/// From here on a colour is certainly wrong, and more makes no difference.
const OTHER_HUE: f32 = 9.0;
const WRONG_HUE: f32 = 14.0;
/// Somewhere else nothing but its looks speaks for a thing, so a difference in colour counts this much more there.
const HUE_ELSEWHERE: f32 = 3.0;
/// The colour of a thing that is certainly the right one differs by no more than this cost.
const SAME_HUE: f32 = 1.5;
/// Out of view for a reason, just missing, or missing for a while although its place is in plain view.
const HIDDEN: f32 = 3.0;
const MISSING: f32 = 5.6;
const GONE: f32 = 8.0;
/// An object in the picture that no known thing explains.
const UNEXPLAINED: f32 = 5.0;
/// How much worse the picture must be explained without a pairing.
const CLEARLY: f32 = 1.0;
const NEVER: f32 = 1e6;
/// So long a thing must be missed at a place in plain view before it counts as gone from there (ns).
const MISSED_NS: u64 = 300_000_000;

/// The picture that is being explained.
pub(super) struct View<'a> {
    /// Points this far outside a thing's box still count as the thing (m).
    pub pad_m: f32,
    /// Things that something may hide, if the view is known.
    pub hidden: Option<&'a [ObjectKey]>,
    pub colours: &'a OwnColours,
    pub now_ns: u64,
}

impl View<'_> {
    /// Whether the cameras can see the place of `slot`.
    pub fn shows_place_of(&self, slot: &ObjectSlot) -> bool {
        self.hidden.is_some_and(|h| !h.contains(&slot.key))
    }
}

/// How well a thing's place is in view.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Unseen {
    Hidden,
    Missing,
    Gone,
}

impl Unseen {
    fn cost(self) -> f32 {
        match self {
            Self::Hidden => HIDDEN,
            Self::Missing => MISSING,
            Self::Gone => GONE,
        }
    }
}

/// One thing that is looked for. Its place is where it should be by now.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sought {
    pub slot: ObjectSlot,
    pub unseen: Unseen,
    /// Time since it was seen (s).
    pub age_s: f32,
}

impl Sought {
    /// `there`: some points still lie at its place. In plain view a thing shows as more than stray points.
    pub fn new(
        slot: &ObjectSlot,
        there: bool,
        clusters: &[ObservedCluster],
        view: &View<'_>,
    ) -> Self {
        let hidden = view.hidden.unwrap_or(&[]).contains(&slot.key);
        let merged = || {
            clusters
                .iter()
                .any(|c| covers(c, slot) || is_part_of(slot, c))
        };
        let there = there && (view.hidden.is_none() || merged());
        let age = view.now_ns.saturating_sub(slot.last_seen_ns);
        let lost = slot.visibility == VisibilityState::TrackingLost as u8;
        let shown = clusters.iter().any(|c| shows(c, slot));
        let unseen = if shown {
            // Whoever says that this is another thing must explain where this one went.
            Unseen::Gone
        } else if !lost && (there || hidden) {
            Unseen::Hidden
        } else if lost || age > MISSED_NS {
            Unseen::Gone
        } else {
            Unseen::Missing
        };
        Self {
            slot: *slot,
            unseen,
            age_s: age as f32 * 1e-9,
        }
    }
}

/// Whether `c` certainly has the colour of `slot`, if that has one.
pub(super) fn looks_right(slot: &ObjectSlot, c: &ObservedCluster) -> bool {
    let comparable = c.mean_rgb.is_some() || colour_of(&slot.visual_sig).is_none();
    comparable && hue_cost(slot, c) < SAME_HUE
}

/// Whether `c` looks like `slot`, whole and at its place.
fn shows(c: &ObservedCluster, slot: &ObjectSlot) -> bool {
    distance(slot, c) < PLACE_M && size_cost(slot, c, false) < 2.0 && looks_right(slot, c)
}

fn is_finite(c: &ObservedCluster) -> bool {
    let numbers = c.centroid.iter().chain(&c.half_extents);
    numbers
        .chain(c.mean_rgb.iter().flatten())
        .all(|v| v.is_finite())
}

/// Whether `c` is a piece of `slot`, or `slot` together with what it touches. Something of the same size at that
/// place is neither: it must be told what it is. Nor is something smaller of another colour, like a can in a box.
pub(super) fn is_part_of(slot: &ObjectSlot, c: &ObservedCluster) -> bool {
    let [seen, known] = [c.half_extents, slot.half_extents].map(|h| h[0].max(h[1]));
    slot.visibility != VisibilityState::TrackingLost as u8
        && size_cost(slot, c, false) > ELSEWHERE
        && (distance(slot, c) < PLACE_M || covers(c, slot))
        && (seen > known || hue_cost(slot, c) < SAME_HUE)
}

/// Whether `c` is no more than what `slot` stands on would show without it. A thing reaches above its support by at
/// least its smallest size, however it lies; a cluster that stays below half of that is no sign of it.
pub(crate) fn is_support(slot: &ObjectSlot, c: &ObservedCluster) -> bool {
    let smallest = 2.0 * sort3_extents_desc(slot.half_extents)[2];
    let ground = (slot.pos_world[2] - slot.half_extents[2]).min(c.centroid[2] - c.half_extents[2]);
    c.centroid[2] + c.half_extents[2] - ground < 0.5 * smallest
}

/// The colour of `c` for a thing whose colour is not known yet, if `c` certainly shows it whole at its place.
pub(super) fn first_colour(slot: &ObjectSlot, c: &ObservedCluster) -> Option<[f32; 8]> {
    let rgb = c.mean_rgb?;
    let is_it = colour_of(&slot.visual_sig).is_none()
        && slot.visibility == VisibilityState::Visible as u8
        && distance(slot, c) < PLACE_M
        && is_full_view(slot, c);
    is_it.then(|| compute_visual_signature(c.centroid, slot.half_extents, Some(rgb)))
}

fn covers(c: &ObservedCluster, slot: &ObjectSlot) -> bool {
    (0..3).all(|k| (slot.pos_world[k] - c.centroid[k]).abs() < c.half_extents[k])
}

/// The colour a thing was registered with, if it was seen in colour.
pub(crate) fn colour_of(sig: &[f32; 8]) -> Option<[f32; 3]> {
    let shape_only = (sig[7] - 0.30 * (sig[0] + sig[1] + sig[2])).abs() < 1e-5;
    (!shape_only).then(|| [sig[5], sig[6], sig[7]].map(|c| c / 0.14))
}

fn hue_cost(slot: &ObjectSlot, c: &ObservedCluster) -> f32 {
    let (Some(a), Some(b)) = (colour_of(&slot.visual_sig), c.mean_rgb) else {
        return 0.0;
    };
    let far = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>().sqrt();
    let cost = (far - HUE_FREE).max(0.0) / HUE + (far - SHADED).max(0.0) / HUE_BEYOND;
    cost.min(WRONG_HUE)
}

/// Whether `c` certainly has another colour than `slot`.
pub(crate) fn is_other_colour(slot: &ObjectSlot, c: &ObservedCluster) -> bool {
    hue_cost(slot, c) >= OTHER_HUE
}

/// Whether `slot` must have been carried somewhere else to show as `c`.
pub(super) fn is_elsewhere(slot: &ObjectSlot, c: &ObservedCluster) -> bool {
    distance(slot, c) > slot.half_extents[0].max(slot.half_extents[1])
}

/// Whether `c` shows something else of the same size at the place of `slot`.
pub(super) fn is_replaced(slot: &ObjectSlot, c: &ObservedCluster) -> bool {
    let near = distance(slot, c) < PLACE_M;
    near && is_other_colour(slot, c) && size_cost(slot, c, false) < 2.0
}

/// How far the thing must have moved to show as `c`. A part of it may lie anywhere within it.
fn distance(slot: &ObjectSlot, c: &ObservedCluster) -> f32 {
    let d = [0, 1, 2].map(|k| (c.centroid[k] - slot.pos_world[k]).abs());
    let radius = |h: [f32; 3]| h[0].hypot(h[1]);
    let flat = d[0].hypot(d[1]) - (radius(slot.half_extents) - radius(c.half_extents)).max(0.0);
    let up = d[2] - (slot.half_extents[2] - c.half_extents[2]).max(0.0);
    flat.max(0.0).hypot(up.max(0.0))
}

fn size_cost(slot: &ObjectSlot, c: &ObservedCluster, may_be_partial: bool) -> f32 {
    let known = sort3_extents_desc(slot.half_extents);
    let seen = sort3_extents_desc(c.half_extents);
    let over = |d: f32| (d - SIZE_FREE_M).max(0.0) / SIZE_M;
    let longer: f32 = (0..3).map(|k| over(seen[k] - known[k])).sum();
    let shorter: f32 = (0..3).map(|k| over(known[k] - seen[k])).sum();
    longer
        + if may_be_partial {
            shorter.min(PARTIAL)
        } else {
            shorter
        }
}

fn cost(s: &Sought, c: &ObservedCluster) -> f32 {
    let far = distance(&s.slot, c);
    let place = (far / (PLACE_M + DRIFT_M_S * s.age_s.min(DRIFT_S))).min(ELSEWHERE);
    let whole = place >= 0.5 * ELSEWHERE;
    let weight = if whole { HUE_ELSEWHERE } else { 1.0 };
    place + size_cost(&s.slot, c, !whole) + weight * hue_cost(&s.slot, c)
}

/// The cluster of each thing. `not_it(i, j)` rules out a pairing; `known(j)` tells that a cluster needs no
/// explanation, being a part of a known thing.
pub(super) fn decide(
    things: &[Sought],
    clusters: &[ObservedCluster],
    not_it: impl Fn(usize, usize) -> bool,
    known: impl Fn(usize) -> bool,
) -> Vec<Option<usize>> {
    let n = things.len();
    let left_alone: Vec<f32> = (0..clusters.len())
        .map(|j| if known(j) { 0.0 } else { UNEXPLAINED })
        .collect();
    // Columns: the clusters, then one "not seen" for each thing.
    let mut table = vec![vec![NEVER; clusters.len() + n]; n];
    for (i, s) in things.iter().enumerate() {
        for (j, c) in clusters.iter().enumerate() {
            if c.point_count > 0 && is_finite(c) && !is_support(&s.slot, c) && !not_it(i, j) {
                table[i][j] = cost(s, c) - left_alone[j];
            }
        }
        table[i][clusters.len() + i] = s.unseen.cost();
    }
    let (best, total) = cheapest(&table);
    (0..n)
        .map(|i| {
            let j = best[i];
            if j >= clusters.len() {
                return None;
            }
            let mut without = table.clone();
            without[i][j] = NEVER;
            (cheapest(&without).1 - total > CLEARLY).then_some(j)
        })
        .collect()
}

/// Column for each row with the least total cost, each column at most once (Hungarian method). Needs at least as
/// many columns as rows.
fn cheapest(table: &[Vec<f32>]) -> (Vec<usize>, f32) {
    let n = table.len();
    let m = table.first().map_or(0, Vec::len);
    let (mut row_price, mut col_price) = (vec![0.0f32; n + 1], vec![0.0f32; m + 1]);
    // Row that holds each column; index 0 is a dummy.
    let mut holder = vec![0usize; m + 1];
    for row in 1..=n {
        holder[0] = row;
        let mut at = 0;
        let mut least = vec![f32::INFINITY; m + 1];
        let mut came = vec![0usize; m + 1];
        let mut done = vec![false; m + 1];
        while holder[at] != 0 {
            done[at] = true;
            let r = holder[at];
            let (mut step, mut next) = (f32::INFINITY, 0);
            for j in (1..=m).filter(|&j| !done[j]) {
                let c = table[r - 1][j - 1] - row_price[r] - col_price[j];
                if c < least[j] {
                    (least[j], came[j]) = (c, at);
                }
                if least[j] < step {
                    (step, next) = (least[j], j);
                }
            }
            for j in 0..=m {
                if done[j] {
                    row_price[holder[j]] += step;
                    col_price[j] -= step;
                } else {
                    least[j] -= step;
                }
            }
            at = next;
        }
        while at != 0 {
            holder[at] = holder[came[at]];
            at = came[at];
        }
    }
    let mut chosen = vec![0; n];
    for (j, &r) in holder.iter().enumerate().skip(1).filter(|(_, r)| **r != 0) {
        chosen[r - 1] = j - 1;
    }
    let total = chosen.iter().zip(table).map(|(&j, row)| row[j]).sum();
    (chosen, total)
}

#[cfg(test)]
mod tests {
    use super::super::compute_shape_signature;
    use super::*;
    use fulcrum_types::ObjectKey;

    const CAN: [f32; 3] = [0.021, 0.021, 0.032];
    const RED: [f32; 3] = [0.70, 0.17, 0.17];
    const BLUE: [f32; 3] = [0.17, 0.31, 0.67];
    const GREY: [f32; 3] = [0.41, 0.41, 0.43];

    fn body(x: f32, y: f32, half: [f32; 3], rgb: [f32; 3]) -> ObservedCluster {
        ObservedCluster {
            centroid: [x, y, half[2]],
            half_extents: half,
            quat: None,
            point_count: 100,
            mean_rgb: Some(rgb),
        }
    }

    fn sought(c: ObservedCluster, unseen: Unseen) -> Sought {
        let slot = ObjectSlot {
            key: ObjectKey::from_label("thing", 1),
            pos_world: c.centroid,
            half_extents: c.half_extents,
            visual_sig: compute_visual_signature(c.centroid, c.half_extents, c.mean_rgb),
            ..Default::default()
        };
        Sought {
            slot,
            unseen,
            age_s: 0.07,
        }
    }

    fn all(things: &[Sought], clusters: &[ObservedCluster]) -> Vec<Option<usize>> {
        decide(things, clusters, |_, _| false, |_| false)
    }

    #[test]
    fn neighbours_on_a_belt_keep_their_names() {
        let old = [body(0.55, 0.10, CAN, RED), body(0.55, 0.05, CAN, RED)];
        let new = [body(0.55, 0.045, CAN, RED), body(0.55, 0.095, CAN, RED)];
        let things = old.map(|c| sought(c, Unseen::Hidden));
        assert_eq!(all(&things, &new), [Some(1), Some(0)]);
    }

    #[test]
    fn a_can_already_in_the_box_is_not_the_lost_one() {
        let placed = body(0.335, 0.215, CAN, RED);
        let things = [
            sought(body(0.57, -0.10, CAN, RED), Unseen::Gone),
            sought(placed, Unseen::Hidden),
        ];
        assert_eq!(
            all(&things, &[body(0.345, 0.220, CAN, RED)]),
            [None, Some(0)]
        );
    }

    #[test]
    fn what_is_left_when_all_others_are_accounted_for_is_the_lost_thing() {
        // It was measured too narrow, and has a twin that is in view at its own place.
        let twin = body(0.544, 0.068, CAN, RED);
        let lost = body(0.553, -0.014, [0.015, 0.021, 0.032], RED);
        let things = [sought(lost, Unseen::Gone), sought(twin, Unseen::Hidden)];
        assert_eq!(
            all(&things, &[twin, body(0.552, -0.095, CAN, RED)]),
            [Some(1), Some(0)]
        );
    }

    #[test]
    fn two_that_could_be_it_are_not_guessed_between() {
        let lost = sought(body(0.553, -0.014, CAN, RED), Unseen::Gone);
        let view = [body(0.544, 0.168, CAN, RED), body(0.552, -0.175, CAN, RED)];
        assert_eq!(all(&[lost], &view), [None]);
    }

    #[test]
    fn a_missing_twin_could_be_it_just_as_well() {
        let lost = [body(0.553, -0.014, CAN, RED), body(0.60, 0.30, CAN, RED)];
        let things = lost.map(|c| sought(c, Unseen::Gone));
        assert_eq!(all(&things, &[body(0.40, -0.175, CAN, RED)]), [None, None]);
    }

    #[test]
    fn things_that_changed_places_are_told_apart_by_colour() {
        let (a, b) = (body(0.5, 0.1, CAN, RED), body(0.5, -0.1, CAN, BLUE));
        let things = [sought(a, Unseen::Gone), sought(b, Unseen::Gone)];
        let view = [body(0.5, 0.1, CAN, BLUE), body(0.5, -0.1, CAN, RED)];
        assert!(is_replaced(&things[0].slot, &view[0]));
        assert_eq!(all(&things, &view), [Some(1), Some(0)]);
    }

    /// A can dropped into a box stands before the middle of it. It was taken for a piece of the box, and the robot
    /// went on believing it 2 cm too high.
    #[test]
    fn a_can_is_no_piece_of_the_box_it_stands_in() {
        let grey_box = sought(
            body(0.34, 0.218, [0.061, 0.080, 0.024], GREY),
            Unseen::Hidden,
        );
        let can = |rgb| body(0.342, 0.208, [0.021, 0.021, 0.035], rgb);
        assert!(!is_part_of(&grey_box.slot, &can(BLUE)));
        assert!(is_part_of(&grey_box.slot, &can(GREY)));
        // The box together with what lies in it is of no one colour.
        let both = body(0.345, 0.215, [0.068, 0.084, 0.036], BLUE);
        assert!(is_part_of(&grey_box.slot, &both));
    }

    #[test]
    fn a_shadow_does_not_make_it_another_thing() {
        let block = body(0.558, -0.19, [0.022, 0.022, 0.016], RED);
        let shaded = body(0.556, -0.191, [0.022, 0.023, 0.017], GREY);
        for unseen in [Unseen::Hidden, Unseen::Missing, Unseen::Gone] {
            assert_eq!(all(&[sought(block, unseen)], &[shaded]), [Some(0)]);
        }
    }

    /// A grey box wall was once taken for a red block that had been lost from view.
    #[test]
    fn a_box_wall_is_not_a_lost_block() {
        let lost = sought(body(0.556, -0.26, [0.021, 0.022, 0.016], RED), Unseen::Gone);
        let wall = body(0.317, -0.291, [0.039, 0.018, 0.024], GREY);
        assert_eq!(decide(&[lost], &[wall], |_, _| false, |_| true), [None]);
        assert_eq!(all(&[lost], &[wall]), [None]);
    }

    #[test]
    fn a_part_of_a_thing_at_its_place_is_that_thing() {
        let block = sought(body(0.5, 0.0, [0.04, 0.02, 0.03], RED), Unseen::Hidden);
        let part = body(0.52, 0.0, [0.02, 0.02, 0.03], RED);
        assert_eq!(decide(&[block], &[part], |_, _| false, |_| true), [Some(0)]);
    }

    #[test]
    fn the_cheapest_whole_is_not_the_cheapest_first_choice() {
        let table = [vec![1.0, 2.0, 9.0], vec![1.0, 8.0, 9.0]];
        assert_eq!(cheapest(&table), (vec![1, 0], 3.0));
    }

    #[test]
    fn another_can_of_a_similar_colour_is_not_the_lost_one() {
        let lost = sought(body(0.55, 0.2, CAN, RED), Unseen::Gone);
        let orange = body(0.55, -0.2, CAN, [0.70, 0.40, 0.17]);
        assert_eq!(all(&[lost], &[orange]), [None]);
        assert!(!looks_right(&lost.slot, &orange));
        assert!(looks_right(&lost.slot, &body(0.55, -0.2, CAN, RED)));
        let grey_unknown = ObservedCluster {
            mean_rgb: None,
            ..orange
        };
        assert!(
            !looks_right(&lost.slot, &grey_unknown),
            "its colour was not seen"
        );
    }

    #[test]
    fn a_broken_measurement_is_nothing() {
        let there = sought(body(0.5, 0.0, CAN, RED), Unseen::Hidden);
        let broken = body(f32::NAN, 0.0, CAN, RED);
        assert_eq!(all(&[there], &[broken]), [None]);
    }

    /// Two blocks out of the camera's sight once got their names pinned to patches of the bare belt beside them.
    #[test]
    fn a_patch_of_what_a_thing_stands_on_does_not_show_the_thing() {
        let mut block = sought(
            body(0.538, -0.557, [0.023, 0.022, 0.022], RED),
            Unseen::Gone,
        );
        block.slot.visual_sig = compute_shape_signature([0.0; 3], block.slot.half_extents);
        block.age_s = 0.67;
        let patch = ObservedCluster {
            centroid: [0.550, -0.507, 0.0046],
            ..body(0.0, 0.0, [0.014, 0.014, 0.006], GREY)
        };
        assert_eq!(all(&[block], &[patch]), [None]);
        let under_it = ObservedCluster {
            centroid: [0.538, -0.557, 0.0046],
            ..patch
        };
        assert_eq!(all(&[block], &[under_it]), [None]);
    }

    /// Two blocks named from one blob had no colour, and so a grey patch was as good as they.
    #[test]
    fn a_thing_named_without_a_colour_gets_it_from_the_first_clear_view() {
        let whole = body(0.5, 0.0, CAN, RED);
        let mut slot = sought(whole, Unseen::Missing).slot;
        slot.visual_sig = compute_shape_signature(slot.pos_world, slot.half_extents);
        slot.visibility = VisibilityState::Visible as u8;
        assert!(
            looks_right(&slot, &body(0.5, 0.0, CAN, GREY)),
            "not known yet"
        );
        let part = body(0.5, 0.0, [0.021, 0.010, 0.032], RED);
        assert!(first_colour(&slot, &part).is_none());
        assert!(
            first_colour(&slot, &body(0.6, 0.0, CAN, RED)).is_none(),
            "elsewhere"
        );
        slot.visual_sig = first_colour(&slot, &whole).expect("whole and at its place");
        assert!(looks_right(&slot, &whole));
        assert!(!looks_right(&slot, &body(0.5, 0.0, CAN, GREY)));
        assert!(first_colour(&slot, &whole).is_none(), "once is enough");
    }

    #[test]
    fn a_thing_that_is_flat_itself_or_shows_its_top_is_still_seen() {
        let plate = body(0.5, 0.0, [0.030, 0.022, 0.006], BLUE);
        assert_eq!(all(&[sought(plate, Unseen::Gone)], &[plate]), [Some(0)]);
        let can = sought(body(0.5, 0.0, CAN, BLUE), Unseen::Missing);
        let top = ObservedCluster {
            centroid: [0.5, 0.0, 0.058],
            ..body(0.0, 0.0, [0.020, 0.020, 0.006], BLUE)
        };
        assert_eq!(all(&[can], &[top]), [Some(0)]);
    }

    /// A can lost long ago once took the place of its twin, which had been in plain view all the time.
    #[test]
    fn a_lost_thing_does_not_take_its_twins_place() {
        for (away, age_s) in [(0.36, 5.0), (0.08, 1.0), (0.05, 60.0)] {
            let twin = body(0.45, 0.0, CAN, RED);
            let view = [twin, body(0.45, 0.3, CAN, BLUE)];
            let at_ease = View {
                colours: &OwnColours::default(),
                pad_m: 0.008,
                hidden: Some(&[]),
                now_ns: 60_000_000_000,
            };
            let slot = |c: ObservedCluster, seen_s: f32| ObjectSlot {
                last_seen_ns: at_ease.now_ns - (f64::from(seen_s) * 1e9) as u64,
                ..sought(c, Unseen::Gone).slot
            };
            let lost = ObjectSlot {
                visibility: VisibilityState::TrackingLost as u8,
                ..slot(body(0.45, away, CAN, RED), age_s)
            };
            let things = [slot(twin, 0.07), lost].map(|s| Sought::new(&s, true, &view, &at_ease));
            assert_eq!(all(&things, &view), [Some(0), None], "{away} {age_s}");
        }
    }
}
