//! Things nobody asked about.
//!
//! A thing cannot be in two places. Whatever already stood somewhere while the wanted thing was seen elsewhere is
//! not the wanted thing, however much it looks like it. So the robot also remembers the things without a name: when
//! a named thing is lost from view, only something that newly appeared can be it.

use crate::ObservedCluster;
use crate::own_colour::OwnColours;
use crate::tracker::presence::alike;
use fulcrum_types::{ObjectKey, ObjectSlot, VisibilityState};

/// Between two pictures a thing without a name stays within this distance (m).
const SAME_PLACE_M: f32 = 0.025;
/// A thing on the move shows at both places for a moment; seen side by side in more pictures, two things are two.
const APART_PICTURES: u32 = 6;
/// Its place must look empty this long before a thing counts as gone (ns).
const GONE_NS: u64 = 300_000_000;
/// Out of view for longer than this nothing is claimed about it any more (ns).
const FORGET_NS: u64 = 60_000_000_000;

#[derive(Clone, Debug)]
struct Stander {
    at: [f32; 3],
    half: [f32; 3],
    seen_ns: u64,
    hidden: bool,
    /// Since when its place is in view and empty.
    empty_ns: Option<u64>,
    /// Named things that were seen elsewhere in the same picture, and in how many pictures.
    beside: Vec<(ObjectKey, u32)>,
    /// Named things whose colour it did not show while they were seen elsewhere.
    unlike: Vec<ObjectKey>,
}

impl Stander {
    fn new(c: &ObservedCluster) -> Self {
        Self {
            at: c.centroid,
            half: c.half_extents,
            seen_ns: 0,
            hidden: false,
            empty_ns: None,
            beside: Vec::new(),
            unlike: Vec::new(),
        }
    }

    /// `key` was given to something else while this stood here.
    fn stood_beside(&mut self, key: ObjectKey) {
        self.beside.retain(|(k, _)| *k != key);
        self.beside.push((key, APART_PICTURES));
    }

    fn seen_beside(&mut self, c: &ObservedCluster, shown: &[ObjectKey], now_ns: u64) {
        self.at = c.centroid;
        self.seen_ns = now_ns;
        for key in shown {
            match self.beside.iter_mut().find(|(k, _)| k == key) {
                Some((_, n)) => *n += 1,
                None => self.beside.push((*key, 1)),
            }
        }
    }

    /// Whether it has the colour of each thing that is in view elsewhere.
    fn compare(&mut self, c: &ObservedCluster, elsewhere: &[&ObjectSlot], colours: &OwnColours) {
        for slot in elsewhere {
            self.unlike.retain(|k| *k != slot.key);
            if colours.is_not(slot, c) {
                self.unlike.push(slot.key);
            }
        }
    }

    fn is(&self, c: &ObservedCluster) -> bool {
        let far = (0..3).map(|k| (self.at[k] - c.centroid[k]).powi(2));
        far.sum::<f32>().sqrt() < SAME_PLACE_M && alike(self.half, c.half_extents)
    }

    fn as_slot(&self) -> ObjectSlot {
        ObjectSlot {
            pos_world: self.at,
            half_extents: self.half,
            quat_world: [1.0, 0.0, 0.0, 0.0],
            ..Default::default()
        }
    }
}

#[derive(Default)]
pub struct Standers {
    known: Vec<Stander>,
    /// Things that had a name in the last picture.
    named: Vec<ObjectKey>,
}

impl Standers {
    /// Whether `c` was seen together with `slot`, each at its own place. A body that did not have the colour of `slot`
    /// and has it now is not the same body: `slot` may lie on it.
    pub fn is_another(&self, slot: &ObjectSlot, c: &ObservedCluster, colours: &OwnColours) -> bool {
        self.known.iter().any(|s| {
            let both = s.beside.iter().find(|(k, _)| *k == slot.key);
            let changed = s.unlike.contains(&slot.key) && !colours.is_not(slot, c);
            s.is(c) && !changed && both.is_some_and(|(_, n)| *n >= APART_PICTURES)
        })
    }

    /// Tell which of the known things the cameras cannot see now.
    pub fn note_hidden(&mut self, may_be_hidden: impl Fn(&ObjectSlot) -> bool) {
        for s in &mut self.known {
            s.hidden = may_be_hidden(&s.as_slot());
        }
    }

    /// Take in one picture. Named things are tracked elsewhere and never belong here.
    pub fn note(
        &mut self,
        observed: &[ObservedCluster],
        named: &[ObjectSlot],
        colours: &OwnColours,
        now_ns: u64,
    ) {
        self.known.retain(|s| !named.iter().any(|n| owns(n, s.at)));
        // Whoever gives a name points at one thing. What stood elsewhere at that time is another, also if the named
        // one never shows by itself, as in a heap.
        for new in named.iter().filter(|n| !self.named.contains(&n.key)) {
            self.known.iter_mut().for_each(|s| s.stood_beside(new.key));
        }
        self.named = named.iter().map(|n| n.key).collect();
        let seen = observed.iter().filter(|c| c.point_count > 0);
        // Belief can lag behind a moving thing. Only what shows in this very picture counts as seen.
        let shown: Vec<ObjectKey> = named
            .iter()
            .filter(|n| {
                seen.clone().any(|c| {
                    owns(n, c.centroid)
                        && alike(n.half_extents, c.half_extents)
                        && !colours.is_not(n, c)
                })
            })
            .map(|n| n.key)
            .collect();
        let in_view: Vec<&ObjectSlot> = named
            .iter()
            .filter(|n| {
                n.visibility == VisibilityState::Visible as u8 && !colours.is_gone(n, false)
            })
            .collect();
        for c in seen.filter(|c| !named.iter().any(|n| owns(n, c.centroid))) {
            let i = self.known.iter().position(|s| s.is(c)).unwrap_or_else(|| {
                self.known.push(Stander::new(c));
                self.known.len() - 1
            });
            self.known[i].seen_beside(c, &shown, now_ns);
            self.known[i].compare(c, &in_view, colours);
        }
        self.known.retain_mut(|s| {
            let in_view = !s.hidden && s.seen_ns != now_ns;
            s.empty_ns = in_view.then(|| s.empty_ns.unwrap_or(now_ns));
            let empty = s.empty_ns.map_or(0, |t| now_ns.saturating_sub(t));
            empty < GONE_NS && now_ns.saturating_sub(s.seen_ns) < FORGET_NS
        });
    }
}

/// Whether what is seen at `at` is the named thing itself or a part of it.
fn owns(named: &ObjectSlot, at: [f32; 3]) -> bool {
    let reach = named.half_extents[0].hypot(named.half_extents[1]);
    let [x, y, z] = named.pos_world;
    named.visibility != VisibilityState::TrackingLost as u8
        && named.visibility != VisibilityState::MovedUnconfirmed as u8
        && (x - at[0]).hypot(y - at[1]) < reach
        && (z - at[2]).abs() < named.half_extents[2] + SAME_PLACE_M
}

#[cfg(test)]
mod tests {
    use super::*;

    const TICK: u64 = 60_000_000;
    const HALF: [f32; 3] = [0.02, 0.015, 0.035];

    fn is_another(s: &Standers, slot: &ObjectSlot, c: &ObservedCluster) -> bool {
        s.is_another(slot, c, &OwnColours::default())
    }

    impl Standers {
        /// Take in a picture without colours.
        fn see(&mut self, observed: &[ObservedCluster], named: &[ObjectSlot], now_ns: u64) {
            self.note(observed, named, &OwnColours::default(), now_ns);
        }
    }

    fn body(x: f32, y: f32) -> ObservedCluster {
        ObservedCluster {
            centroid: [x, y, 0.035],
            half_extents: HALF,
            quat: None,
            point_count: 200,
            mean_rgb: None,
        }
    }

    fn wanted(x: f32, y: f32, last_seen_ns: u64) -> ObjectSlot {
        ObjectSlot {
            key: ObjectKey::from_label("wanted", 1),
            pos_world: [x, y, 0.035],
            half_extents: HALF,
            quat_world: [1.0, 0.0, 0.0, 0.0],
            last_seen_ns,
            visibility: VisibilityState::Visible as u8,
            ..Default::default()
        }
    }

    /// The wanted thing at one place and a twin at another, for `ticks` pictures.
    fn twin_seen_for(ticks: u64) -> (Standers, ObjectSlot) {
        let mut s = Standers::default();
        for t in 1..=ticks {
            let slot = wanted(0.5, 0.2, t * TICK);
            s.see(&[body(0.5, 0.2), body(0.5, -0.02)], &[slot], t * TICK);
        }
        (s, wanted(0.5, 0.2, ticks * TICK))
    }

    #[test]
    fn a_twin_that_stood_there_all_along_is_not_the_lost_thing() {
        let (s, lost) = twin_seen_for(40);
        assert!(is_another(&s, &lost, &body(0.5, -0.02)));
    }

    /// Bin 712: the wanted block lay among others in a box and was never seen by itself. A person moved it, and its
    /// name went to an equal block that had been lying outside all the time.
    #[test]
    fn what_stood_elsewhere_when_a_thing_got_its_name_is_not_that_thing() {
        let mut s = Standers::default();
        let heap = ObservedCluster {
            half_extents: [0.07, 0.05, 0.035],
            ..body(0.5, 0.2)
        };
        s.see(&[heap, body(0.5, -0.02)], &[], TICK);
        for t in 2..=5 {
            let slot = wanted(0.5, 0.2, t * TICK);
            s.see(&[heap, body(0.5, -0.02)], &[slot], t * TICK);
        }
        let lost = wanted(0.5, 0.2, 5 * TICK);
        assert!(is_another(&s, &lost, &body(0.5, -0.02)));
        // Where a person put it nothing stood before.
        s.see(&[body(0.3, 0.1), body(0.5, -0.02)], &[], 6 * TICK);
        assert!(!is_another(&s, &lost, &body(0.3, 0.1)));
    }

    #[test]
    fn something_that_newly_appears_may_be_the_lost_thing() {
        let (mut s, lost) = twin_seen_for(40);
        s.see(&[body(0.3, 0.1), body(0.5, -0.02)], &[], 41 * TICK);
        assert!(!is_another(&s, &lost, &body(0.3, 0.1)));
    }

    #[test]
    fn a_thing_seen_at_both_places_while_it_moves_is_not_shut_out() {
        let mut s = Standers::default();
        // Its last points fade at the old place while it already shows at the new one.
        for t in 1..=4 {
            let slot = wanted(0.5, 0.2, t * TICK);
            s.see(&[body(0.3, 0.1), body(0.5, 0.2)], &[slot], t * TICK);
        }
        assert!(!is_another(
            &s,
            &wanted(0.5, 0.2, 4 * TICK),
            &body(0.3, 0.1)
        ));
    }

    #[test]
    fn a_place_seen_empty_is_free_for_the_lost_thing() {
        let (mut s, lost) = twin_seen_for(40);
        for t in 41..=50 {
            s.see(&[], &[], t * TICK);
        }
        assert!(!is_another(&s, &lost, &body(0.5, -0.02)));
    }

    #[test]
    fn a_twin_behind_the_arm_is_remembered() {
        let (mut s, lost) = twin_seen_for(40);
        for t in 41..=90 {
            s.note_hidden(|_| true);
            s.see(&[], &[], t * TICK);
        }
        assert!(is_another(&s, &lost, &body(0.5, -0.02)));
    }

    #[test]
    fn a_twin_on_a_moving_belt_is_followed() {
        let mut s = Standers::default();
        for t in 1..=100u64 {
            let y = -0.02 - 0.0015 * t as f32;
            let slot = wanted(0.5, 0.2, t * TICK);
            s.see(&[body(0.5, y), body(0.5, 0.2)], &[slot], t * TICK);
        }
        assert!(is_another(
            &s,
            &wanted(0.5, 0.2, 100 * TICK),
            &body(0.5, -0.17)
        ));
    }

    #[test]
    fn a_thing_that_ran_ahead_of_the_belief_is_still_itself() {
        let mut s = Standers::default();
        // The belief stays at the old place, where nothing is seen any more.
        for t in 1..=60 {
            s.see(&[body(0.5, 0.05)], &[wanted(0.5, 0.2, t * TICK)], t * TICK);
        }
        assert!(!is_another(
            &s,
            &wanted(0.5, 0.2, 60 * TICK),
            &body(0.5, 0.05)
        ));
    }

    #[test]
    fn one_missed_picture_after_the_arm_left_changes_nothing() {
        let (mut s, lost) = twin_seen_for(40);
        for t in 41..=120 {
            s.note_hidden(|_| true);
            s.see(&[], &[], t * TICK);
        }
        s.note_hidden(|_| false);
        s.see(&[], &[], 121 * TICK);
        s.see(&[body(0.5, -0.02)], &[], 122 * TICK);
        assert!(is_another(&s, &lost, &body(0.5, -0.02)));
    }

    #[test]
    fn a_hand_left_at_the_old_place_does_not_count_as_the_thing() {
        let mut s = Standers::default();
        let hand = ObservedCluster {
            half_extents: [0.05, 0.04, 0.09],
            ..body(0.5, 0.2)
        };
        for t in 1..=60 {
            let slot = wanted(0.5, 0.2, t * TICK);
            s.see(&[body(0.3, 0.1), hand], &[slot], t * TICK);
        }
        assert!(!is_another(
            &s,
            &wanted(0.5, 0.2, 60 * TICK),
            &body(0.3, 0.1)
        ));
    }
}
