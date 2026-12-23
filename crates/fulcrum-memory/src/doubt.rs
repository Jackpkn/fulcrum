//! Things that may or may not be there.
//!
//! One picture cannot tell a glass from a missing measurement. Every place on the table therefore keeps a belief:
//! pictures that show a sign of something raise it, pictures that show the bare table lower it, and a place that is
//! out of sight keeps what was known. A place that is believed is an obstacle like any other. A place still in doubt
//! is reported, so that the robot can look again or go round it instead of stopping at every flicker.

use crate::ObservedCluster;
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::ObjectSlot;
use std::collections::HashMap;

/// Side of a place on the table (m).
const PLACE_M: f32 = 0.016;
/// Older pictures count less: after this time by a factor e (s).
const MEMORY_S: f32 = 1.0;
/// A new picture counts for the time since the last one, but not for more than this (s).
const LONGEST_STEP_S: f32 = 0.1;
/// What is assumed before anything was seen, and how long looking takes to outweigh it (s).
const PRIOR: f32 = 0.3;
const PRIOR_S: f32 = 0.3;
/// Belief at which a place becomes an obstacle, and at which it stops being one.
const SURE: f32 = 0.6;
const GONE: f32 = 0.35;
/// Points one above the other that stand for a thing (m).
const LAYER_M: f32 = 0.016;

/// A sign of something see-through in one picture.
#[derive(Clone, Debug)]
pub struct Hint {
    pub cluster: ObservedCluster,
    /// Table places it covers in the picture.
    pub places: Vec<[f32; 2]>,
}

/// What one set of pictures says about things that depth cannot show.
#[derive(Clone, Debug, Default)]
pub struct Signs {
    pub hints: Vec<Hint>,
    /// Places where the bare table was measured.
    pub bare: Vec<[f32; 2]>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Place {
    looked_s: f32,
    signs_s: f32,
    top_m: f32,
    sure: bool,
}

impl Place {
    fn belief(&self) -> f32 {
        (self.signs_s + PRIOR * PRIOR_S) / (self.looked_s + PRIOR_S)
    }

    /// `sign` is the share of this picture's measurements here that speak for something.
    fn weigh(self, sign: f32, top_m: f32, step_s: f32) -> Self {
        let keep = (-step_s / MEMORY_S).exp();
        let next = Self {
            looked_s: keep * self.looked_s + step_s,
            signs_s: keep * self.signs_s + sign * step_s,
            top_m: if sign > 0.0 { top_m } else { self.top_m },
            sure: self.sure,
        };
        let limit = if self.sure { GONE } else { SURE };
        Self {
            sure: next.belief() >= limit,
            ..next
        }
    }
}

type Cell = (i32, i32);

fn cell(p: [f32; 2]) -> Cell {
    let i = p.map(|v| (v / PLACE_M).floor() as i32);
    (i[0], i[1])
}

/// Belief about every place where a sign was ever seen.
#[derive(Default)]
pub struct Doubts {
    places: HashMap<Cell, Place>,
    last_picture_ns: Option<u64>,
    table_z: f32,
    /// Plan as if everything in doubt were there.
    pub heeded: bool,
}

impl Doubts {
    /// Take in one set of pictures. The same pictures seen twice count once.
    pub fn weigh(&mut self, signs: &Signs, table_z: f32, taken_ns: u64) {
        let step_s = match self.last_picture_ns {
            Some(last) if taken_ns <= last => return,
            Some(last) => ((taken_ns - last) as f32 * 1e-9).min(LONGEST_STEP_S),
            None => LONGEST_STEP_S,
        };
        self.last_picture_ns = Some(taken_ns);
        self.table_z = table_z;
        // Per place: signs, bare measurements, height.
        let mut seen: HashMap<Cell, (u32, u32, f32)> = HashMap::new();
        for h in &signs.hints {
            let top = 2.0 * h.cluster.half_extents[2];
            for p in &h.places {
                let s = seen.entry(cell(*p)).or_default();
                *s = (s.0 + 1, s.1, s.2.max(top));
            }
        }
        for p in &signs.bare {
            let c = cell(*p);
            if self.places.contains_key(&c) || seen.contains_key(&c) {
                seen.entry(c).or_default().1 += 1;
            }
        }
        for (c, (signs, bare, top)) in seen {
            let share = signs as f32 / (signs + bare) as f32;
            let old = self.places.get(&c).copied().unwrap_or_default();
            self.places.insert(c, old.weigh(share, top, step_s));
        }
        self.places.retain(|_, p| p.sure || p.signs_s > 0.01);
    }

    fn is_sure(&self, p: [f32; 2]) -> bool {
        self.places.get(&cell(p)).is_some_and(|s| s.sure)
    }

    /// The signs of this picture that are believed: most of their places are sure.
    pub fn believed(&self, signs: &Signs) -> Vec<ObservedCluster> {
        signs
            .hints
            .iter()
            .filter(|h| 2 * h.places.iter().filter(|p| self.is_sure(**p)).count() > h.places.len())
            .map(|h| h.cluster)
            .collect()
    }

    /// Add every believed thing to the obstacles, also where it is out of sight now.
    pub fn stamp(&self, cloud: &mut PointCloudSoA) {
        for p in self.columns(true) {
            cloud.push(p);
        }
    }

    /// Points of the things in doubt, for planning around them.
    pub fn open_questions(&self) -> impl Iterator<Item = [f32; 3]> + '_ {
        self.columns(false)
    }

    pub fn any_open(&self) -> bool {
        self.places.values().any(|p| !p.sure)
    }

    fn columns(&self, sure: bool) -> impl Iterator<Item = [f32; 3]> + '_ {
        let bottom = self.table_z + 0.012;
        self.places
            .iter()
            .filter(move |(_, p)| p.sure == sure && (sure || p.belief() > GONE))
            .flat_map(move |(c, p)| {
                let layers = (p.top_m / LAYER_M).ceil().max(1.0) as usize;
                (0..layers).flat_map(move |k| {
                    let z = bottom + LAYER_M * k as f32;
                    [0.25, 0.75].into_iter().flat_map(move |a| {
                        [0.25, 0.75]
                            .map(|b| [(c.0 as f32 + a) * PLACE_M, (c.1 as f32 + b) * PLACE_M, z])
                    })
                })
            })
    }

    /// A thing that was taken away is no longer where it stood.
    pub fn forget_under(&mut self, slot: &ObjectSlot) {
        let reach = slot.half_extents[0].hypot(slot.half_extents[1]) + PLACE_M;
        self.places.retain(|c, _| {
            let at = [c.0, c.1].map(|i| (i as f32 + 0.5) * PLACE_M);
            (at[0] - slot.pos_world[0]).hypot(at[1] - slot.pos_world[1]) > reach
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAME_NS: u64 = 66_000_000;

    fn glass(at: [f32; 2]) -> Hint {
        let places = (0..64)
            .map(|i| {
                [
                    at[0] + 0.004 * (i % 8) as f32,
                    at[1] + 0.004 * (i / 8) as f32,
                ]
            })
            .collect();
        Hint {
            cluster: ObservedCluster {
                centroid: [at[0] + 0.014, at[1] + 0.014, 0.04],
                half_extents: [0.016, 0.016, 0.04],
                quat: None,
                point_count: 64,
                mean_rgb: None,
            },
            places,
        }
    }

    fn picture(sign: bool) -> Signs {
        let h = glass([0.5, 0.0]);
        if sign {
            Signs {
                hints: vec![h],
                bare: vec![],
            }
        } else {
            Signs {
                hints: vec![],
                bare: h.places,
            }
        }
    }

    fn obstacles(d: &Doubts) -> usize {
        let mut cloud = PointCloudSoA::default();
        d.stamp(&mut cloud);
        cloud.len()
    }

    #[test]
    fn one_picture_raises_a_question_but_makes_no_obstacle() {
        let mut d = Doubts::default();
        d.weigh(&picture(true), 0.0, FRAME_NS);
        assert!(d.believed(&picture(true)).is_empty());
        assert_eq!(obstacles(&d), 0);
        assert!(d.any_open() && d.open_questions().count() > 0);
    }

    #[test]
    fn a_flicker_of_three_pictures_never_becomes_an_obstacle() {
        let mut d = Doubts::default();
        for i in 1..60 {
            d.weigh(&picture(i % 20 < 3), 0.0, i * FRAME_NS);
            assert_eq!(obstacles(&d), 0, "picture {i}");
        }
        assert_eq!(d.open_questions().count(), 0, "the question is settled");
    }

    #[test]
    fn a_glass_that_stays_is_an_obstacle_until_the_bare_table_is_seen() {
        let mut d = Doubts::default();
        for i in 1..12 {
            // One picture in five misses it.
            d.weigh(&picture(i % 5 != 0), 0.0, i * FRAME_NS);
        }
        assert_eq!(d.believed(&picture(true)).len(), 1);
        assert!(obstacles(&d) > 0);
        // Hidden by the arm: neither a sign nor bare table.
        for i in 12..60 {
            d.weigh(&Signs::default(), 0.0, i * FRAME_NS);
        }
        assert!(obstacles(&d) > 0, "out of sight is not gone");
        for i in 60..90 {
            d.weigh(&picture(false), 0.0, i * FRAME_NS);
        }
        assert_eq!(obstacles(&d), 0);
    }

    #[test]
    fn the_same_picture_counts_once() {
        let mut d = Doubts::default();
        for _ in 0..50 {
            d.weigh(&picture(true), 0.0, FRAME_NS);
        }
        assert_eq!(obstacles(&d), 0);
    }

    #[test]
    fn a_thing_taken_away_leaves_no_ghost() {
        let mut d = Doubts::default();
        for i in 1..12 {
            d.weigh(&picture(true), 0.0, i * FRAME_NS);
        }
        let slot = ObjectSlot {
            pos_world: [0.514, 0.014, 0.04],
            half_extents: [0.016, 0.016, 0.04],
            ..Default::default()
        };
        d.forget_under(&slot);
        assert_eq!(obstacles(&d), 0);
    }
}
