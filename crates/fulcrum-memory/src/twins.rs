//! Where else the colour of a thing was seen while the thing itself was in view.
//!
//! A thing cannot be in two places. What had its colour somewhere else at the same time is another thing, however much
//! it looks like it. `standers` remembers that of bodies that stand by themselves; in a heap nothing does, so here the
//! places are remembered. A person once took the wanted can away, and the robot carried an equal one that had been
//! lying on the heap all the time.

use fulcrum_types::ObjectKey;
use std::collections::{HashMap, HashSet};

/// Side of a remembered place (m).
const PLACE_M: f32 = 0.016;
/// So many pictures must show the colour there before the place counts, and more than the most make no difference.
/// A thing on the move shows at both places for a moment.
const FEWEST_PICTURES: u8 = 6;
const MOST_PICTURES: u8 = 12;
/// This share of what is seen of a body must lie at such places.
const MOST_OF_IT: f32 = 0.7;

type Cell = (i32, i32, i32);

fn cell(p: &[f32; 3]) -> Cell {
    let [x, y, z] = p.map(|v| (v / PLACE_M).floor() as i32);
    (x, y, z)
}

fn around((x, y, z): Cell) -> impl Iterator<Item = Cell> {
    (0..27).map(move |i| (x + i % 3 - 1, y + i / 3 % 3 - 1, z + i / 9 - 1))
}

/// For each thing the places that had its colour while it was elsewhere, and in how many pictures.
#[derive(Default)]
pub(crate) struct Twins {
    places: Vec<(ObjectKey, HashMap<Cell, u8>)>,
}

/// The highest measurement above each place of the table.
fn tops(all: &[[f32; 3]]) -> HashMap<(i32, i32), i32> {
    let mut top = HashMap::new();
    for (x, y, z) in all.iter().map(cell) {
        let t = top.entry((x, y)).or_insert(z);
        *t = z.max(*t);
    }
    top
}

impl Twins {
    /// Take in one picture: for each thing that shows at its place, the points of its colour that are not there.
    pub fn note(&mut self, elsewhere: &[(ObjectKey, Vec<[f32; 3]>)], all: &[[f32; 3]]) {
        let mut top = None;
        for (key, points) in elsewhere {
            let shown: HashSet<Cell> = points.iter().map(cell).collect();
            let i = self.places.iter().position(|(k, _)| k == key);
            let i = i.unwrap_or_else(|| {
                self.places.push((*key, HashMap::new()));
                self.places.len() - 1
            });
            let known = &mut self.places[i].1;
            if !known.is_empty() {
                let top = top.get_or_insert_with(|| tops(all));
                known.retain(|c, n| {
                    // Seen down to what is below: nothing is there any more.
                    let empty = top.get(&(c.0, c.1)).is_some_and(|z| *z < c.2 - 1);
                    if empty && !shown.contains(c) {
                        *n -= 1;
                    }
                    *n > 0
                });
            }
            for c in shown {
                let n = known.entry(c).or_insert(0);
                *n = (*n + 1).min(MOST_PICTURES);
            }
        }
    }

    /// Whether the body with these points of the colour of `key` was there while `key` was elsewhere.
    pub fn is_one(&self, key: ObjectKey, points: &[[f32; 3]]) -> bool {
        let Some((_, known)) = self.places.iter().find(|(k, _)| *k == key) else {
            return false;
        };
        let is_known = |c: Cell| known.get(&c).is_some_and(|n| *n >= FEWEST_PICTURES);
        let there = points.iter().filter(|p| around(cell(p)).any(is_known));
        !points.is_empty() && there.count() as f32 >= MOST_OF_IT * points.len() as f32
    }

    pub fn retain(&mut self, exists: impl Fn(ObjectKey) -> bool) {
        self.places.retain(|(k, _)| exists(*k));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> ObjectKey {
        ObjectKey::from_label("can", 1)
    }

    fn top_of(x: f32, z: f32) -> Vec<[f32; 3]> {
        (0..49)
            .map(|i| [x + 0.006 * (i % 7) as f32, 0.006 * (i / 7) as f32, z])
            .collect()
    }

    fn after(pictures: usize, twin: &[[f32; 3]]) -> Twins {
        let mut t = Twins::default();
        (0..pictures).for_each(|_| t.note(&[(key(), twin.to_vec())], twin));
        t
    }

    #[test]
    fn what_lay_there_all_along_is_not_the_lost_thing() {
        let twin = top_of(0.4, 0.12);
        let t = after(20, &twin);
        assert!(t.is_one(key(), &twin));
        assert!(!t.is_one(key(), &top_of(0.6, 0.12)), "somewhere else");
        assert!(!t.is_one(key(), &[]), "nothing seen");
        assert!(!after(2, &twin).is_one(key(), &twin), "a glimpse");
    }

    #[test]
    fn a_twin_that_nobody_can_see_is_still_there() {
        let twin = top_of(0.4, 0.12);
        let mut t = after(20, &twin);
        (0..50).for_each(|_| t.note(&[(key(), Vec::new())], &top_of(0.8, 0.0)));
        assert!(t.is_one(key(), &twin));
    }

    /// Equal cans ride one after the other over the same places of a belt.
    #[test]
    fn a_place_that_a_twin_has_left_is_free_again() {
        let twin = top_of(0.4, 0.12);
        let mut t = after(20, &twin);
        (0..15).for_each(|_| t.note(&[(key(), Vec::new())], &top_of(0.4, 0.0)));
        assert!(!t.is_one(key(), &twin));
    }
}
