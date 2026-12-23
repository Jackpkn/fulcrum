//! Pixels that point at the same middle are one thing (same rule as `training/eyes/group.py`).

use std::collections::HashMap;

const CELL_M: f32 = 0.006;
/// Votes this close to a strong agreement belong to it.
const REACH_M: f32 = 0.016;

struct Cell {
    key: [i32; 3],
    sum: [f32; 3],
    count: u32,
    /// Votes here and in the neighbouring cells.
    density: u32,
    owner: usize,
}

/// Number (from 1) of the thing each vote belongs to; 0 for none. Strongest agreement first.
pub fn group(votes: &[[f32; 3]], fewest: u32) -> (Vec<usize>, usize) {
    let mut index: HashMap<[i32; 3], usize> = HashMap::new();
    let mut cells: Vec<Cell> = Vec::new();
    let place: Vec<usize> = votes
        .iter()
        .map(|v| {
            let key = v.map(|x| (x / CELL_M).floor() as i32);
            let i = *index.entry(key).or_insert_with(|| {
                cells.push(Cell {
                    key,
                    sum: [0.0; 3],
                    count: 0,
                    density: 0,
                    owner: 0,
                });
                cells.len() - 1
            });
            cells[i].count += 1;
            for k in 0..3 {
                cells[i].sum[k] += v[k];
            }
            i
        })
        .collect();
    let near: Vec<Vec<usize>> = cells.iter().map(|c| neighbours(&index, c.key)).collect();
    for (i, n) in near.iter().enumerate() {
        cells[i].density = n.iter().map(|&j| cells[j].count).sum();
    }
    let mut order: Vec<usize> = (0..cells.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(cells[i].density), cells[i].key));

    const DROPPED: usize = usize::MAX;
    let mut things = 0;
    for c in order {
        if cells[c].owner != 0 {
            continue;
        }
        let around = near[c].iter().filter(|&&j| cells[j].owner == 0);
        let (sum, n) = around.fold(([0.0f32; 3], 0u32), |(s, n), &j| {
            let k = &cells[j];
            ([0, 1, 2].map(|a| s[a] + k.sum[a]), n + k.count)
        });
        let peak = sum.map(|s| s / n as f32);
        let mine: Vec<usize> = (0..cells.len())
            .filter(|&j| cells[j].owner == 0 && (j == c || distance(&cells[j], peak) < REACH_M))
            .collect();
        let size: u32 = mine.iter().map(|&j| cells[j].count).sum();
        let owner = if size >= fewest {
            things += 1;
            things
        } else {
            DROPPED
        };
        for j in mine {
            cells[j].owner = owner;
        }
    }
    let owner = |i: usize| match cells[i].owner {
        DROPPED => 0,
        o => o,
    };
    (place.into_iter().map(owner).collect(), things)
}

fn neighbours(index: &HashMap<[i32; 3], usize>, key: [i32; 3]) -> Vec<usize> {
    let mut out = Vec::new();
    for i in 0..27 {
        let d = [i / 9 - 1, i / 3 % 3 - 1, i % 3 - 1];
        if let Some(&j) = index.get(&[0, 1, 2].map(|k| key[k] + d[k])) {
            out.push(j);
        }
    }
    out
}

fn distance(c: &Cell, p: [f32; 3]) -> f32 {
    let d = [0, 1, 2].map(|k| c.sum[k] / c.count as f32 - p[k]);
    d[0].hypot(d[1]).hypot(d[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_agreements_are_two_things_and_stray_votes_are_none() {
        let mut votes = Vec::new();
        for i in 0..60 {
            let j = (i % 5) as f32 * 0.001;
            votes.push([0.40 + j, 0.0, 0.02 - j]);
            votes.push([0.44 - j, 0.0 + j, 0.02]);
        }
        votes.push([0.7, 0.3, 0.1]);
        let (owner, things) = group(&votes, 20);
        assert_eq!(things, 2);
        assert!((0..120).all(|i| owner[i] == owner[i % 2]) && owner[0] != owner[1]);
        assert_eq!(owner[120], 0);
    }

    #[test]
    fn no_votes_no_things() {
        assert_eq!(group(&[], 5), (Vec::new(), 0));
    }
}
