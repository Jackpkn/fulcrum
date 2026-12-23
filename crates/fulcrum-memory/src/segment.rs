//! Separating an object from what it touches.
//!
//! A voxel-connected component can hold several bodies: a bowl inside a drawer, food on a plate, toast in
//! a toaster. Two physical facts split them, both measured from the points themselves:
//!
//! 1. **Gaps.** A depth sensor samples a continuous surface at most `spacing / cos(MAX_INCIDENCE)` apart,
//!    where `spacing` is the measured nearest-neighbour spacing. Points farther apart than that are on
//!    different surfaces, so linking only within that radius separates bodies that merely come close.
//! 2. **Gravity.** An object rests on a horizontal support. Inside a component, a flat level (a drawer
//!    floor, a plate, a shelf, a cabinet top) is found the way the table is, and a part standing on it,
//!    inside its footprint and touching it, is a separate body when its colour at the contact differs from
//!    the support's (geometry proposes, colour confirms; without colour nothing is split).

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// Multiply-rotate hasher for small integer keys (grid cells, point bits). The default SipHash is built to
/// resist adversarial keys, which grid lookups do not need, and it dominated the segmentation time.
#[derive(Default)]
struct CellHasher(u64);

impl Hasher for CellHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u32(&mut self, i: u32) {
        self.write_u64(i as u64);
    }
    fn write_i32(&mut self, i: i32) {
        self.write_u64(i as u32 as u64);
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

type CellMap<K, V> = HashMap<K, V, BuildHasherDefault<CellHasher>>;
type CellSet<K> = HashSet<K, BuildHasherDefault<CellHasher>>;

/// Largest angle between the view ray and a surface normal at which the sensor still samples the surface
/// continuously; beyond it depth returns are unreliable. Sets the widest gap between neighbouring samples
/// of one surface relative to the frontal spacing (1 / cos 75 deg = 3.9x).
const MAX_INCIDENCE_RAD: f32 = 75.0 * std::f32::consts::PI / 180.0;
/// A level's band is this many noise sigmas (same convention as the table margin).
const LEVEL_NOISE_SIGMAS: f32 = 3.0;
/// Floor on a level's measured noise sigma (the depth quantization floor used for the table).
const MIN_NOISE_SIGMA_M: f32 = 0.0005;

type Pts = Vec<[f32; 3]>;

/// Measured scales of one component: the link radius, the sampling spacing, the smallest part that counts
/// as a body, and the ceiling the point cloud was clipped at (the workspace top).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scale {
    pub radius: f32,
    pub sampling: f32,
    pub min_sub: usize,
    pub ceiling_z: f32,
}

/// Join the parts cut by the clipping ceiling. Space above the ceiling is unobserved, so a gap between two
/// parts that both run into it is unknown, not empty: they may be one body (a bowl rim sliced into arcs).
fn join_ceiling_truncated(parts: Vec<Pts>, sc: &Scale) -> Vec<Pts> {
    let touches = |p: &Pts| p.iter().any(|q| q[2] >= sc.ceiling_z - sc.radius);
    let (cut, whole): (Vec<Pts>, Vec<Pts>) = parts.into_iter().partition(touches);
    let mut out = whole;
    if !cut.is_empty() {
        out.push(cut.into_iter().flatten().collect());
    }
    out
}

/// Most query points used to estimate a set's sampling spacing (an evenly strided subset; each query's
/// nearest neighbour is still searched among all points, so the median is unbiased).
const SPACING_QUERIES: usize = 512;

/// Median nearest-neighbour spacing of a point set, from an evenly strided subset of query points.
pub(crate) fn spacing_m(pts: &[[f32; 3]]) -> f32 {
    let n = pts.len();
    if n < 2 {
        return 0.0;
    }
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let mut ext = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    ext.sort_by(f32::total_cmp);
    // Cell = the spacing of a surface of the two largest extents sampled by n points.
    let cell = (ext[2] * ext[1] / n as f32).sqrt().max(1e-5);
    let parts = [pts.to_vec()];
    let grid = NearestPart::new(&parts, cell);
    let step = n.div_ceil(SPACING_QUERIES).max(1);
    let mut d: Vec<f32> = (0..n)
        .step_by(step)
        .map(|i| grid.nearest_other_dist(&pts[i]))
        .collect();
    d.sort_by(f32::total_cmp);
    d[d.len() / 2]
}

/// Link radius for a point set: the widest spacing of one continuous surface, from the measured spacing.
pub(crate) fn link_radius_m(sampling_scale_m: f32) -> f32 {
    sampling_scale_m / MAX_INCIDENCE_RAD.cos()
}

/// Connected components of the graph linking points closer than `radius` (exact distances, hash grid).
pub(crate) fn radius_components(pts: &[[f32; 3]], radius: f32) -> Vec<Vec<usize>> {
    let n = pts.len();
    if n == 0 || !(radius > 0.0) {
        return vec![(0..n).collect()];
    }
    let inv = 1.0 / radius;
    let key = |p: &[f32; 3]| {
        (
            (p[0] * inv).floor() as i32,
            (p[1] * inv).floor() as i32,
            (p[2] * inv).floor() as i32,
        )
    };
    let mut grid: CellMap<(i32, i32, i32), Vec<usize>> = CellMap::default();
    for (i, p) in pts.iter().enumerate() {
        grid.entry(key(p)).or_default().push(i);
    }
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let r2 = radius * radius;
    for (i, a) in pts.iter().enumerate() {
        let (kx, ky, kz) = key(a);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(cell) = grid.get(&(kx + dx, ky + dy, kz + dz)) else {
                        continue;
                    };
                    for &j in cell {
                        if j <= i {
                            continue;
                        }
                        let b = &pts[j];
                        let d2 =
                            (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2);
                        if d2 <= r2 {
                            let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                            if ri != rj {
                                parent[ri] = rj;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut groups: CellMap<usize, Vec<usize>> = CellMap::default();
    for i in 0..n {
        let r = find(&mut parent, i);
        groups.entry(r).or_default().push(i);
    }
    let mut out: Vec<Vec<usize>> = groups.into_values().collect();
    out.sort_by_key(|g| std::cmp::Reverse(g.len()));
    out
}

/// Split `pts` into the bodies its gaps separate. A gap proposes a boundary; colour confirms it: parts
/// whose colours do not differ by more than both parts' own spread are one body seen with a self-occlusion
/// gap (an overhanging top, a dark interior seen at a graze) and are joined again, as are all parts when no
/// colour is available. Parts below `min_sub` points join the part holding their nearest point.
pub(crate) fn split_at_gaps(
    pts: &[[f32; 3]],
    support_z: f32,
    sc: &Scale,
    colour_of: &dyn Fn([f32; 3]) -> Option<[f32; 3]>,
) -> Vec<(Pts, f32)> {
    let comps = radius_components(pts, sc.radius);
    let (major, minor): (Vec<Vec<usize>>, Vec<Vec<usize>>) =
        comps.into_iter().partition(|c| c.len() >= sc.min_sub);
    if major.len() < 2 {
        return vec![(pts.to_vec(), support_z)];
    }
    let mut parts: Vec<Pts> = major
        .iter()
        .map(|c| c.iter().map(|&i| pts[i]).collect())
        .collect();
    let owner = NearestPart::new(&parts, sc.radius);
    let joins: Vec<(usize, &Vec<usize>)> = minor
        .iter()
        .map(|f| (owner.nearest(&pts[f[0]]), f))
        .collect();
    for (best, frag) in joins {
        parts[best].extend(frag.iter().map(|&i| pts[i]));
    }
    let parts = join_ceiling_truncated(parts, sc);
    if parts.len() < 2 {
        return vec![(pts.to_vec(), support_z)];
    }
    let stats: Vec<Option<([f32; 3], f32, usize)>> =
        parts.iter().map(|p| colour_stats(p, colour_of)).collect();
    let mut group: Vec<usize> = (0..parts.len()).collect();
    fn root(g: &mut [usize], mut i: usize) -> usize {
        while g[i] != i {
            g[i] = g[g[i]];
            i = g[i];
        }
        i
    }
    for a in 0..parts.len() {
        for b in (a + 1)..parts.len() {
            if !colours_differ(stats[a], stats[b], 1) {
                let (ra, rb) = (root(&mut group, a), root(&mut group, b));
                group[ra] = rb;
            }
        }
    }
    let mut joined: CellMap<usize, Pts> = CellMap::default();
    for (i, part) in parts.into_iter().enumerate() {
        let r = root(&mut group, i);
        joined.entry(r).or_default().extend(part);
    }
    let bodies: Vec<Pts> = joined.into_values().collect();
    (0..bodies.len())
        .map(|i| {
            (
                bodies[i].clone(),
                support_under(&bodies, i, support_z, sc.radius),
            )
        })
        .collect()
}

/// Height a body rests on: the highest surface of the other bodies beneath its footprint (reaching up to
/// its lowest point), or `support_z` when nothing else is under it.
fn support_under(bodies: &[Pts], i: usize, support_z: f32, radius: f32) -> f32 {
    let b = bbox_xy(&bodies[i]);
    let z_min = bodies[i].iter().map(|p| p[2]).fold(f32::MAX, f32::min);
    bodies
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != i)
        .flat_map(|(_, o)| o.iter())
        .filter(|p| {
            p[0] >= b[0] && p[0] <= b[2] && p[1] >= b[1] && p[1] <= b[3] && p[2] <= z_min + radius
        })
        .map(|p| p[2].min(z_min))
        .fold(support_z, f32::max)
}

/// Which of several point sets holds the point nearest a query: a hash grid of labelled points searched in
/// growing rings (exact: stops once no unsearched cell can hold a closer point).
/// Rings of cells searched before comparing against every point instead. Points seen as a thin line
/// give tiny cells, and the number of cells in a ring search grows with the cube of its radius.
const MAX_RINGS: i32 = 6;

struct NearestPart {
    grid: CellMap<(i32, i32, i32), Vec<([f32; 3], usize)>>,
    cell: f32,
    rings: i32,
}

impl NearestPart {
    fn new(parts: &[Pts], cell: f32) -> Self {
        let cell = cell.max(1e-4);
        let mut grid: CellMap<(i32, i32, i32), Vec<([f32; 3], usize)>> = CellMap::default();
        let (mut lo, mut hi) = ([i32::MAX; 3], [i32::MIN; 3]);
        for (label, part) in parts.iter().enumerate() {
            for p in part {
                let k = Self::key(p, cell);
                for (d, v) in [k.0, k.1, k.2].into_iter().enumerate() {
                    lo[d] = lo[d].min(v);
                    hi[d] = hi[d].max(v);
                }
                grid.entry(k).or_default().push((*p, label));
            }
        }
        let rings = (0..3).map(|d| hi[d] - lo[d]).max().unwrap_or(0) + 1;
        Self { grid, cell, rings }
    }

    fn key(p: &[f32; 3], cell: f32) -> (i32, i32, i32) {
        (
            (p[0] / cell).floor() as i32,
            (p[1] / cell).floor() as i32,
            (p[2] / cell).floor() as i32,
        )
    }

    fn nearest(&self, q: &[f32; 3]) -> usize {
        let (kx, ky, kz) = Self::key(q, self.cell);
        let (mut best, mut best_d2) = (0usize, f32::MAX);
        for r in 0..=self.rings.min(MAX_RINGS) {
            for dx in -r..=r {
                for dy in -r..=r {
                    for dz in -r..=r {
                        if dx.abs().max(dy.abs()).max(dz.abs()) != r {
                            continue;
                        }
                        for (p, label) in self
                            .grid
                            .get(&(kx + dx, ky + dy, kz + dz))
                            .into_iter()
                            .flatten()
                        {
                            let d2 = (p[0] - q[0]).powi(2)
                                + (p[1] - q[1]).powi(2)
                                + (p[2] - q[2]).powi(2);
                            if d2 < best_d2 {
                                (best, best_d2) = (*label, d2);
                            }
                        }
                    }
                }
            }
            // Cells outside ring r are at least r cells away.
            if best_d2 <= (r as f32 * self.cell).powi(2) {
                return best;
            }
        }
        if self.rings > MAX_RINGS {
            for (p, label) in self.grid.values().flatten() {
                let d2 = dist2(p, q);
                if d2 < best_d2 {
                    (best, best_d2) = (*label, d2);
                }
            }
        }
        best
    }
}

impl NearestPart {
    /// Distance from `q` (a member) to the nearest other stored point.
    fn nearest_other_dist(&self, q: &[f32; 3]) -> f32 {
        let (kx, ky, kz) = Self::key(q, self.cell);
        let mut best = f32::MAX;
        for r in 0..=self.rings.min(MAX_RINGS) {
            for dx in -r..=r {
                for dy in -r..=r {
                    for dz in -r..=r {
                        if dx.abs().max(dy.abs()).max(dz.abs()) != r {
                            continue;
                        }
                        for (p, _) in self
                            .grid
                            .get(&(kx + dx, ky + dy, kz + dz))
                            .into_iter()
                            .flatten()
                        {
                            let d2 = (p[0] - q[0]).powi(2)
                                + (p[1] - q[1]).powi(2)
                                + (p[2] - q[2]).powi(2);
                            if d2 > 0.0 && d2 < best {
                                best = d2;
                            }
                        }
                    }
                }
            }
            if best <= (r as f32 * self.cell).powi(2) {
                return best.sqrt();
            }
        }
        if self.rings > MAX_RINGS {
            for (p, _) in self.grid.values().flatten() {
                let d2 = dist2(p, q);
                if d2 > 0.0 && d2 < best {
                    best = d2;
                }
            }
        }
        if best == f32::MAX { 0.0 } else { best.sqrt() }
    }
}

fn dist2(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum()
}

fn point_key(p: &[f32; 3]) -> [u32; 3] {
    [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()]
}

/// Median and robust sigma (1.4826 x MAD) of `v`.
fn median_sigma(v: &mut [f32]) -> (f32, f32) {
    v.sort_by(f32::total_cmp);
    let med = v[v.len() / 2];
    let mut dev: Vec<f32> = v.iter().map(|x| (x - med).abs()).collect();
    dev.sort_by(f32::total_cmp);
    (med, 1.4826 * dev[dev.len() / 2])
}

/// Candidate horizontal levels of a point set: z-histogram bins (one sampling spacing wide) holding at
/// least `min_sub` points and at least as many as both neighbours, most populated first. Returns each
/// level's height (median of its bin and neighbours) and band (LEVEL_NOISE_SIGMAS robust sigmas).
fn horizontal_levels(pts: &[[f32; 3]], bin: f32, min_sub: usize) -> Vec<(f32, f32)> {
    let z0 = pts.iter().map(|p| p[2]).fold(f32::MAX, f32::min);
    let mut counts: CellMap<i32, usize> = CellMap::default();
    for p in pts {
        *counts
            .entry(((p[2] - z0) / bin).floor() as i32)
            .or_default() += 1;
    }
    let get = |b: i32| counts.get(&b).copied().unwrap_or(0);
    let mut peaks: Vec<(usize, i32)> = counts
        .iter()
        .filter(|&(&b, &c)| c >= min_sub && c >= get(b - 1) && c >= get(b + 1))
        .map(|(&b, &c)| (c, b))
        .collect();
    peaks.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    peaks
        .into_iter()
        .filter_map(|(_, b)| {
            let lo = z0 + (b - 1) as f32 * bin;
            let hi = z0 + (b + 2) as f32 * bin;
            let mut zs: Vec<f32> = pts
                .iter()
                .map(|p| p[2])
                .filter(|z| *z >= lo && *z < hi)
                .collect();
            if zs.len() < min_sub {
                return None;
            }
            let (z, sigma) = median_sigma(&mut zs);
            Some((z, LEVEL_NOISE_SIGMAS * sigma.max(MIN_NOISE_SIGMA_M)))
        })
        .collect()
}

/// Mean colour and spread (norm of per-channel std) of the points that have a colour.
fn colour_stats(
    pts: &[[f32; 3]],
    colour_of: &dyn Fn([f32; 3]) -> Option<[f32; 3]>,
) -> Option<([f32; 3], f32, usize)> {
    let cols: Vec<[f32; 3]> = pts.iter().filter_map(|&p| colour_of(p)).collect();
    if cols.is_empty() {
        return None;
    }
    let n = cols.len() as f32;
    let mut mean = [0.0f32; 3];
    for c in &cols {
        for k in 0..3 {
            mean[k] += c[k] / n;
        }
    }
    let var: f32 = cols
        .iter()
        .map(|c| (0..3).map(|k| (c[k] - mean[k]).powi(2)).sum::<f32>())
        .sum::<f32>()
        / n;
    Some((mean, var.sqrt(), cols.len()))
}

fn bbox_xy(pts: &[[f32; 3]]) -> [f32; 4] {
    pts.iter()
        .fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], |b, p| {
            [
                b[0].min(p[0]),
                b[1].min(p[1]),
                b[2].max(p[0]),
                b[3].max(p[1]),
            ]
        })
}

/// True when two colour samples (mean, spread) differ by more than each one's own spread.
fn colours_differ(
    a: Option<([f32; 3], f32, usize)>,
    b: Option<([f32; 3], f32, usize)>,
    min_n: usize,
) -> bool {
    let (Some((ca, sa, na)), Some((cb, sb, nb))) = (a, b) else {
        return false;
    };
    let d = (0..3).map(|k| (ca[k] - cb[k]).powi(2)).sum::<f32>().sqrt();
    na >= min_n && nb >= min_n && d > sa && d > sb
}

/// Number of equal angular sectors around a part in which a receptacle's walls are looked for.
const ENCLOSURE_SECTORS: usize = 8;

/// A receptacle encloses what rests in it: walls or a rim (points above its floor, outside the part's
/// footprint) stand around the part in more than half of the directions. An open top (a stove top, a
/// cabinet top) does not, so features attached to it are not split off by this rule.
fn enclosed_by(part: &[[f32; 3]], walls: &[[f32; 3]], min_per_sector: usize) -> bool {
    let n = part.len() as f32;
    let c = [
        part.iter().map(|p| p[0]).sum::<f32>() / n,
        part.iter().map(|p| p[1]).sum::<f32>() / n,
    ];
    let pb = bbox_xy(part);
    let mut hits = [0usize; ENCLOSURE_SECTORS];
    for w in walls {
        if w[0] >= pb[0] && w[0] <= pb[2] && w[1] >= pb[1] && w[1] <= pb[3] {
            continue;
        }
        let a = (w[1] - c[1]).atan2(w[0] - c[0]) + std::f32::consts::PI;
        let k =
            ((a / std::f32::consts::TAU) * ENCLOSURE_SECTORS as f32) as usize % ENCLOSURE_SECTORS;
        hits[k] += 1;
    }
    2 * hits.iter().filter(|&&h| h >= min_per_sector).count() > ENCLOSURE_SECTORS
}

/// The xy cells (one link radius wide) a part covers: its footprint, the column it owns above a support.
fn footprint(part: &[[f32; 3]], cell: f32) -> CellSet<(i32, i32)> {
    part.iter()
        .map(|p| ((p[0] / cell).floor() as i32, (p[1] / cell).floor() as i32))
        .collect()
}

/// Split off the bodies resting inside a receptacle in `pts` (see module docs): a horizontal level that
/// walls or a rim enclose, a part standing on it inside its footprint and touching it, and a colour change
/// at the contact. A resting body takes every point in the column above its footprint (a dark interior or a
/// sliver its gaps left behind) and rests on the level; the receptacle keeps `support_z`.
pub(crate) fn split_resting_on_levels(
    pts: &[[f32; 3]],
    support_z: f32,
    sc: &Scale,
    colour_of: &dyn Fn([f32; 3]) -> Option<[f32; 3]>,
) -> Vec<(Pts, f32)> {
    let (radius, min_sub) = (sc.radius, sc.min_sub);
    let mut rest: Pts = pts.to_vec();
    let mut out: Vec<(Pts, f32)> = Vec::new();
    if rest.len() < 2 * min_sub {
        return vec![(rest, support_z)];
    }
    for (z0, band) in horizontal_levels(pts, sc.sampling.max(1e-4), min_sub) {
        let level: Pts = rest
            .iter()
            .copied()
            .filter(|p| (p[2] - z0).abs() <= band)
            .collect();
        if level.len() < min_sub {
            continue;
        }
        let above: Pts = rest.iter().copied().filter(|p| p[2] > z0 + band).collect();
        let lb = bbox_xy(&level);
        // A resting part must have a point touching the level inside its
        // extent; without one no component can qualify, so skip the labelling.
        let in_lb = |p: &[f32; 3]| p[0] >= lb[0] && p[1] >= lb[1] && p[0] <= lb[2] && p[1] <= lb[3];
        if !above.iter().any(|p| p[2] <= z0 + band + radius && in_lb(p)) {
            continue;
        }
        let parts: Vec<Pts> = radius_components(&above, radius)
            .into_iter()
            .filter(|c| c.len() >= min_sub)
            .map(|c| c.iter().map(|&i| above[i]).collect())
            .collect();
        let mut taken: Vec<Pts> = Vec::new();
        for part in join_ceiling_truncated(parts, sc) {
            let pb = bbox_xy(&part);
            let z_min = part.iter().map(|p| p[2]).fold(f32::MAX, f32::min);
            let touches = z_min <= z0 + band + radius;
            let inside = pb[0] >= lb[0] && pb[1] >= lb[1] && pb[2] <= lb[2] && pb[3] <= lb[3];
            if !(touches && inside) {
                continue;
            }
            let mine: CellSet<[u32; 3]> = part.iter().map(point_key).collect();
            let walls: Pts = above
                .iter()
                .copied()
                .filter(|p| !mine.contains(&point_key(p)))
                .collect();
            if !enclosed_by(&part, &walls, (min_sub / ENCLOSURE_SECTORS).max(1)) {
                continue;
            }
            let contact: Pts = part
                .iter()
                .copied()
                .filter(|p| p[2] <= z_min + radius)
                .collect();
            let near: Pts = level
                .iter()
                .copied()
                .filter(|p| {
                    p[0] >= pb[0] - radius
                        && p[0] <= pb[2] + radius
                        && p[1] >= pb[1] - radius
                        && p[1] <= pb[3] + radius
                })
                .collect();
            if colours_differ(
                colour_stats(&contact, colour_of),
                colour_stats(&near, colour_of),
                min_sub / 4,
            ) {
                taken.push(part);
            }
        }
        for mut part in taken {
            let cells = footprint(&part, radius);
            let owns = |p: &[f32; 3]| {
                p[2] > z0 + band
                    && cells.contains(&(
                        (p[0] / radius).floor() as i32,
                        (p[1] / radius).floor() as i32,
                    ))
            };
            let mine: CellSet<[u32; 3]> = part.iter().map(point_key).collect();
            let column: Pts = rest
                .iter()
                .copied()
                .filter(|p| owns(p) && !mine.contains(&point_key(p)))
                .collect();
            part.extend(column);
            rest.retain(|p| !owns(p));
            out.push((part, z0));
        }
        if rest.len() < min_sub {
            break;
        }
    }
    if rest.len() >= min_sub || out.is_empty() {
        out.push((rest, support_z));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scale(h: f32) -> Scale {
        Scale {
            radius: link_radius_m(h),
            sampling: h,
            min_sub: 32,
            ceiling_z: 10.0,
        }
    }

    #[test]
    fn parts_cut_by_the_ceiling_are_not_split_by_their_gap() {
        let h = 0.002;
        // Two arcs of one rim, both sliced by a ceiling at z = 0.110, 12 mm apart.
        let mut pts = Vec::new();
        for k in 0..5 {
            pts.extend(grid_patch(0.0, 0.0, 0.102 + k as f32 * h, 12, 4, h));
            pts.extend(grid_patch(0.034, 0.0, 0.102 + k as f32 * h, 12, 4, h));
        }
        let colour = |p: [f32; 3]| -> Option<[f32; 3]> {
            Some(if p[0] < 0.03 {
                [0.1; 3]
            } else {
                [0.7, 0.5, 0.3]
            })
        };
        let open = Scale {
            ceiling_z: 10.0,
            ..scale(h)
        };
        assert_eq!(split_at_gaps(&pts, 0.0, &open, &colour).len(), 2);
        let clipped = Scale {
            ceiling_z: 0.110,
            ..scale(h)
        };
        assert_eq!(split_at_gaps(&pts, 0.0, &clipped, &colour).len(), 1);
    }

    fn grid_patch(x0: f32, y0: f32, z: f32, nx: usize, ny: usize, h: f32) -> Pts {
        let mut v = Vec::new();
        for i in 0..nx {
            for j in 0..ny {
                v.push([x0 + i as f32 * h, y0 + j as f32 * h, z]);
            }
        }
        v
    }

    #[test]
    fn gap_wider_than_link_radius_splits_two_patches() {
        let h = 0.002;
        let mut pts = grid_patch(0.0, 0.0, 0.1, 20, 20, h);
        pts.extend(grid_patch(0.038 + 0.012, 0.0, 0.1, 20, 20, h)); // 12 mm gap
        let colour = |p: [f32; 3]| -> Option<[f32; 3]> {
            Some(if p[0] < 0.045 {
                [0.1; 3]
            } else {
                [0.7, 0.5, 0.3]
            })
        };
        assert_eq!(split_at_gaps(&pts, 0.0, &scale(h), &colour).len(), 2);
        let same = |_p: [f32; 3]| -> Option<[f32; 3]> { Some([0.5; 3]) };
        assert_eq!(
            split_at_gaps(&pts, 0.0, &scale(h), &same).len(),
            1,
            "same colour across a gap is one body"
        );
    }

    #[test]
    fn spacing_matches_the_sampling_grid() {
        let h = 0.003;
        let pts = grid_patch(0.0, 0.0, 0.1, 60, 60, h);
        assert!((spacing_m(&pts) - h).abs() < 1e-4);
    }

    #[test]
    fn points_seen_as_a_thin_line_are_measured_quickly_and_exactly() {
        let pts: Pts = (0..40).map(|i| [0.01 * i as f32, 0.2, 0.05]).collect();
        let t = std::time::Instant::now();
        assert!((spacing_m(&pts) - 0.01).abs() < 1e-4);
        let halves = [pts[..20].to_vec(), pts[20..].to_vec()];
        let grid = NearestPart::new(&halves, 1e-4);
        assert_eq!(grid.nearest(&[0.05, 0.25, 0.05]), 0);
        assert_eq!(grid.nearest(&[0.35, 0.25, 0.05]), 1);
        assert!(t.elapsed().as_millis() < 200, "{:?}", t.elapsed());
    }

    #[test]
    fn continuous_patch_stays_whole() {
        let h = 0.002;
        let pts = grid_patch(0.0, 0.0, 0.1, 40, 20, h);
        let none = |_p: [f32; 3]| -> Option<[f32; 3]> { None };
        assert_eq!(split_at_gaps(&pts, 0.0, &scale(h), &none).len(), 1);
    }

    #[test]
    fn coloured_body_resting_in_a_receptacle_is_split_off() {
        let h = 0.002;
        let mut pts = walled_floor(h);
        for k in 1..15 {
            pts.extend(grid_patch(0.04, 0.04, 0.10 + k as f32 * h, 10, 10, h));
        }
        let colour = |p: [f32; 3]| -> Option<[f32; 3]> {
            let on_block =
                p[0] >= 0.039 && p[0] <= 0.059 && p[1] >= 0.039 && p[1] <= 0.059 && p[2] > 0.1005;
            Some(if on_block {
                [0.1, 0.1, 0.1]
            } else {
                [0.7, 0.5, 0.3]
            })
        };
        let parts = split_resting_on_levels(&pts, 0.0, &scale(h), &colour);
        assert_eq!(parts.len(), 2);
        let block = parts
            .iter()
            .find(|(_, z)| (*z - 0.10).abs() < 0.002)
            .expect("block rests on the floor");
        assert!(block.0.iter().all(|p| p[2] > 0.10));
    }

    fn walled_floor(h: f32) -> Pts {
        // A 10 cm floor at z = 0.10 with 2 cm walls around its edge.
        let mut pts = grid_patch(0.0, 0.0, 0.10, 50, 50, h);
        for k in 1..10 {
            let z = 0.10 + k as f32 * h;
            pts.extend(grid_patch(0.0, 0.0, z, 50, 1, h));
            pts.extend(grid_patch(0.0, 0.098, z, 50, 1, h));
            pts.extend(grid_patch(0.0, 0.0, z, 1, 50, h));
            pts.extend(grid_patch(0.098, 0.0, z, 1, 50, h));
        }
        pts
    }

    #[test]
    fn feature_on_an_open_top_is_not_split() {
        let h = 0.002;
        let mut pts = grid_patch(0.0, 0.0, 0.10, 50, 50, h);
        for k in 1..15 {
            pts.extend(grid_patch(0.04, 0.04, 0.10 + k as f32 * h, 10, 10, h));
        }
        let colour = |p: [f32; 3]| -> Option<[f32; 3]> {
            Some(if p[2] > 0.1005 {
                [0.1, 0.1, 0.1]
            } else {
                [0.7, 0.5, 0.3]
            })
        };
        assert_eq!(
            split_resting_on_levels(&pts, 0.0, &scale(h), &colour).len(),
            1
        );
    }

    #[test]
    fn same_colour_step_is_not_split() {
        let h = 0.002;
        let mut pts = grid_patch(0.0, 0.0, 0.10, 50, 50, h);
        for k in 1..15 {
            pts.extend(grid_patch(0.04, 0.04, 0.10 + k as f32 * h, 10, 10, h));
        }
        let colour = |_p: [f32; 3]| -> Option<[f32; 3]> { Some([0.5, 0.5, 0.5]) };
        assert_eq!(
            split_resting_on_levels(&pts, 0.0, &scale(h), &colour).len(),
            1
        );
    }
}
