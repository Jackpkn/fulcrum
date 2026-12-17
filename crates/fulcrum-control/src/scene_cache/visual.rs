//! Fixed-view RGB-D innovations. Cache entries describe image tiles, never object IDs.
//! The static prediction stays anchored until a tile is refreshed, bounding slow drift.
const TILE: usize = 16;
const DEPTH_M: f32 = 0.004;
const COLOR: u8 = 12;

#[derive(Default)]
struct Summary {
    dirty: u32,
    nearer: u32,
    farther: u32,
    unknown: u32,
    bounds: [u32; 4],
}

fn update(
    w: usize,
    h: usize,
    rgb: &[u8],
    z: &[f32],
    colors: &mut [u8],
    depth: &mut [f32],
    features: &mut [f32],
) -> Summary {
    let mut s = Summary {
        bounds: [w as u32, h as u32, 0, 0],
        ..Default::default()
    };
    for y in (0..h).step_by(TILE) {
        for x in (0..w).step_by(TILE) {
            let right = (x + TILE).min(w);
            let bottom = (y + TILE).min(h);
            let pixels = (y..bottom).flat_map(|row| row * w + x..row * w + right);
            let mut changed = false;
            for i in pixels.clone() {
                let d = z[i] - depth[i];
                if !z[i].is_finite() || z[i] <= 0.0 || !depth[i].is_finite() || depth[i] <= 0.0 {
                    s.unknown += 1;
                } else if d < -DEPTH_M {
                    s.nearer += 1;
                } else if d > DEPTH_M {
                    s.farther += 1;
                } else if (3 * i..3 * i + 3).all(|k| rgb[k].abs_diff(colors[k]) <= COLOR) {
                    continue;
                }
                changed = true;
            }
            if !changed {
                continue;
            }
            s.dirty += 1;
            s.bounds = [
                s.bounds[0].min(x as u32),
                s.bounds[1].min(y as u32),
                s.bounds[2].max(right as u32),
                s.bounds[3].max(bottom as u32),
            ];
            let mut mean = [0f32; 4];
            for i in pixels {
                depth[i] = z[i];
                mean[3] += z[i];
                for c in 0..3 {
                    colors[i * 3 + c] = rgb[i * 3 + c];
                    mean[c] += rgb[i * 3 + c] as f32;
                }
            }
            let offset = 4 * (y / TILE * w.div_ceil(TILE) + x / TILE);
            features[offset..offset + 4]
                .copy_from_slice(&mean.map(|v| v / ((right - x) * (bottom - y)) as f32));
        }
    }
    if s.dirty == 0 {
        s.bounds = [0; 4];
    }
    s
}

/// Update a caller-owned per-camera cache. Invalidate depth on camera/calibration change.
/// # Safety
/// Disjoint buffers must hold 3WH bytes, WH floats, 3WH bytes, WH floats,
/// four floats per 16x16 tile (including partials), and eight output u32s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_visual_update(
    w: u32,
    h: u32,
    rgb: *const u8,
    z: *const f32,
    colors: *mut u8,
    depth: *mut f32,
    features: *mut f32,
    out: *mut u32,
) -> bool {
    use std::slice::{from_raw_parts as input, from_raw_parts_mut as output};
    if w == 0
        || h == 0
        || w > 16384
        || h > 16384
        || rgb.is_null()
        || z.is_null()
        || colors.is_null()
        || depth.is_null()
        || features.is_null()
        || out.is_null()
    {
        return false;
    }
    let (w, h) = (w as usize, h as usize);
    let n = w * h;
    unsafe {
        let s = update(
            w,
            h,
            input(rgb, n * 3),
            input(z, n),
            output(colors, n * 3),
            output(depth, n),
            output(features, 4 * w.div_ceil(TILE) * h.div_ceil(TILE)),
        );
        output(out, 8).copy_from_slice(&[
            s.dirty,
            s.nearer,
            s.farther,
            s.unknown,
            s.bounds[0],
            s.bounds[1],
            s.bounds[2],
            s.bounds[3],
        ]);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn anchor_and_partial_tiles() {
        let mut c = [0; 51];
        let mut d = [0.; 17];
        let mut f = [0.; 8];
        let mut run = |v, z| {
            let mut rgb = [0; 51];
            rgb[50] = v;
            let mut depth = [1.; 17];
            depth[16] = z;
            update(17, 1, &rgb, &depth, &mut c, &mut d, &mut f)
        };
        assert_eq!(run(0, 1.).unknown, 17);
        assert_eq!(run(10, 1.003).dirty, 0);
        assert_eq!(run(10, 1.006).farther, 1);
        assert_eq!(run(30, 1.006).bounds, [16, 0, 17, 1]);
        assert_eq!(run(30, 0.9).nearer, 1);
        assert_eq!(run(30, f32::NAN).unknown, 1);
        assert_eq!(run(30, 1.).unknown, 1);
        assert_eq!(f[6], 30.);
    }
}

/// A contact-dependent continuation must wait for the measured outcome.
/// Other lookahead can reuse a view only within the same sensor generation.
#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_visual_event(
    active: bool,
    contact: bool,
    same_view: bool,
    uncertain: bool,
) -> u8 {
    if active && contact {
        return 0;
    }
    if same_view && !uncertain { 1 } else { 2 }
}
#[test]
fn continuation_requires_evidence() {
    assert_eq!(fulcrum_visual_event(true, true, true, false), 0);
    assert_eq!(fulcrum_visual_event(true, false, true, false), 1);
    assert_eq!(fulcrum_visual_event(false, false, true, true), 2);
    assert_eq!(fulcrum_visual_event(false, false, false, false), 2);
}

/// Reserve a final observation for recovery. Speculation grants no motion
/// authority. Only an unchanged, independently tracked continuation can commit.
#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_lookahead(
    remaining: u32,
    visible: u32,
    required: u32,
    changed: bool,
    committing: bool,
) -> bool {
    if changed || required == 0 || visible < required {
        return false;
    }
    if committing {
        true
    } else {
        remaining >= 2 && visible > required
    }
}

#[test]
fn lookahead_needs_independent_evidence_and_recovery_budget() {
    assert!(fulcrum_lookahead(2, 3, 2, false, false));
    assert!(!fulcrum_lookahead(1, 3, 2, false, false));
    assert!(!fulcrum_lookahead(2, 2, 2, false, false));
    assert!(!fulcrum_lookahead(2, 2, 2, true, true));
    assert!(!fulcrum_lookahead(2, 1, 2, false, true));
    assert!(fulcrum_lookahead(0, 2, 2, false, true));
}
