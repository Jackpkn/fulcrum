//! Independent verification for a tall load on an exposed, shallow support.
//! A merged cluster remains merged in the world model.
fn fit(points: &[[f64; 6]], prior: &[f64; 12]) -> Option<[f64; 3]> {
    let [x, y, z, a, b, c, u, v, h, r, g, blue] = *prior;
    if !prior.iter().all(|n| n.is_finite())
        || a.min(b) <= 0.
        || c <= 0.
        || h < 2. * c
        || u.min(v) <= 0.
        || u.max(v) > a.max(b) * 1.1
    {
        return None;
    }
    let top = z + c;
    let radius = a.min(b);
    let mut sectors = [0usize; 8];
    let mut upper = Vec::new();
    for &[px, py, pz, red, green, bl] in points {
        let dx = px - x;
        let dy = py - y;
        let d = dx.hypot(dy);
        if !d.is_finite() || !pz.is_finite() || d > radius * 1.08 {
            continue;
        }
        if d > radius * 0.70 && (pz - top).abs() < 0.010 {
            let angle = dy.atan2(dx).rem_euclid(std::f64::consts::TAU);
            sectors[(angle * 8. / std::f64::consts::TAU) as usize % 8] += 1;
        }
        if pz > top + 0.012 {
            if pz > top + 3.0 * h {
                return None;
            }
            upper.push([px, py, pz, red, green, bl]);
        }
    }
    if sectors.iter().filter(|&&n| n >= 4).count() < 5 || upper.len() < 60 {
        return None;
    }
    let n = upper.len();
    let mut center = [0.; 3];
    let mut size = [0.; 3];
    for i in 0..3 {
        upper.sort_unstable_by(|a, b| a[i].total_cmp(&b[i]));
        let lo = upper[n / 50][i];
        let hi = upper[n - 1 - n / 50][i];
        center[i] = (lo + hi) / 2.;
        size[i] = (hi - lo) / 2.;
    }
    let shape = [
        size[0].min(size[1]) / u.min(v),
        size[0].max(size[1]) / u.max(v),
        size[2] / h,
    ];
    if !shape.iter().all(|q| (0.50..=1.45).contains(q))
        || (center[0] - x).hypot(center[1] - y) > radius * 0.55
    {
        return None;
    }
    if center[2] - size[2] - top > h * 0.65 {
        return None;
    }
    let mut error = 0.;
    for (i, reference) in [r, g, blue].iter().enumerate() {
        let channel = upper.iter().map(|p| p[i + 3]).sum::<f64>() / n as f64;
        error += (channel - reference).powi(2);
    }
    (error.sqrt() < 0.25).then_some(center)
}

/// # Safety
/// Caller supplies n XYZ + normalized RGB rows, 12 prior values and three writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn fulcrum_surface_fit(
    points: *const [f64; 6],
    n: usize,
    prior: *const [f64; 12],
    out: *mut [f64; 3],
) -> bool {
    if points.is_null() || prior.is_null() || out.is_null() || n > 16_777_216 {
        return false;
    }
    let Some(p) = fit(unsafe { std::slice::from_raw_parts(points, n) }, unsafe {
        &*prior
    }) else {
        return false;
    };
    unsafe { *out = p };
    true
}

#[test]
fn requires_support_color_height_and_span() {
    let mut cloud = Vec::new();
    let mut prior = [
        0., 0., 0., 0.08, 0.08, 0.01, 0.03, 0.03, 0.05, 0.5, 0.5, 0.5,
    ];
    for i in 0..120 {
        let t = i as f64 * std::f64::consts::TAU / 120.;
        cloud.push([0.075 * t.cos(), 0.075 * t.sin(), 0.01, 0., 0., 0.]);
    }
    assert!(fit(&cloud, &prior).is_none());
    for i in 0..120 {
        let t = i as f64 * std::f64::consts::TAU / 120.;
        for z in [0.025, 0.11] {
            cloud.push([0.03 * t.cos(), 0.03 * t.sin(), z, 0.5, 0.5, 0.5]);
        }
    }
    assert!(fit(&cloud, &prior).is_some());
    assert!(fit(&cloud[120..], &prior).is_none());
    prior[9] = 0.;
    assert!(fit(&cloud, &prior).is_none());
}
