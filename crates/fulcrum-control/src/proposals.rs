//! Sensor-relative motion suggestions. These kinematic rollouts rank proposals only.
//! The real wrist/payload sweep must independently approve every selected path.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
type Point = [f64; 3];

#[derive(Deserialize)]
struct Request {
    start: Point,
    end: Point,
    hover: f64,
    min: Point,
    max: Point,
    half: Point,
    obstacles: Vec<[f64; 6]>,
    via: Vec<Point>,
    #[serde(default)]
    experience: [i32; 4],
}
#[derive(Serialize)]
struct Route {
    id: usize,
    points: Vec<Point>,
    clearance: f64,
    length: f64,
    score: f64,
}
/// Minimum signed L-infinity separation of an axis-aligned payload
/// translating along a segment. Each face distance is affine in time.
/// Their upper envelope attains its minimum at an endpoint or intersection.
fn segment_gap(start: Point, end: Point, half: Point, obstacle: &[f64; 6]) -> f64 {
    let faces: [(f64, f64); 6] = std::array::from_fn(|k| {
        let axis = k / 2;
        let sign = if k % 2 == 0 { 1. } else { -1. };
        let radius = half[axis] + obstacle[axis + 3];
        (
            sign * (start[axis] - obstacle[axis]) - radius,
            sign * (end[axis] - start[axis]),
        )
    });
    let gap = |t: f64| {
        faces
            .iter()
            .map(|(b, m)| b + m * t)
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let mut best = gap(0.).min(gap(1.));
    for (i, &(b, m)) in faces.iter().enumerate() {
        for &(other, slope) in &faces[..i] {
            if slope != m {
                let t = (other - b) / (m - slope);
                if t > 0. && t < 1. {
                    best = best.min(gap(t));
                }
            }
        }
    }
    best
}

fn rollout(r: &Request, id: usize, via: &[Point]) -> Option<Route> {
    let [x, y, z] = r.start;
    let dx = r.end[0] - x;
    let dy = r.end[1] - y;
    let n = dx.hypot(dy).max(1e-6);
    let mut points = Vec::new();
    if z < r.hover - 0.01 {
        points.push([x, y, r.hover]);
    }
    for &[t, side, h] in via {
        points.push([
            x + dx * t - side * dy / n,
            y + dy * t + side * dx / n,
            r.hover + h,
        ]);
    }
    points.push([r.end[0], r.end[1], r.hover]);
    let mut prev = r.start;
    let mut length = 0.;
    let mut clearance = 1.0f64;
    for p in &points {
        if (0..3).any(|i| p[i] < r.min[i] || p[i] > r.max[i]) {
            return None;
        }
        let len = (0..3).map(|i| (p[i] - prev[i]).powi(2)).sum::<f64>().sqrt();
        length += len;
        for obstacle in &r.obstacles {
            clearance = clearance.min(segment_gap(prev, *p, r.half, obstacle));
        }
        prev = *p;
    }
    // Bound the influence of history. It must never waive a sweep or a workspace limit.
    let score = clearance.min(0.06) - 0.12 * length
        + if id == 0 { 0.015 } else { 0. }
        + 0.003 * r.experience[id].clamp(-3, 3) as f64;
    Some(Route {
        id,
        points,
        clearance,
        length,
        score,
    })
}
fn routes(r: Request) -> Result<Value, &'static str> {
    if r.obstacles.iter().any(|o| o[3..].iter().any(|h| *h < 0.))
        || r.via.len() > 3
        || r.obstacles.len() > 512
        || r.via.windows(2).any(|w| w[0][0] >= w[1][0])
        || r.via.iter().any(|&[t, d, h]| {
            !(0.1..=0.9).contains(&t) || d.abs() > 0.14 || !(0.0..=0.08).contains(&h)
        })
        || (0..3).any(|i| {
            r.min[i] >= r.max[i] || r.half[i] < 0. || r.start[i] < r.min[i] || r.start[i] > r.max[i]
        })
    {
        return Err("InvalidMotion");
    }
    let d = (r.half[0].max(r.half[1]) * 2.).clamp(0.04, 0.12);
    let variants = [
        r.via.as_slice(),
        &[[0.5, d, 0.02]],
        &[[0.5, -d, 0.02]],
        &[[0.5, 0., 0.06]],
    ];
    let mut options = std::thread::scope(|scope| {
        let tasks = variants
            .iter()
            .enumerate()
            .map(|(i, path)| {
                let req = &r;
                scope.spawn(move || rollout(req, i, path))
            })
            .collect::<Vec<_>>();
        tasks
            .into_iter()
            .filter_map(|h| h.join().ok().flatten())
            .collect::<Vec<_>>()
    });
    // History and route length cannot outrank a clear alternative.
    options.sort_by(|a, b| {
        (a.clearance <= 0.)
            .cmp(&(b.clearance <= 0.))
            .then_with(|| b.score.total_cmp(&a.score))
    });
    if options.is_empty() {
        return Err("NoWorkspaceRoute");
    }
    Ok(json!({"routes":options}))
}

pub fn evaluate(input: &[u8]) -> Value {
    let result = serde_json::from_slice::<Request>(input)
        .map_err(|_| "InvalidMotion")
        .and_then(routes);
    result.unwrap_or_else(|e| json!({"error":e}))
}

/// Reject depth on the background. A model can choose a rim direction or a
/// small lateral correction, never a blind vertical plunge.
pub fn contact_hint(center: Point, half: Point, point: Point, rim: bool) -> Option<[f64; 2]> {
    let [dx, dy, dz] = std::array::from_fn(|i| point[i] - center[i]);
    let d = dx.hypot(dy);
    if dz.abs() > half[2] + 0.005 || d > half[0].max(half[1]) * 1.1 {
        return None;
    }
    if rim {
        return (d > half[0].min(half[1]) * 0.35 && d > 0.).then(|| [dx / d, dy / d]);
    }
    let weight = (half[0].min(half[1]) * 0.5 / d.max(1e-6)).min(1.);
    Some([weight * dx, weight * dy])
}

#[cfg(test)]
mod tests {
    use super::*;
    fn req() -> Request {
        Request {
            start: [0., 0., 0.3],
            end: [0.4, 0., 0.3],
            hover: 0.3,
            min: [-1.; 3],
            max: [1.; 3],
            half: [0.04; 3],
            via: vec![],
            obstacles: vec![[0.2, 0., 0.3, 0.01, 0.01, 0.12]],
            experience: [0; 4],
        }
    }
    #[test]
    fn avoids_obstruction_even_when_cached() {
        let mut r = req();
        r.experience[0] = 100;
        let v = routes(r).unwrap();
        assert_ne!(v["routes"][0]["id"], 0);
        assert_eq!(v["routes"][0]["points"][1], json!([0.4, 0., 0.3]));
    }
    #[test]
    fn obstacle_between_samples_beats_cached_preference() {
        let mut r = req();
        r.half = [0.001; 3];
        r.obstacles = vec![[0.205, 0., 0.3, 0.001, 0.001, 0.001]];
        r.experience = [3, -3, -3, -3];
        let direct = rollout(&r, 0, &[]).unwrap();
        assert!((direct.clearance + 0.002).abs() < 1e-10);
        let ranked = routes(r).unwrap();
        assert_ne!(ranked["routes"][0]["id"], 0);
        assert!(ranked["routes"][0]["clearance"].as_f64().unwrap() > 0.);
    }

    #[test]
    fn diagonal_graze_and_stationary_payload() {
        let obs = [0.5, 0.75, 0., 0.125, 0.125, 0.125];
        assert_eq!(segment_gap([0.; 3], [1., 1., 0.], [0.; 3], &obs), 0.);
        assert_eq!(segment_gap([0.; 3], [0.; 3], [0.; 3], &obs), 0.625);
    }

    #[test]
    fn rejects_unbounded_motion() {
        let mut r = req();
        r.via = vec![[0.5, 0., -0.3]];
        assert!(routes(r).is_err());
        assert!(contact_hint([0.; 3], [0.03; 3], [0., 0., 0.25], false).is_none());
        assert_eq!(
            contact_hint([0.; 3], [0.05; 3], [0.04, 0., 0.], true),
            Some([1., 0.])
        );
    }
}

/// Simulation guard. Slow near the configured change in measured wrist force.
/// Negative means stop. Does not replace a hardware-rated controller.
#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_contact_scale(delta: f64, limit: f64) -> f64 {
    if !delta.is_finite() || !limit.is_finite() || limit <= 0. || delta.abs() >= limit {
        return -1.;
    }
    (2. * (1. - delta.abs() / limit)).min(1.)
}

/// Signed progress on the last commanded translation, in metres.
/// Ignore sub-millimetre corrections to avoid amplifying servo noise.
#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_progress(x: f64, y: f64, z: f64, dx: f64, dy: f64, dz: f64) -> f64 {
    let norm = x.hypot(y).hypot(z);
    if ![norm, dx, dy, dz].iter().all(|v| v.is_finite()) {
        return f64::NAN;
    }
    if norm < 0.02 {
        return 0.;
    }
    (x * dx + y * dy + z * dz) / norm
}
#[test]
fn sensor_feedback() {
    assert!(fulcrum_progress(1., 0., 0., -0.01, 0., 0.) < 0.);
    assert_eq!(fulcrum_progress(0., 0., 0., -0.01, 0., 0.), 0.);
    assert_eq!(fulcrum_contact_scale(3., 4.), 0.5);
    assert!(fulcrum_contact_scale(f64::NAN, 4.) < 0.);
    assert!(fulcrum_contact_scale(4., 4.) < 0.);
}
