//! Planar push physics with hidden load: infer where an object's weight is from how it turns.
//!
//! Model (quasi-static sliding, ellipsoidal friction limit surface, pusher sticks to the object).
//! With `c` the center of friction, `l` the friction length (max friction moment / max friction
//! force), contact `p`, `r = p - c`, and pusher velocity `v`:
//!
//! * force balance on the ellipsoid: `v_c / w = l^2 f / (r x f)`, so `r x v_c = w l^2`
//! * contact kinematics:             `v = v_c + w J r`,           so `r x v = r x v_c + w |r|^2`
//!
//! Adding them eliminates the unknown force, mass and friction coefficient:
//!
//! ```text
//!     w = (r x v) / (l^2 + |r|^2)          (turning law)
//!     v_c = v - w J r
//! ```
//!
//! Two consequences used here. Heading change per metre pushed is bounded by `1 / (2 l)`, reached
//! at lever arm `l`. And the turn observed in any push is a measurement of `c`, although no camera
//! can see it. `PushBelief` keeps the posterior over `(c, l)`; `plan_push` picks the contact and
//! direction with the least expected goal error under that posterior.
//!
//! Limits: slow sliding on a flat support, one contact region, rigid object. Rolling objects,
//! toppling and momentum are outside the model.

type V2 = [f64; 2];

fn cross(a: V2, b: V2) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

fn rot(a: V2, yaw: f64) -> V2 {
    let (s, c) = yaw.sin_cos();
    [c * a[0] - s * a[1], s * a[0] + c * a[1]]
}

/// Planar pose of the object's geometric center.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose2 {
    pub xy: V2,
    pub yaw: f64,
}

impl Pose2 {
    fn to_world(self, b: V2) -> V2 {
        let r = rot(b, self.yaw);
        [self.xy[0] + r[0], self.xy[1] + r[1]]
    }
}

/// Hidden support parameters, body frame relative to the geometric center.
#[derive(Clone, Copy, Debug)]
pub struct Load {
    pub center: V2,
    pub friction_len: f64,
}

/// Straight pusher motion: contact point (body frame), world direction and travel.
#[derive(Clone, Copy, Debug)]
pub struct Push {
    pub contact_body: V2,
    pub dir_world: V2,
    pub travel_m: f64,
}

/// Integrate the turning law along a straight push with a sticking contact.
pub fn predict(start: Pose2, push: &Push, load: &Load) -> Pose2 {
    const STEP_M: f64 = 0.005;
    let n = (push.travel_m / STEP_M).ceil().max(1.0);
    let ds = push.travel_m / n;
    let v = push.dir_world;
    let r_body = [
        push.contact_body[0] - load.center[0],
        push.contact_body[1] - load.center[1],
    ];
    let l2 = load.friction_len.powi(2) + r_body[0].powi(2) + r_body[1].powi(2);
    let contact0 = start.to_world(push.contact_body);
    let mut yaw = start.yaw;
    for _ in 0..n as usize {
        // Midpoint rule on the only free state; position follows from the sticking contact.
        let k1 = cross(rot(r_body, yaw), v) / l2;
        yaw += ds * cross(rot(r_body, yaw + 0.5 * ds * k1), v) / l2;
    }
    let p = rot(push.contact_body, yaw);
    Pose2 {
        xy: [
            contact0[0] + v[0] * push.travel_m - p[0],
            contact0[1] + v[1] * push.travel_m - p[1],
        ],
        yaw,
    }
}

/// Object being slid while the hand hides it from the camera: where the turning law says it is.
#[derive(Clone, Copy, Debug)]
pub struct PushedObject {
    pub key: fulcrum_types::ObjectKey,
    pub start: Pose2,
    pub push: Push,
    pub load: Load,
    pub half: [f64; 3],
    pub center_z: f64,
    /// End-effector position at first touch.
    pub touch_xy: V2,
}

impl PushedObject {
    /// Predicted long-axis segment `(a, b, radius)` with the end-effector at `ee_xy`.
    pub fn segment(&self, ee_xy: V2) -> ([f32; 3], [f32; 3], f32) {
        /// Prediction error allowed for over one push (m).
        const PAD_M: f64 = 0.012;
        let d = self.push.dir_world;
        let made = (ee_xy[0] - self.touch_xy[0]) * d[0] + (ee_xy[1] - self.touch_xy[1]) * d[1];
        // Once the hand backs off, the object stays where the furthest contact left it.
        let push = Push {
            travel_m: made.clamp(0.0, self.push.travel_m),
            ..self.push
        };
        let at = predict(self.start, &push, &self.load);
        let long = usize::from(self.half[1] > self.half[0]);
        let mut tip = [0.0; 2];
        tip[long] = (self.half[long] - self.half[1 - long]).max(0.0);
        let (a, b) = (at.to_world(tip), at.to_world([-tip[0], -tip[1]]));
        let p = |v: V2| [v[0] as f32, v[1] as f32, self.center_z as f32];
        (
            p(a),
            p(b),
            (self.half[1 - long].max(self.half[2]) + PAD_M) as f32,
        )
    }
}

const GRID_C: usize = 17;
const GRID_L: usize = 7;

/// Posterior over the hidden load on a fixed grid (no allocation after construction).
pub struct PushBelief {
    half: V2,
    cells: Vec<(Load, f64)>,
}

impl PushBelief {
    /// Prior: weight probably near the middle, but anywhere under the footprint is possible.
    pub fn new(half: V2) -> Self {
        // Mean distance of the footprint's support to its center, between a uniform face and
        // corner-only support.
        let l0 = 0.75 * half[0].hypot(half[1]);
        let mut cells = Vec::with_capacity(GRID_C * GRID_C * GRID_L);
        let unit = |i: usize, n: usize| 2.0 * i as f64 / (n - 1) as f64 - 1.0;
        for ix in 0..GRID_C {
            for iy in 0..GRID_C {
                for il in 0..GRID_L {
                    let (ux, uy) = (0.9 * unit(ix, GRID_C), 0.9 * unit(iy, GRID_C));
                    let ul = unit(il, GRID_L);
                    let log_w =
                        -0.5 * (ux * ux + uy * uy) / 0.45f64.powi(2) - 0.5 * (2.0 * ul).powi(2);
                    cells.push((
                        Load {
                            center: [ux * half[0], uy * half[1]],
                            friction_len: l0 * (0.6 * ul).exp(),
                        },
                        log_w,
                    ));
                }
            }
        }
        let mut b = Self { half, cells };
        b.normalize();
        b
    }

    fn normalize(&mut self) {
        let max = self
            .cells
            .iter()
            .map(|c| c.1)
            .fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = self.cells.iter().map(|c| (c.1 - max).exp()).sum();
        let z = max + sum.ln();
        self.cells.iter_mut().for_each(|c| c.1 -= z);
    }

    /// Bayes update from one executed push. Heavy-tailed so one bad camera frame cannot lock the
    /// belief onto a wrong load.
    pub fn observe(
        &mut self,
        before: Pose2,
        push: &Push,
        after: Pose2,
        sigma_yaw: f64,
        sigma_m: f64,
    ) {
        if push.travel_m < 0.01 {
            return;
        }
        for (load, log_w) in &mut self.cells {
            let p = predict(before, push, load);
            let turn = wrap(p.yaw - after.yaw) / sigma_yaw;
            // Sideways drift of the center; along the push it only reflects contact timing.
            let drift = cross(
                push.dir_world,
                [p.xy[0] - after.xy[0], p.xy[1] - after.xy[1]],
            ) / sigma_m;
            *log_w -= 2.0 * (1.0 + turn * turn / 3.0).ln() + 2.0 * (1.0 + drift * drift / 3.0).ln();
        }
        self.normalize();
    }

    pub fn mean(&self) -> Load {
        let mut m = Load {
            center: [0.0; 2],
            friction_len: 0.0,
        };
        for (l, w) in &self.cells {
            let w = w.exp();
            m.center[0] += w * l.center[0];
            m.center[1] += w * l.center[1];
            m.friction_len += w * l.friction_len;
        }
        m
    }

    /// Equal-weight quantile samples of the posterior (deterministic).
    fn samples<const N: usize>(&self) -> [Load; N] {
        let mut out = [self.cells[0].0; N];
        let (mut acc, mut k) = (0.0, 0);
        for (l, w) in &self.cells {
            acc += w.exp();
            while k < N && acc >= (k as f64 + 0.5) / N as f64 {
                out[k] = *l;
                k += 1;
            }
        }
        out
    }
}

pub fn wrap(a: f64) -> f64 {
    a.sin().atan2(a.cos())
}

/// Pusher constraints for `plan_push`.
#[derive(Clone, Copy, Debug)]
pub struct PushLimits {
    /// Keep the contact at least this far from the ends of a face (m).
    pub edge_margin_m: f64,
    /// Largest angle between push direction and face normal that still sticks (rad).
    pub cone_rad: f64,
    pub max_travel_m: f64,
}

/// Error left after `e` that later pushes cannot remove cheaply. Remaining distance is a resource:
/// by the turning bound `|dyaw| <= travel / (2 l)` it can still buy that much heading (half of it
/// is budgeted), so only the excess heading error counts in full.
fn cost_to_go(e: Pose2, goal: Pose2, l: &Load, arm2: f64) -> f64 {
    let d2 = (e.xy[0] - goal.xy[0]).powi(2) + (e.xy[1] - goal.xy[1]).powi(2);
    let turn = wrap(e.yaw - goal.yaw).abs();
    let excess = (turn - d2.sqrt() / (4.0 * l.friction_len)).max(0.0);
    d2 + arm2 * (4.0 * excess * excess + 0.5 * turn * turn)
}

/// Candidate pushes in order of expected cost-to-go, averaged over the posterior.
pub fn plan_push(b: &PushBelief, now: Pose2, goal: Pose2, lim: &PushLimits) -> Vec<Push> {
    const SAMPLES: usize = 24;
    const OFFSETS: i32 = 8;
    const ANGLES: i32 = 6;
    let loads: [Load; SAMPLES] = b.samples();
    let dist = (goal.xy[0] - now.xy[0]).hypot(goal.xy[1] - now.xy[1]);
    let toward = (goal.xy[1] - now.xy[1]).atan2(goal.xy[0] - now.xy[0]);
    let arm2 = b.half[0].powi(2) + b.half[1].powi(2);
    let mut scored: Vec<(f64, Push)> = Vec::new();
    for face in 0..4 {
        let axis = face % 2;
        let side = if face < 2 { -1.0 } else { 1.0 };
        let mut inward: V2 = [0.0; 2];
        inward[axis] = -side;
        let inward_yaw = now.yaw + inward[1].atan2(inward[0]);
        let reach = (b.half[1 - axis] - lim.edge_margin_m).max(0.0);
        for io in -OFFSETS..=OFFSETS {
            let mut contact: V2 = [0.0; 2];
            contact[axis] = side * b.half[axis];
            contact[1 - axis] = reach * io as f64 / OFFSETS as f64;
            for ia in -ANGLES..=ANGLES {
                let heading = toward + 0.6 * ia as f64 / ANGLES as f64;
                if wrap(heading - inward_yaw).abs() > lim.cone_rad {
                    continue;
                }
                for frac in [0.5, 0.75, 0.9, 1.0, 1.1] {
                    let push = Push {
                        contact_body: contact,
                        dir_world: [heading.cos(), heading.sin()],
                        travel_m: (dist * frac).min(lim.max_travel_m),
                    };
                    let cost = loads
                        .iter()
                        .map(|l| cost_to_go(predict(now, &push, l), goal, l, arm2))
                        .sum::<f64>()
                        / SAMPLES as f64;
                    scored.push((cost, push));
                }
            }
        }
    }
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    scored.into_iter().map(|s| s.1).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const HALF: V2 = [0.085, 0.030];
    const LIM: PushLimits = PushLimits {
        edge_margin_m: 0.012,
        cone_rad: 0.6,
        max_travel_m: 0.12,
    };

    fn at(x: f64, y: f64, yaw: f64) -> Pose2 {
        Pose2 { xy: [x, y], yaw }
    }

    /// Substitute the closed form back into the ellipsoid's normality condition it was derived from.
    #[test]
    fn turning_law_solves_the_limit_surface_equations() {
        let (l, r, v) = (0.05f64, [-0.03f64, 0.02f64], [1.0f64, 0.2f64]);
        let w = cross(r, v) / (l * l + r[0] * r[0] + r[1] * r[1]);
        let vc = [v[0] + w * r[1], v[1] - w * r[0]];
        // The force is parallel to v_c; the ellipsoid normal must then reproduce w.
        let f = vc;
        let w_from_force = (vc[0].hypot(vc[1]) / f[0].hypot(f[1])) * cross(r, f) / (l * l);
        assert!((w - w_from_force).abs() < 1e-9, "{w} vs {w_from_force}");
    }

    #[test]
    fn push_through_the_load_does_not_turn_and_turn_rate_is_bounded() {
        let load = Load {
            center: [0.04, 0.0],
            friction_len: 0.05,
        };
        let mk = |x| Push {
            contact_body: [x, -0.03],
            dir_world: [0.0, 1.0],
            travel_m: 0.1,
        };
        assert!(predict(at(0.0, 0.0, 0.0), &mk(0.04), &load).yaw.abs() < 1e-9);
        assert!(predict(at(0.0, 0.0, 0.0), &mk(0.0), &load).yaw < -0.3);
        for i in -8..=8 {
            let turn = predict(at(0.0, 0.0, 0.0), &mk(0.01 * i as f64), &load)
                .yaw
                .abs();
            assert!(turn <= 0.1 / (2.0 * load.friction_len) + 1e-9);
        }
    }

    #[test]
    fn belief_finds_a_hidden_load_and_drives_it_to_the_goal() {
        for center in [[0.05, 0.0], [-0.05, 0.01], [0.0, 0.0], [0.03, -0.015]] {
            let truth = Load {
                center,
                friction_len: 0.06,
            };
            let mut b = PushBelief::new(HALF);
            let goal = at(0.05, 0.25, 0.0);
            let mut pose = at(0.0, 0.0, 0.0);
            for _ in 0..5 {
                let push = plan_push(&b, pose, goal, &LIM)[0];
                let next = predict(pose, &push, &truth);
                b.observe(pose, &push, next, 0.03, 0.008);
                pose = next;
            }
            let err = (pose.xy[0] - goal.xy[0]).hypot(pose.xy[1] - goal.xy[1]);
            assert!(
                err < 0.02 && pose.yaw.abs() < 0.2,
                "{center:?}: {pose:?} {:?}",
                b.mean()
            );
        }
    }
}
