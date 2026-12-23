//! A second arm that holds its camera where the working arm blocks the first one.
//!
//! The helper picks, from poses checked at start-up, the one that sees most of what matters, giving
//! more weight to objects no camera has seen lately. The working arm always has right of way: the helper
//! stays out of its workspace, stops at `KEEP_GAP_M` and backs away when the gap closes.

use crate::backend::{RobotBackend, solve_pose_ik};
use fulcrum_simd::CapsuleSetSoA;
use nalgebra::{Matrix3, Vector3};

const KEEP_GAP_M: f64 = 0.12; // the helper never moves closer to the working arm than this
const YIELD_GAP_M: f64 = 0.10; // expected gap below which the helper backs away
const LOOK_AHEAD_S: f64 = 0.5; // the working arm's approach is extrapolated this far
const TABLE_GAP_M: f64 = 0.10;
const MOVE_RAD_S: f64 = 0.5; // unhurried repositioning
const YIELD_RAD_S: f64 = 2.0; // below the arm's own speed limit
const ESCAPE_LOOK_S: f64 = 0.15; // compare ways out by the gap they give after this long
const PROBE_RAD: f64 = 0.01;
const DWELL_S: f64 = 3.0; // stay at a view at least this long
const SWITCH_GAIN: f64 = 0.20; // a new view must show this much more
const ENOUGH: f64 = 0.5; // a view that shows this share of what matters is kept
const POOR_FOR_S: f64 = 1.0; // a view must stay poor this long: an arm that only passes by is no reason to move
const HALF_FOV_COS: f64 = 0.891; // 27 degrees: inside the camera's vertical half angle
const JOINT_ROOM_RAD: f64 = 0.15; // distance every joint keeps from its stops at a view
const GRID: usize = 5; // look-at region samples per side when comparing wrist rolls
const IK_POS_TOL_M: f64 = 0.004;
const IK_ROT_TOL_RAD: f64 = 0.04;
const STILL_RAD: f64 = 1e-4;
const BLOCKED_FOR_S: f64 = 1.0; // give up a way that stays blocked this long
const MAX_LAG_RAD: f64 = 0.15; // joints this far behind their command are being held by something

/// Shortest distance between segments `a0 a1` and `b0 b1`.
fn segment_gap(a0: Vector3<f64>, a1: Vector3<f64>, b0: Vector3<f64>, b1: Vector3<f64>) -> f64 {
    let (u, v, w) = (a1 - a0, b1 - b0, a0 - b0);
    let (a, b, c, d, e) = (u.dot(&u), u.dot(&v), v.dot(&v), u.dot(&w), v.dot(&w));
    let den = a * c - b * b;
    let mut s = if den > 1e-12 {
        ((b * e - c * d) / den).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let t = if c > 1e-12 {
        ((b * s + e) / c).clamp(0.0, 1.0)
    } else {
        0.0
    };
    if a > 1e-12 {
        s = ((b * t - d) / a).clamp(0.0, 1.0);
    }
    (w + u * s - v * t).norm()
}

fn ends(c: &CapsuleSetSoA, i: usize) -> (Vector3<f64>, Vector3<f64>, f64) {
    let v = |x: f32, y: f32, z: f32| Vector3::new(x as f64, y as f64, z as f64);
    (
        v(c.ax[i], c.ay[i], c.az[i]),
        v(c.bx[i], c.by[i], c.bz[i]),
        c.rad[i] as f64,
    )
}

/// Smallest surface gap between two arms given as capsules (negative when they overlap).
pub fn arm_gap(a: &CapsuleSetSoA, b: &CapsuleSetSoA) -> f64 {
    let mut best = f64::INFINITY;
    for i in 0..a.len() {
        let (a0, a1, ra) = ends(a, i);
        for j in 0..b.len() {
            let (b0, b1, rb) = ends(b, j);
            best = best.min(segment_gap(a0, a1, b0, b1) - ra - rb);
        }
    }
    best
}

/// A place worth seeing. `owner` is the object it lies on, whose own body does not block it.
#[derive(Debug, Clone, Copy)]
pub struct Interest {
    pub point: Vector3<f64>,
    pub weight: f64,
    pub owner: usize,
}

/// A known object as an upright cylinder that can block the view.
#[derive(Debug, Clone, Copy)]
pub struct Blocker {
    pub center: Vector3<f64>,
    pub radius: f64,
    pub half_height: f64,
}

/// A helper configuration and the camera pose it gives (camera looks along its own -z).
#[derive(Debug, Clone)]
pub struct ViewPose {
    pub q: Vec<f64>,
    pub cam_pos: Vector3<f64>,
    pub cam_rot: Matrix3<f64>,
    /// The helper's own fingers at this view: they stand in front of its camera.
    pub fingers: CapsuleSetSoA,
}

/// Share (0..1) of the weighted `interests` that a camera at this pose sees.
pub fn view_score(
    view: &ViewPose,
    interests: &[Interest],
    arm: &CapsuleSetSoA,
    objects: &[Blocker],
) -> f64 {
    let axis = -view.cam_rot.column(2);
    let sees = |p: &Interest| {
        let ray = p.point - view.cam_pos;
        if ray.dot(&axis) < HALF_FOV_COS * ray.norm() {
            return false;
        }
        let blocked = |body: &CapsuleSetSoA| {
            (0..body.len()).any(|i| {
                let (a, b, r) = ends(body, i);
                segment_gap(view.cam_pos, p.point, a, b) < r
            })
        };
        !blocked(arm)
            && !blocked(&view.fingers)
            && !objects.iter().enumerate().any(|(k, o)| {
                let up = Vector3::z() * (o.half_height - o.radius).max(0.0);
                k != p.owner
                    && segment_gap(view.cam_pos, p.point, o.center - up, o.center + up)
                        < o.radius.min(o.half_height)
            })
    };
    let total: f64 = interests.iter().map(|p| p.weight).sum();
    let seen: f64 = interests.iter().filter(|p| sees(p)).map(|p| p.weight).sum();
    if total > 0.0 { seen / total } else { 0.0 }
}

/// World box and table height the helper must respect.
#[derive(Debug, Clone, Copy)]
pub struct KeepOut {
    pub min: [f64; 3],
    pub max: [f64; 3],
    /// Room for the working hand around its workspace. Without it the working arm's planner refuses to go
    /// near the helper, and the helper, never approached, does not move away.
    pub pad: f64,
    pub table_z: f64,
}

impl KeepOut {
    /// All capsules above the table and outside the working arm's box.
    fn allows(&self, caps: &CapsuleSetSoA) -> bool {
        (0..caps.len()).all(|i| {
            let (a, b, r) = ends(caps, i);
            (0..=8).all(|k| {
                let p = a + (b - a) * (k as f64 / 8.0);
                let pad = r + self.pad;
                let inside = (0..3).all(|d| p[d] > self.min[d] - pad && p[d] < self.max[d] + pad);
                !inside && (p.z - r > self.table_z + TABLE_GAP_M || caps.group[i] <= 2)
            })
        })
    }
}

/// What the helper did in the last control step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HelperState {
    Holding,
    Moving,
    /// Waiting because the next step would come too close to the working arm.
    Waiting,
    /// Backing away from the working arm.
    Yielding,
}

pub struct HelperArm {
    kin: Box<dyn RobotBackend + Send>,
    /// Camera poses first, then folded poses far from the working arm.
    views: Vec<ViewPose>,
    n_views: usize,
    /// Where to go, if anywhere: an index into `views`.
    goal: Option<usize>,
    keep_out: KeepOut,
    follow: bool,
    q: Vec<f64>,
    /// The helper's measured body.
    caps: CapsuleSetSoA,
    last_arm: Option<CapsuleSetSoA>,
    blocked_s: f64,
    at_view_s: f64,
    poor: bool,
    poor_s: f64,
    /// Views already used in the present search for something missing.
    tried: Vec<usize>,
    state: HelperState,
}

impl HelperArm {
    /// Check `eyes` (camera positions looking at `look_at`) and keep those the arm can hold safely.
    pub fn new(
        kin: Box<dyn RobotBackend + Send>,
        cam_in_hand: (Vector3<f64>, Matrix3<f64>),
        eyes: &[Vector3<f64>],
        look_at: Vector3<f64>,
        refuges: &[Vec<f64>],
        keep_out: KeepOut,
        follow: bool,
    ) -> Result<Self, String> {
        let home = kin.state().q;
        let mut views: Vec<ViewPose> = eyes
            .iter()
            .filter_map(|eye| reach_view(kin.as_ref(), &home, cam_in_hand, *eye, look_at, keep_out))
            .collect();
        let first = views
            .first()
            .ok_or("the helper arm can hold none of the camera poses")?;
        let q = first.q.clone();
        let mut caps = CapsuleSetSoA::default();
        let n_views = views.len();
        for refuge in refuges {
            kin.forward_kinematics_capsules(refuge, &mut caps);
            if keep_out.allows(&caps) {
                views.push(ViewPose {
                    q: refuge.clone(),
                    cam_pos: Vector3::zeros(),
                    cam_rot: Matrix3::identity(),
                    fingers: CapsuleSetSoA::default(),
                });
            }
        }
        if views.len() == n_views {
            return Err("the helper arm has no safe place to withdraw to".into());
        }
        kin.forward_kinematics_capsules(&q, &mut caps);
        Ok(Self {
            kin,
            views,
            n_views,
            goal: Some(0),
            keep_out,
            follow,
            q,
            caps,
            last_arm: None,
            blocked_s: 0.0,
            at_view_s: 0.0,
            poor: false,
            poor_s: 0.0,
            tried: Vec::new(),
            state: HelperState::Holding,
        })
    }

    pub fn views(&self) -> &[ViewPose] {
        &self.views[..self.n_views]
    }

    /// Commanded joint positions.
    pub fn q(&self) -> &[f64] {
        &self.q
    }

    /// The helper's own body, for the working arm's obstacle map.
    pub fn capsules(&self) -> &CapsuleSetSoA {
        &self.caps
    }

    pub fn state(&self) -> HelperState {
        self.state
    }

    fn body(&self, q: &[f64]) -> CapsuleSetSoA {
        let mut caps = CapsuleSetSoA::default();
        self.kin.forward_kinematics_capsules(q, &mut caps);
        caps
    }

    fn path_is_clear(&self, to: &[f64], arm: &CapsuleSetSoA) -> bool {
        (1..=8).all(|k| {
            let caps = self.body(&blend(&self.q, to, k as f64 / 8.0));
            self.keep_out.allows(&caps) && arm_gap(&caps, arm) >= KEEP_GAP_M
        })
    }

    /// Go to another view when this one has been poor for a while, the other shows clearly more and the
    /// way there is free. While something is `missing` this view evidently does not show it, whatever the
    /// geometry says: look from each other view in turn, the most promising first.
    pub fn choose(
        &mut self,
        interests: &[Interest],
        arm: &CapsuleSetSoA,
        objects: &[Blocker],
        missing: bool,
    ) {
        if !missing {
            self.tried.clear();
        }
        // Withdrawn or stopped on the way: any clear view is better than none. A helper that is to hold its
        // first view goes back to that one only.
        let here = self.goal.filter(|&g| g < self.n_views);
        let away = here.is_none() || !self.follow && here != Some(0);
        let settled = self.state == HelperState::Holding && self.at_view_s >= DWELL_S;
        if self.state == HelperState::Yielding || !(away || self.follow && settled) {
            return;
        }
        let now = match here {
            Some(g) if !away => view_score(&self.views[g], interests, arm, objects),
            _ => -SWITCH_GAIN,
        };
        self.poor = missing || now < ENOUGH;
        if !away && self.poor_s < POOR_FOR_S {
            return;
        }
        if let Some(g) = here.filter(|g| missing && !away && !self.tried.contains(g)) {
            self.tried.push(g);
        }
        // Once every view has been tried, the search is over and the best view counts again.
        let searching = missing && self.tried.len() < self.n_views;
        let worth = |i: usize, s: f64| {
            if !self.follow {
                i == 0
            } else if searching {
                !self.tried.contains(&i)
            } else {
                Some(i) != self.goal && s > now + SWITCH_GAIN
            }
        };
        let mut better: Vec<(usize, f64)> = self
            .views()
            .iter()
            .enumerate()
            .map(|(i, v)| (i, view_score(v, interests, arm, objects)))
            .filter(|&(i, s)| worth(i, s))
            .collect();
        better.sort_by(|a, b| b.1.total_cmp(&a.1));
        let free = better
            .into_iter()
            .find(|&(i, _)| self.path_is_clear(&self.views[i].q, arm));
        if let Some((i, _)) = free {
            self.goal = Some(i);
            self.at_view_s = 0.0;
            self.blocked_s = 0.0;
            (self.poor, self.poor_s) = (false, 0.0);
        }
    }

    /// Something new is looked for: every view may show it.
    pub fn restart_search(&mut self) {
        self.tried.clear();
    }

    /// One control step: move toward the chosen view, wait, or give way to the working arm. `measured` are
    /// the helper's joint angles, which trail the commanded ones.
    pub fn step(&mut self, dt_s: f64, arm: &CapsuleSetSoA, measured: &[f64]) -> HelperState {
        self.poor_s = if self.poor { self.poor_s + dt_s } else { 0.0 };
        self.caps = self.body(measured);
        let gap = arm_gap(&self.caps, arm);
        // How fast the working arm comes nearer; the helper's own motion is not a reason to flee.
        let closing = self.last_arm.as_ref().map_or(0.0, |before| {
            ((arm_gap(&self.caps, before) - gap) / dt_s).max(0.0)
        });
        self.last_arm = Some(arm.clone());
        if gap - closing * LOOK_AHEAD_S < YIELD_GAP_M {
            return self.back_away(dt_s, arm);
        }
        let to = self.goal.map(|g| self.views[g].q.clone());
        let Some(to) = to.filter(|to| span(&self.q, to) >= STILL_RAD) else {
            self.at_view_s += dt_s;
            self.state = HelperState::Holding;
            return self.state;
        };
        let far = span(&self.q, &to);
        let next = blend(&self.q, &to, (MOVE_RAD_S * dt_s / far).min(1.0));
        let caps = self.body(&next);
        let next_gap = arm_gap(&caps, arm);
        let free = self.keep_out.allows(&caps)
            && span(&next, measured) < MAX_LAG_RAD
            && (next_gap >= KEEP_GAP_M || next_gap > gap);
        self.state = if free {
            self.q = next;
            self.blocked_s = 0.0;
            HelperState::Moving
        } else {
            self.blocked_s += dt_s;
            if self.blocked_s > BLOCKED_FOR_S {
                (self.goal, self.blocked_s) = (None, 0.0);
            }
            HelperState::Waiting
        };
        self.state
    }

    /// Joint direction (largest component 1) that opens the gap fastest.
    fn uphill(&self, gap: f64, arm: &CapsuleSetSoA) -> Vec<f64> {
        let slope: Vec<f64> = (0..self.q.len())
            .map(|j| {
                let mut q = self.q.clone();
                q[j] += PROBE_RAD;
                arm_gap(&self.body(&q), arm) - gap
            })
            .collect();
        let top = slope.iter().fold(1e-9, |m: f64, v| m.max(v.abs()));
        slope.iter().map(|v| v / top).collect()
    }

    /// Give way: of the folded poses, the views and the steepest way out, follow the one that opens the gap
    /// most over a short look-ahead without entering the working arm's box or the table.
    fn back_away(&mut self, dt_s: f64, arm: &CapsuleSetSoA) -> HelperState {
        let spec = self.kin.spec();
        let gap = arm_gap(&self.body(&self.q), arm);
        let up = self.uphill(gap, arm);
        let clamped = |q: Vec<f64>| -> Vec<f64> {
            q.iter()
                .enumerate()
                .map(|(j, v)| v.clamp(spec.q_min[j], spec.q_max[j]))
                .collect()
        };
        let toward = |to: &[f64], t: f64| {
            let far = span(&self.q, to).max(STILL_RAD);
            blend(&self.q, to, (YIELD_RAD_S * t / far).min(1.0))
        };
        let climb = |t: f64| {
            let q = self.q.iter().zip(&up);
            clamped(q.map(|(v, u)| v + u * YIELD_RAD_S * t).collect())
        };
        let mut ways: Vec<(Option<usize>, Vec<f64>, Vec<f64>)> = self
            .views
            .iter()
            .enumerate()
            .filter(|(_, v)| span(&self.q, &v.q) > STILL_RAD)
            .map(|(i, v)| (Some(i), toward(&v.q, ESCAPE_LOOK_S), toward(&v.q, dt_s)))
            .collect();
        ways.push((None, climb(ESCAPE_LOOK_S), climb(dt_s)));
        let best = ways
            .into_iter()
            .filter_map(|(i, ahead, next)| {
                let there = self.body(&ahead);
                (self.keep_out.allows(&there) && self.keep_out.allows(&self.body(&next)))
                    .then(|| (i, arm_gap(&there, arm), next))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1));
        self.state = HelperState::Waiting;
        if let Some((i, later, next)) = best {
            if later > gap {
                (self.goal, self.q) = (i, next);
                self.at_view_s = 0.0;
                self.state = HelperState::Yielding;
            }
        }
        self.state
    }
}

fn span(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn blend(a: &[f64], b: &[f64], s: f64) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + (y - x) * s).collect()
}

fn fingers_of(caps: &CapsuleSetSoA) -> CapsuleSetSoA {
    let mut out = CapsuleSetSoA::default();
    for i in (0..caps.len()).filter(|&i| caps.is_finger[i] != 0) {
        out.push_tagged(
            [caps.ax[i], caps.ay[i], caps.az[i]],
            [caps.bx[i], caps.by[i], caps.bz[i]],
            caps.rad[i],
            caps.group[i],
            true,
        );
    }
    out
}

/// Evenly spread points over the working arm's table area.
fn table_area(k: KeepOut) -> Vec<Interest> {
    let at = |lo: f64, hi: f64, i: usize| lo + (hi - lo) * (i as f64 + 0.5) / GRID as f64;
    (0..GRID * GRID)
        .map(|i| Interest {
            point: Vector3::new(
                at(k.min[0], k.max[0], i / GRID),
                at(k.min[1], k.max[1], i % GRID),
                k.table_z + 0.03,
            ),
            weight: 1.0,
            owner: usize::MAX,
        })
        .collect()
}

/// Arm configuration whose camera sits at `eye` looking at `look_at`. Of eight wrist rolls, the one
/// whose own fingers hide least of the table.
fn reach_view(
    kin: &dyn RobotBackend,
    seed: &[f64],
    cam_in_hand: (Vector3<f64>, Matrix3<f64>),
    eye: Vector3<f64>,
    look_at: Vector3<f64>,
    keep_out: KeepOut,
) -> Option<ViewPose> {
    let z = (eye - look_at).normalize();
    let x = Vector3::z().cross(&z).try_normalize(1e-6)?;
    let y = z.cross(&x);
    let spec = kin.spec();
    let area = table_area(keep_out);
    (0..8)
        .filter_map(|k| {
            let (s, c) = (k as f64 * std::f64::consts::FRAC_PI_4).sin_cos();
            let cam_rot = Matrix3::from_columns(&[x * c + y * s, y * c - x * s, z]);
            let hand_rot = cam_rot * cam_in_hand.1.transpose();
            let hand_pos = eye - hand_rot * cam_in_hand.0;
            let (q, ep, er) = solve_pose_ik(kin, seed, &hand_pos, &hand_rot, 200);
            let mut caps = CapsuleSetSoA::default();
            kin.forward_kinematics_capsules(&q, &mut caps);
            if ep > IK_POS_TOL_M || er > IK_ROT_TOL_RAD || !keep_out.allows(&caps) {
                return None;
            }
            let room = (0..q.len())
                .map(|j| (q[j] - spec.q_min[j]).min(spec.q_max[j] - q[j]))
                .fold(f64::INFINITY, f64::min);
            if room < JOINT_ROOM_RAD {
                return None;
            }
            let view = ViewPose {
                q,
                cam_pos: eye,
                cam_rot,
                fingers: fingers_of(&caps),
            };
            let seen = view_score(&view, &area, &CapsuleSetSoA::default(), &[]);
            Some((seen, room, view))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)))
        .map(|(_, _, v)| v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(list: &[([f32; 3], [f32; 3], f32)]) -> CapsuleSetSoA {
        let mut c = CapsuleSetSoA::default();
        for &(a, b, r) in list {
            c.push_tagged(a, b, r, 5, false);
        }
        c
    }

    fn view(eye: [f64; 3], at: [f64; 3]) -> ViewPose {
        let (eye, at) = (Vector3::from(eye), Vector3::from(at));
        let z = (eye - at).normalize();
        let x = Vector3::z().cross(&z).normalize();
        ViewPose {
            q: vec![],
            cam_pos: eye,
            cam_rot: Matrix3::from_columns(&[x, z.cross(&x), z]),
            fingers: CapsuleSetSoA::default(),
        }
    }

    fn at(point: [f64; 3], weight: f64) -> Interest {
        Interest {
            point: Vector3::from(point),
            weight,
            owner: 0,
        }
    }

    #[test]
    fn the_gap_between_arms_is_measured_between_surfaces() {
        let a = caps(&[([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.05)]);
        // Crossing directions, closest at mid-length: end points alone would miss it.
        let b = caps(&[([0.5, -1.0, 0.3], [0.5, 1.0, 0.3], 0.05)]);
        assert!((arm_gap(&a, &b) - 0.2).abs() < 1e-6);
        let touching = caps(&[([0.5, -1.0, 0.08], [0.5, 1.0, 0.08], 0.05)]);
        assert!(arm_gap(&a, &touching) < 0.0);
        assert!(arm_gap(&a, &CapsuleSetSoA::default()).is_infinite());
    }

    #[test]
    fn a_view_blocked_by_the_working_arm_scores_lower_than_one_beside_it() {
        let arm = caps(&[([0.0, 0.3, 0.0], [0.0, 0.3, 1.0], 0.06)]);
        let spot = [at([0.0, 0.0, 0.05], 1.0)];
        let behind = view([0.0, 0.8, 0.5], [0.0, 0.0, 0.05]);
        let beside = view([0.7, 0.5, 0.5], [0.0, 0.0, 0.05]);
        assert_eq!(view_score(&behind, &spot, &arm, &[]), 0.0);
        assert_eq!(view_score(&beside, &spot, &arm, &[]), 1.0);
    }

    #[test]
    fn a_spot_behind_the_helpers_own_fingers_is_not_seen() {
        let none = CapsuleSetSoA::default();
        let spot = [at([0.0, 0.0, 0.0], 1.0)];
        let mut v = view([0.0, 0.8, 0.5], [0.0, 0.0, 0.0]);
        assert_eq!(view_score(&v, &spot, &none, &[]), 1.0);
        v.fingers = caps(&[([-0.02, 0.7, 0.4375], [0.02, 0.7, 0.4375], 0.01)]);
        assert_eq!(view_score(&v, &spot, &none, &[]), 0.0);
    }

    #[test]
    fn unseen_places_count_by_weight_and_a_view_away_from_them_sees_nothing() {
        let none = CapsuleSetSoA::default();
        let spots = [at([0.0, 0.0, 0.0], 3.0), at([3.0, 0.0, 0.0], 1.0)];
        let v = view([0.0, 0.8, 0.5], [0.0, 0.0, 0.0]);
        assert!((view_score(&v, &spots, &none, &[]) - 0.75).abs() < 1e-9);
        let wall = [
            Blocker {
                center: Vector3::new(9.0, 9.0, 9.0),
                radius: 0.01,
                half_height: 0.01,
            },
            Blocker {
                center: Vector3::new(0.0, 0.4, 0.25),
                radius: 0.05,
                half_height: 0.05,
            },
        ];
        assert_eq!(view_score(&v, &spots[..1], &none, &wall), 0.0);
        assert_eq!(view_score(&v, &[], &none, &[]), 0.0);
    }

    #[test]
    fn the_working_arms_box_and_the_table_are_kept_free() {
        let k = KeepOut {
            min: [0.0; 3],
            max: [0.5; 3],
            pad: 0.03,
            table_z: 0.0,
        };
        assert!(!k.allows(&caps(&[([0.2, 1.0, 0.3], [0.2, 0.4, 0.3], 0.05)])));
        assert!(!k.allows(&caps(&[([0.2, 1.0, 0.3], [0.2, 1.0, 0.1], 0.05)])));
        assert!(k.allows(&caps(&[([0.2, 1.0, 0.3], [0.2, 0.7, 0.3], 0.05)])));
    }
}
