//! What must be true, read from the simulator. Only the judge uses this.

use fulcrum_mujoco::MujocoBackend;
use nalgebra::{Quaternion, UnitQuaternion, Vector3};

/// A box in the frame of a body (the world when `frame` is `None`).
#[derive(Clone, Debug)]
pub struct Area {
    pub frame: Option<String>,
    pub lo: [f64; 3],
    pub hi: [f64; 3],
}

impl Area {
    /// Round a point on the table, up to a height.
    pub fn spot(xy: [f64; 2], tol: f64, top: f64) -> Self {
        Self {
            frame: None,
            lo: [xy[0] - tol, xy[1] - tol, -0.01],
            hi: [xy[0] + tol, xy[1] + tol, top],
        }
    }

    fn contains(&self, mj: &MujocoBackend, p: Vector3<f64>) -> bool {
        let local = match &self.frame {
            None => p,
            Some(f) => match pose(mj, f) {
                Some((o, r)) => r.inverse() * (p - o),
                None => return false,
            },
        };
        (0..3).all(|i| (self.lo[i]..=self.hi[i]).contains(&local[i]))
    }
}

#[derive(Clone, Debug)]
pub enum Goal {
    /// One of `things` has its body origin inside `area`, leans at most `max_tilt_rad` and is let go.
    Within {
        things: Vec<String>,
        area: Area,
        max_tilt_rad: f64,
    },
    /// A joint has reached a value, for example a cap turned down its thread.
    Reached { joint: String, at_least: f64 },
    /// Two points of a thing are still this far from each other: it is not crumpled.
    Apart {
        points: [String; 2],
        at_least_m: f64,
    },
}

impl Goal {
    pub fn within(thing: &str, area: Area) -> Self {
        Self::Within {
            things: vec![thing.into()],
            area,
            max_tilt_rad: std::f64::consts::PI,
        }
    }

    pub fn holds(&self, mj: &MujocoBackend) -> bool {
        match self {
            Self::Within {
                things,
                area,
                max_tilt_rad,
            } => things.iter().any(|t| {
                pose(mj, t).is_some_and(|(p, r)| {
                    area.contains(mj, p)
                        && (r * Vector3::z()).angle(&Vector3::z()) <= *max_tilt_rad
                        && !mj.robot_touches(t)
                })
            }),
            Self::Apart { points, at_least_m } => {
                let [a, b] = points.each_ref().map(|p| pose(mj, p));
                a.zip(b)
                    .is_some_and(|(a, b)| (a.0 - b.0).norm() >= *at_least_m)
            }
            Self::Reached { joint, at_least } => mj.joint_qpos(joint) >= *at_least,
        }
    }
}

/// A goal with the words shown in reports.
#[derive(Clone, Debug)]
pub struct Milestone {
    pub label: String,
    pub goal: Goal,
    /// Counts once it was true at any time; otherwise it must be true at the end.
    pub ever: bool,
}

impl Milestone {
    pub fn at_end(label: impl Into<String>, goal: Goal) -> Self {
        Self {
            label: label.into(),
            goal,
            ever: false,
        }
    }

    pub fn ever(label: impl Into<String>, goal: Goal) -> Self {
        Self {
            ever: true,
            ..Self::at_end(label, goal)
        }
    }
}

pub fn pose(mj: &MujocoBackend, body: &str) -> Option<(Vector3<f64>, UnitQuaternion<f64>)> {
    let (p, q) = mj.body_pose(body)?;
    Some((
        Vector3::from(p),
        UnitQuaternion::new_normalize(Quaternion::new(q[0], q[1], q[2], q[3])),
    ))
}
