//! A second physical Panda in the same world that holds a camera for the working arm.
//!
//! It moves by its own joint motors and reports its joint angles; the working arm's controller sees it only
//! through the shared world memory (an extra depth view, plus the helper's own body as an obstacle).

use crate::backend::{MujocoBackend, held_ball, workspace_grid};
use crate::depth_sensor::misplace;
use fulcrum_control::RobotBackend;
use fulcrum_control::helper_view::{Blocker, HelperArm, HelperState, Interest, KeepOut};
use fulcrum_memory::{VisibilityGrid, WorldMemory};
use fulcrum_simd::{CapsuleSetSoA, DepthCameraSpec, PointCloudSoA};
use fulcrum_types::{RobotSpec, VisibilityState};
use nalgebra::{Matrix3, Vector3};
use std::f64::consts::{FRAC_PI_4, SQRT_2};
use std::sync::Mutex;

pub(crate) const PREFIX: &str = "h_";
const CONTROL_EVERY: u64 = 8; // simulation steps between helper commands (125 Hz)
const AUDIT_EVERY: u64 = 20;
const CHOOSE_EVERY: u64 = 256;
const HAND_CLEARANCE_M: f64 = 0.05; // between the working hand at its workspace edge and the helper
const AUDIT_CAP_M: f64 = 0.5;
const STILL_RAD_S: f64 = 0.05; // use the view only while the camera is steady
const UNSEEN_NS: u64 = 300_000_000;
const LOST_NS: u64 = 1_500_000_000; // an object unseen this long is searched for
const HIDDEN_CELLS: usize = 6; // fewer hidden map cells at the goal do not matter
const OBJECT_PAD_M: f64 = 0.02; // hidden cells this close to an object are its own inside and edge
const UNSEEN_WEIGHT: f64 = 3.0;
const HIDDEN_SPACE_WEIGHT: f64 = 1.0; // all hidden space together, relative to all objects together
const HIDDEN_GOAL_WEIGHT: f64 = 2.0; // the same for hidden space where the hand is going
const GOAL_RADIUS_M: f64 = 0.10;
const HIDDEN_SAMPLES: usize = 60;
const BODY_POINT_STEP_M: f32 = 0.016;
const BODY_NEAR_M: f32 = 0.45; // helper surface this near to the working arm is put in its obstacle map

/// Where a second Panda stands. Without a gripper motor its fingers stay closed.
#[derive(Debug, Clone, Copy)]
pub struct SecondArm {
    pub base: [f64; 2],
    pub yaw_rad: f64,
    pub gripper: bool,
}

/// Placement and behaviour of the helper arm.
#[derive(Debug, Clone)]
pub struct HelperSetup {
    pub base: [f64; 2],
    pub base_yaw_rad: f64,
    /// Camera positions to consider, best guess first.
    pub eyes: Vec<[f64; 3]>,
    pub look_at: [f64; 3],
    /// Choose views while working; otherwise hold the first one.
    pub follow: bool,
    /// Always true in use; false only to show what giving way prevents.
    pub gives_way: bool,
    /// Fixed error between where the helper camera is and where it is believed to be (m, rad).
    pub calibration_error: ([f64; 3], [f64; 3]),
}

/// What the independent checks saw.
#[derive(Debug, Clone, Copy)]
pub struct HelperAudit {
    pub min_gap_m: f64,
    pub moves: u32,
    pub yields: u32,
    pub steady_share: f64,
}

/// What the last look at the world memory showed.
#[derive(Default)]
struct Seen {
    interests: Vec<Interest>,
    objects: Vec<Blocker>,
    /// An object is lost, or the place the hand must go to is still hidden.
    missing: bool,
    /// Ball around the object in the working hand.
    held: Option<([f32; 3], f32)>,
    goal: Option<Vector3<f64>>,
}

pub(crate) struct Helper {
    arm: HelperArm,
    setup: HelperSetup,
    seen: Mutex<Seen>,
    goal: Option<Vector3<f64>>,
    /// Space the fixed cameras cannot see. The working arm may not enter it until the helper shows it.
    hidden: Mutex<Option<VisibilityGrid>>,
    ticks: u64,
    steady_ticks: u64,
    last: HelperState,
    audit: HelperAudit,
}

/// Panda poses with the hand drawn back over its own base, straight and turned to either side.
fn folded() -> Vec<Vec<f64>> {
    [0.0, 0.9, -0.9]
        .map(|turn| vec![turn, -1.55, 0.0, -2.95, 0.0, 1.75, FRAC_PI_4])
        .to_vec()
}

/// Map cells near `goal` that no camera shows now, apart from the insides of known objects.
fn still_hidden(mem: &WorldMemory, goal: Vector3<f64>, objects: &[Blocker]) -> usize {
    let Some(f) = mem.visibility.as_ref().map(|v| v.frontier()) else {
        return 0;
    };
    (0..f.len())
        .map(|i| Vector3::new(f.x[i], f.y[i], f.z[i]).map(f64::from))
        .filter(|p| (p - goal).xy().norm() < GOAL_RADIUS_M)
        .filter(|p| {
            objects
                .iter()
                .all(|o| (p - o.center).xy().norm() > o.radius * SQRT_2 + OBJECT_PAD_M)
        })
        .count()
}

fn joint(i: usize) -> String {
    format!("{PREFIX}joint{}", i + 1)
}

fn motor(i: usize) -> String {
    format!("{PREFIX}act{}", i + 1)
}

/// Copy the Panda of `xml` to the helper's base, with gravity compensation and position motors.
pub(crate) fn with_second_panda(xml: &str, setup: SecondArm) -> Result<String, String> {
    let start = xml
        .find("<body name=\"link0\"")
        .ok_or("no Panda in the scene to copy")?;
    let (mut depth, mut at) = (0usize, start);
    let end = loop {
        let open = xml[at..].find("<body").map_or(usize::MAX, |k| at + k);
        let close = at + xml[at..].find("</body>").ok_or("unbalanced Panda XML")?;
        if open < close {
            depth += 1;
            at = open + 5;
        } else {
            depth -= 1;
            at = close + 7;
            if depth == 0 {
                break at;
            }
        }
    };
    let (s, c) = (0.5 * setup.yaw_rad).sin_cos();
    let mut arm = xml[start..end]
        .replace("name=\"", &format!("name=\"{PREFIX}"))
        .replace("<body ", "<body gravcomp=\"1\" ")
        .replacen(
            "pos=\"0 0 0\"",
            &format!(
                "pos=\"{:.4} {:.4} 0\" quat=\"{c:.6} 0 0 {s:.6}\"",
                setup.base[0], setup.base[1]
            ),
            1,
        );
    if !setup.gripper {
        // The closed fingers are not used; a stiff spring holds them.
        arm = arm.replace("class=\"finger\"/>", "class=\"finger\" stiffness=\"900\"/>");
    }
    let mut motors: String = (0..7)
        .map(|i| {
            let (kp, kv, f) = if i < 4 { (4000, 110, 87) } else { (1200, 24, 12) };
            format!(
                "    <position name=\"{}\" joint=\"{}\" kp=\"{kp}\" kv=\"{kv}\" forcerange=\"-{f} {f}\"/>\n",
                motor(i),
                joint(i)
            )
        })
        .collect();
    let mut out = String::with_capacity(xml.len() + arm.len());
    out.push_str(&xml[..end]);
    out.push('\n');
    out.push_str(&arm);
    out.push_str(&xml[end..]);
    if setup.gripper {
        motors.push_str(&format!(
            "    <position name=\"{PREFIX}grip\" joint=\"{PREFIX}finger_joint1\" kp=\"650\" kv=\"28\" ctrlrange=\"0 0.04\" forcerange=\"-80 80\"/>\n"
        ));
        let couple = format!(
            "    <joint joint1=\"{PREFIX}finger_joint1\" joint2=\"{PREFIX}finger_joint2\" polycoef=\"0 1 0 0 0\"/>\n"
        );
        out = out.replacen("  </equality>", &format!("{couple}  </equality>"), 1);
    }
    Ok(out.replacen("  </actuator>", &format!("{motors}  </actuator>"), 1))
}

/// Put the second arm at rest with an open hand.
pub(crate) fn park_second_arm(mj: &mut MujocoBackend, home: &[f64]) -> Result<(), String> {
    for (i, &q) in home.iter().enumerate() {
        mj.place_joint(&joint(i), &motor(i), q)?;
    }
    mj.set_target(&format!("{PREFIX}grip"), 0.04);
    Ok(())
}

impl Helper {
    pub(crate) fn new(main: &MujocoBackend, setup: HelperSetup) -> Result<Self, String> {
        let kin = MujocoBackend::mirror_of(main.model_xml(), &format!("{PREFIX}ee_tip"))?;
        let camera = format!("{PREFIX}wrist_cam");
        let (_, cam) = kin
            .render_depth_raycast(&camera, 4, 3)
            .ok_or("the helper has no camera")?;
        let hand = kin.forward_kinematics(&kin.state().q);
        let to_hand = hand.ee_rot.transpose();
        let cam_in_hand = (
            to_hand * (Vector3::from(cam.cam_pos.map(f64::from)) - hand.ee_pos),
            to_hand * Matrix3::from_row_slice(&cam.cam_rot.map(f64::from)),
        );
        let spec = main.spec();
        let keep_out = KeepOut {
            min: spec.workspace_min_m,
            max: spec.workspace_max_m,
            pad: spec.palm_half_width_m + HAND_CLEARANCE_M,
            table_z: 0.0,
        };
        let eyes: Vec<_> = setup.eyes.iter().map(|e| Vector3::from(*e)).collect();
        let look_at = Vector3::from(setup.look_at);
        let arm = HelperArm::new(
            Box::new(kin),
            cam_in_hand,
            &eyes,
            look_at,
            &folded(),
            keep_out,
            setup.follow,
        )?;
        Ok(Self {
            arm,
            setup,
            seen: Mutex::default(),
            goal: None,
            hidden: Mutex::new(None),
            ticks: 0,
            steady_ticks: 0,
            last: HelperState::Holding,
            audit: HelperAudit {
                min_gap_m: AUDIT_CAP_M,
                moves: 0,
                yields: 0,
                steady_share: 1.0,
            },
        })
    }

    pub(crate) fn place(&self, main: &mut MujocoBackend) -> Result<(), String> {
        (0..self.arm.q().len())
            .try_for_each(|i| main.place_joint(&joint(i), &motor(i), self.arm.q()[i]))
    }

    pub(crate) fn views(&self) -> usize {
        self.arm.views().len()
    }

    pub(crate) fn audit(&self) -> HelperAudit {
        HelperAudit {
            steady_share: self.steady_ticks as f64 / (self.ticks / CONTROL_EVERY).max(1) as f64,
            ..self.audit
        }
    }

    fn steady(&self, main: &MujocoBackend) -> bool {
        (0..self.arm.q().len()).all(|i| main.joint_velocity(&joint(i)).abs() < STILL_RAD_S)
    }

    /// Once per simulation step, before the step is taken.
    pub(crate) fn tick(&mut self, main: &mut MujocoBackend) {
        self.ticks += 1;
        if self.ticks % AUDIT_EVERY == 0 {
            let gap = main.tree_gap(&format!("{PREFIX}link0"), AUDIT_CAP_M);
            self.audit.min_gap_m = self.audit.min_gap_m.min(gap);
        }
        if self.ticks % CONTROL_EVERY != 0 {
            return;
        }
        let mut other = CapsuleSetSoA::default();
        main.forward_kinematics_capsules(&main.state().q, &mut other);
        if let Some((c, r)) = self.seen.lock().expect("helper view lock").held {
            other.push_tagged(c, c, r, u16::MAX, false);
        }
        if self.ticks % CHOOSE_EVERY == 0 {
            let seen = self.seen.lock().expect("helper view lock");
            let moved = |a: Vector3<f64>, b: Vector3<f64>| (a - b).xy().norm() > GOAL_RADIUS_M;
            if seen
                .goal
                .is_some_and(|g| self.goal.is_none_or(|old| moved(g, old)))
            {
                self.arm.restart_search();
                self.goal = seen.goal;
            }
            self.arm
                .choose(&seen.interests, &other, &seen.objects, seen.missing);
        }
        let dt = CONTROL_EVERY as f64 * main.spec().control_dt_s;
        let none = CapsuleSetSoA::default();
        let measured = self.joints(main);
        let now = self.arm.step(
            dt,
            if self.setup.gives_way { &other } else { &none },
            &measured,
        );
        if now != self.last {
            self.audit.moves += u32::from(now == HelperState::Moving);
            self.audit.yields += u32::from(now == HelperState::Yielding);
        }
        self.last = now;
        self.steady_ticks += u64::from(self.steady(main));
        for (i, q) in self.arm.q().iter().enumerate() {
            main.set_target(&motor(i), *q);
        }
    }

    /// The helper's depth view with its believed camera pose, while the camera is steady.
    pub(crate) fn frame(&self, main: &MujocoBackend) -> Option<(Vec<f32>, DepthCameraSpec)> {
        if !self.steady(main) {
            return None;
        }
        let (mut depth, mut cam) =
            main.render_depth_raycast(&format!("{PREFIX}wrist_cam"), 96, 72)?;
        // Its own closed fingers stand right in front of the lens.
        depth
            .iter_mut()
            .filter(|d| **d < 0.125)
            .for_each(|d| *d = 0.0);
        misplace(&mut cam, self.setup.calibration_error);
        Some((depth, cam))
    }

    pub(crate) fn capsules(&self) -> &CapsuleSetSoA {
        self.arm.capsules()
    }

    /// Put the helper's body, known from its joints, into the working arm's obstacle points.
    pub(crate) fn add_body(&self, near: [f32; 3], cloud: &mut PointCloudSoA) {
        let c = self.arm.capsules();
        for i in 0..c.len() {
            let a = Vector3::new(c.ax[i], c.ay[i], c.az[i]);
            let d = Vector3::new(c.bx[i], c.by[i], c.bz[i]) - a;
            let r = c.rad[i];
            let n = (d.norm() / BODY_POINT_STEP_M).ceil().max(1.0) as usize;
            let u = d.try_normalize(1e-6).unwrap_or(Vector3::z());
            let e = if u.x.abs() < 0.9 {
                Vector3::x()
            } else {
                Vector3::y()
            };
            let v = u.cross(&e).normalize();
            let w = u.cross(&v);
            let m = ((std::f32::consts::TAU * r / BODY_POINT_STEP_M).ceil() as usize).max(4);
            for k in 0..=n {
                let axis = a + d * (k as f32 / n as f32);
                if (axis - Vector3::from(near)).norm() > BODY_NEAR_M {
                    continue;
                }
                for j in 0..m {
                    let (s, t) = (std::f32::consts::TAU * j as f32 / m as f32).sin_cos();
                    let p = axis + (v * t + w * s) * r;
                    cloud.push([p.x, p.y, p.z]);
                }
            }
        }
    }

    /// The surface of the space that the `fixed` camera frames leave hidden behind objects.
    fn hidden_space(
        &self,
        spec: &RobotSpec,
        mem: &WorldMemory,
        fixed: &[(Vec<f32>, DepthCameraSpec)],
        robot: &CapsuleSetSoA,
        now_ns: u64,
    ) -> Vec<Vector3<f64>> {
        let frames: Vec<(&[f32], DepthCameraSpec)> =
            fixed.iter().map(|(d, c)| (d.as_slice(), *c)).collect();
        let mut grid = self.hidden.lock().expect("hidden space lock");
        let grid = grid.get_or_insert_with(|| workspace_grid(spec, &mem.cfg));
        let sigma = mem.cfg.tracking_sigma_m;
        grid.update_shadows(
            &mem.esdf,
            &frames,
            robot,
            held_ball(&mem.objects),
            sigma,
            now_ns,
        );
        let f = grid.frontier();
        let mut cells: Vec<[f32; 3]> = (0..f.len()).map(|i| [f.x[i], f.y[i], f.z[i]]).collect();
        // The map has no fixed order; sort so that the same scene always gives the same samples.
        cells.sort_by(|a, b| {
            a[0].total_cmp(&b[0])
                .then(a[1].total_cmp(&b[1]))
                .then(a[2].total_cmp(&b[2]))
        });
        cells
            .into_iter()
            .map(|c| Vector3::from(c.map(f64::from)))
            .collect()
    }

    /// Remember what matters now: every known object, more so when no camera has seen it lately, and the
    /// space that only the helper can show.
    pub(crate) fn note(
        &self,
        spec: &RobotSpec,
        mem: &WorldMemory,
        fixed: &[(Vec<f32>, DepthCameraSpec)],
        robot: &CapsuleSetSoA,
        now_ns: u64,
    ) {
        let mut spots = Vec::new();
        let mut objects = Vec::new();
        for (k, s) in mem.objects.active_slots().iter().enumerate() {
            let center = Vector3::from(s.pos_world.map(f64::from));
            let h = s.half_extents.map(f64::from);
            let stale = s.visibility != VisibilityState::HeldByGripper as u8
                && now_ns.saturating_sub(s.last_seen_ns) > UNSEEN_NS;
            let weight = if stale { UNSEEN_WEIGHT } else { 1.0 };
            let r = h[0].min(h[1]);
            let sides = [
                [0.0, 0.0, h[2]],
                [r, 0.0, 0.0],
                [-r, 0.0, 0.0],
                [0.0, r, 0.0],
                [0.0, -r, 0.0],
            ];
            spots.extend(sides.map(|o| Interest {
                point: center + Vector3::from(o),
                weight,
                owner: k,
            }));
            objects.push(Blocker {
                center,
                radius: r,
                half_height: h[2],
            });
        }
        let hidden = self.hidden_space(spec, mem, fixed, robot, now_ns);
        let total: f64 = spots.iter().map(|s: &Interest| s.weight).sum();
        let goal = mem.hand_goal.map(|g| Vector3::from(g.map(f64::from)));
        let (near, rest): (Vec<_>, Vec<_>) = hidden
            .into_iter()
            .partition(|p| goal.is_some_and(|g| (p - g).xy().norm() < GOAL_RADIUS_M));
        for (cells, weight) in [(near, HIDDEN_GOAL_WEIGHT), (rest, HIDDEN_SPACE_WEIGHT)] {
            let every = cells.len().div_ceil(HIDDEN_SAMPLES).max(1);
            let share = weight * total.max(1.0) / cells.len().div_ceil(every).max(1) as f64;
            spots.extend(cells.into_iter().step_by(every).map(|point| Interest {
                point,
                weight: share,
                owner: usize::MAX,
            }));
        }
        let lost = mem.objects.active_slots().iter().any(|s| {
            s.visibility != VisibilityState::HeldByGripper as u8
                && now_ns.saturating_sub(s.last_seen_ns) > LOST_NS
        });
        let missing = lost || goal.is_some_and(|g| still_hidden(mem, g, &objects) > HIDDEN_CELLS);
        *self.seen.lock().expect("helper view lock") = Seen {
            interests: spots,
            objects,
            missing,
            held: held_ball(&mem.objects),
            goal,
        };
    }

    pub(crate) fn joints(&self, main: &MujocoBackend) -> Vec<f64> {
        (0..self.arm.q().len())
            .map(|i| main.joint_position(&joint(i)))
            .collect()
    }
}
