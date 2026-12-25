//! Sound continuous collision certification backed by C/NEON SIMD distance kernels.
//!
//! A configuration is *clear* when every robot capsule (arm links, wrist housing, palm, live
//! fingers, held payload) keeps its required distance from:
//!   * the `strict` obstacle cloud (everything not explicitly allowed to be touched),
//!   * the `contact` obstacle cloud for non-effector geometry (only fingers and the held payload
//!     may touch the skill's contact objects),
//!   * the calibrated table plane, and
//!   * non-adjacent robot links (self-collision).
//!
//! Segments are certified by conservative advancement: the speed of any robot point is bounded by
//! `sum_j |dq_j| * R_j` with configuration-invariant radii `R_j` from the kinematic model, so the
//! next sample is placed exactly where the current margin could first be consumed. Between samples
//! no constraint can drop more than `ccd_sweep_step_m` below its requirement, and the number of
//! samples is bounded by `motion_bound / ccd_sweep_step_m`. No fixed step guesses, no tunneling.

use crate::backend::RobotBackend;
use fulcrum_memory::WorldMemory;
use fulcrum_simd::{
    CapsuleSetSoA, PointCloudSoA, cloud_capsules_min_dist, self_collision_min_dist,
};
use fulcrum_types::{
    ObjectKey, ObjectSlot, RobotSpec, SafetyFault, SpatialConfig, VisibilityState,
};

/// Held payload bounding geometry appended to end-effector during swept verification.
#[derive(Clone, Copy, Debug)]
pub struct HeldVolume {
    pub key: ObjectKey,
    pub radius_m: f32,
    pub half_z_m: f32,
    /// Object local half-extents `[x, y, z]` rotated into EE frame via `quat_ee_local`.
    /// When non-zero, `SweptVerifier` builds tight capsule(s) instead of an isotropic sphere so
    /// flat saucers/plates and long capsules (bananas, bottles) keep accurate vertical/radial shape.
    pub half_extents_local: [f32; 3],
    pub grip_cmd_width_m: f64,
    /// Jaw width at or below which the fingers hold nothing: an empty gripper closes to
    /// `grip_cmd_width_m`, a held rigid object stalls the jaws at its own width. `0` = unchecked.
    pub empty_jaw_m: f64,
    pub offset_ee_local: [f32; 3],
    /// Held object orientation in the end-effector frame `[w, x, y, z]`, kept synced as the wrist turns.
    pub quat_ee_local: [f32; 4],
}

impl Default for HeldVolume {
    fn default() -> Self {
        Self {
            key: ObjectKey::EMPTY,
            radius_m: 0.0,
            half_z_m: 0.0,
            half_extents_local: [0.0; 3],
            grip_cmd_width_m: 0.0,
            empty_jaw_m: 0.0,
            offset_ee_local: [0.0; 3],
            quat_ee_local: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

impl HeldVolume {
    /// Upper bound on the distance from the end-effector site to any payload surface point.
    #[inline]
    pub fn reach_from_ee_m(&self) -> f64 {
        let o = self.offset_ee_local;
        let max_he = self.half_extents_local[0]
            .max(self.half_extents_local[1])
            .max(self.half_extents_local[2])
            .max(self.half_z_m.max(self.radius_m));
        ((o[0] * o[0] + o[1] * o[1] + o[2] * o[2]).sqrt() + max_he) as f64
    }
}

fn append_held_capsules(
    caps: &mut CapsuleSetSoA,
    h: HeldVolume,
    ee_pos: nalgebra::Vector3<f64>,
    ee_rot: nalgebra::Matrix3<f64>,
    group: u16,
) {
    let off = nalgebra::Vector3::new(
        h.offset_ee_local[0] as f64,
        h.offset_ee_local[1] as f64,
        h.offset_ee_local[2] as f64,
    );
    let p = ee_pos + ee_rot * off;
    let he = if h.half_extents_local[0] > 0.0
        && h.half_extents_local[1] > 0.0
        && h.half_extents_local[2] > 0.0
    {
        h.half_extents_local
    } else {
        [h.radius_m, h.radius_m, h.half_z_m]
    };

    let q_rel = nalgebra::UnitQuaternion::new_normalize(nalgebra::Quaternion::new(
        h.quat_ee_local[0] as f64,
        h.quat_ee_local[1] as f64,
        h.quat_ee_local[2] as f64,
        h.quat_ee_local[3] as f64,
    ));
    let obj_rot = ee_rot * q_rel.to_rotation_matrix().into_inner();
    let ax_x = obj_rot.column(0).into_owned();
    let ax_y = obj_rot.column(1).into_owned();
    let ax_z = obj_rot.column(2).into_owned();

    // Case 1: flat disk / plate / saucer (`hz` clearly smaller than `hx` and `hy`): model with two
    // crossed horizontal capsules of radius `hz` so downward clearance uses exact thickness `hz`.
    if he[2] < he[0] * 0.65 && he[2] < he[1] * 0.65 {
        let r = he[2].clamp(0.004, he[0].min(he[1]));
        let sx = (he[0] - r).max(0.0) as f64;
        let sy = (he[1] - r).max(0.0) as f64;
        let (ax0, ax1) = (p - ax_x * sx, p + ax_x * sx);
        caps.push_tagged(
            [ax0.x as f32, ax0.y as f32, ax0.z as f32],
            [ax1.x as f32, ax1.y as f32, ax1.z as f32],
            r,
            group,
            false,
        );
        let (ay0, ay1) = (p - ax_y * sy, p + ax_y * sy);
        caps.push_tagged(
            [ay0.x as f32, ay0.y as f32, ay0.z as f32],
            [ay1.x as f32, ay1.y as f32, ay1.z as f32],
            r,
            group,
            false,
        );
        return;
    }

    // Case 2: elongated rod / banana / bottle along a clear major axis: align capsule with that axis.
    let mut axes = [(he[0], ax_x), (he[1], ax_y), (he[2], ax_z)];
    axes.sort_by(|a, b| a.0.total_cmp(&b.0));
    if axes[2].0 > axes[1].0 * 1.25 {
        let r = axes[1].0.max(0.004);
        let half_seg = (axes[2].0 - r).max(0.0) as f64;
        let (pa, pb) = (p - axes[2].1 * half_seg, p + axes[2].1 * half_seg);
        caps.push_tagged(
            [pa.x as f32, pa.y as f32, pa.z as f32],
            [pb.x as f32, pb.y as f32, pb.z as f32],
            r,
            group,
            false,
        );
        return;
    }

    // Case 3: compact block / sphere / upright short cylinder.
    let r = he[0].max(he[1]).max(0.004);
    let half_axis = (he[2] - r).max(0.0) as f64;
    let (pa, pb) = (p - ax_z * half_axis, p + ax_z * half_axis);
    caps.push_tagged(
        [pa.x as f32, pa.y as f32, pa.z as f32],
        [pb.x as f32, pb.y as f32, pb.z as f32],
        r,
        group,
        false,
    );
}

/// Which tracked objects a motion may disregard or touch.
#[derive(Clone, Copy, Debug, Default)]
pub struct ObstacleScope<'a> {
    /// Objects removed from the obstacle model entirely (counterfactual hypotheses).
    pub ignore: &'a [ObjectKey],
    /// Objects that only end-effector contact geometry (fingers, held payload) may touch.
    pub contact: &'a [ObjectKey],
    /// A small place where fingers and payload may also brush against anything else.
    pub touch: Option<TouchZone>,
}

/// A place too narrow to enter without touching. Within it fingers and payload may brush against whatever stands
/// there, down to what the cameras can tell apart. The hand's housing must still not touch anything, the rest of the
/// arm keeps its full distance, and things known to be delicate are not touched. Whoever opens such a zone also has
/// to move slowly and with little force (`SkillContext::touch`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TouchZone {
    pub at: [f32; 2],
    pub reach_m: f32,
    /// Room left at the goal, beyond the closest that is allowed (m). The less there is, the slower the hand goes.
    pub room_m: f32,
}

/// Things at least this fragile are never brushed against.
pub(crate) const DELICATE: f32 = 0.5;
/// Nor are things that move at least this fast (m/s): where they are by now is not known well enough.
const MOVING_M_S: f32 = 0.01;

impl TouchZone {
    fn contains(&self, p: [f32; 3]) -> bool {
        (p[0] - self.at[0]).hypot(p[1] - self.at[1]) <= self.reach_m
    }
}

impl<'a> ObstacleScope<'a> {
    pub fn contact(keys: &'a [ObjectKey]) -> Self {
        Self {
            contact: keys,
            ..Self::default()
        }
    }
}

/// Obstacle model snapshot used by every certification query.
#[derive(Clone, Debug, Default)]
pub struct ObstacleSet {
    pub strict: PointCloudSoA,
    pub contact: PointCloudSoA,
    /// Points inside the scope's touch zone.
    pub brush: PointCloudSoA,
    /// Space inside the touch zone that no camera sees and no known thing fills. Something may be there, so arm and
    /// housing stay away; fingers and payload may go and feel.
    pub unseen: PointCloudSoA,
    /// Per-object obstacle clouds whose tracking uncertainty (staleness, velocity drift,
    /// occlusion, or low confidence) requires extra clearance `(extra_margin_m, cloud)` beyond the
    /// baseline `safety_clearance_m + quantization_m`. Empty when all obstacles are fresh and visible.
    pub uncertain: Vec<(f32, PointCloudSoA)>,
    pub table_z: Option<f32>,
    /// Voxel-center-to-surface error that every obstacle distance must absorb.
    pub quantization_m: f32,
}

impl ObstacleSet {
    pub fn with_capacity(n: usize) -> Self {
        Self {
            strict: PointCloudSoA::with_capacity(n),
            contact: PointCloudSoA::with_capacity(n / 4),
            brush: PointCloudSoA::default(),
            unseen: PointCloudSoA::default(),
            uncertain: Vec::new(),
            table_z: None,
            quantization_m: 0.0,
        }
    }

    /// Rebuild from `WorldMemory`. The held payload's own voxels are always ignored (it is attached).
    pub fn rebuild(
        &mut self,
        mem: &WorldMemory,
        scope: ObstacleScope<'_>,
        held: Option<HeldVolume>,
    ) {
        let mut ignore: Vec<ObjectKey> = scope.ignore.to_vec();
        if let Some(h) = held {
            ignore.push(h.key);
        }
        let slots = mem.objects.active_slots();
        let mut extra_keys: Vec<(ObjectKey, f32)> = Vec::new();
        for slot in slots {
            if ignore.contains(&slot.key) || scope.contact.contains(&slot.key) {
                continue;
            }
            let extra = fulcrum_memory::SparseEsdf::object_uncertainty_margin_m(
                slot,
                mem.last_tick_ns,
                &mem.cfg,
            );
            if extra > 1e-4 {
                extra_keys.push((slot.key, extra));
            }
        }

        self.uncertain.clear();
        for &(_, extra) in &extra_keys {
            self.uncertain.push((extra, PointCloudSoA::default()));
        }

        if extra_keys.is_empty() {
            mem.esdf.partition_obstacles(
                &ignore,
                scope.contact,
                &mut self.strict,
                &mut self.contact,
            );
        } else {
            self.strict.clear();
            self.contact.clear();
            for (_, entry) in mem.esdf.occupied_entries() {
                let owner = entry.owner;
                if owner.is_empty() {
                    self.strict.push(entry.center);
                } else if ignore.contains(&owner) {
                    continue;
                } else if scope.contact.contains(&owner) {
                    self.contact.push(entry.center);
                } else if let Some(idx) = extra_keys.iter().position(|(k, _)| *k == owner) {
                    self.uncertain[idx].1.push(entry.center);
                } else {
                    self.strict.push(entry.center);
                }
            }
        }

        self.unseen.clear();
        // Unobserved shadow space behind scene obstacles is an obstacle: add its reachable frontier,
        // attributing a shadow voxel to its enclosing tracked object (or sole caster when the
        // target itself shadows its own grasp backside). Unowned/multi-caster shadows are strict.
        if let Some(vis) = &mem.visibility {
            let f = vis.frontier();
            let casters = vis.frontier_casters();
            let held_pos_r = held.and_then(|h| {
                mem.objects.get(h.key).map(|s| {
                    (
                        h.key,
                        s.pos_world,
                        (h.reach_from_ee_m() as f32) + mem.cfg.voxel_size_m,
                    )
                })
            });
            let is_solid = |key| {
                let slot = slots.iter().find(|s| s.key == key);
                slot.is_some_and(|s| s.is_container == 0)
            };
            for k in 0..f.len() {
                let p = [f.x[k], f.y[k], f.z[k]];
                let mut owner = mem.esdf.owner_of(p, slots);
                if scope.touch.is_some_and(|zone| zone.contains(p)) && !is_solid(owner) {
                    self.unseen.push(p);
                    continue;
                }
                if owner.is_empty() {
                    owner = casters.get(k).copied().unwrap_or(ObjectKey::EMPTY);
                }
                if owner.is_empty()
                    && let Some((hk, hp, hr)) = held_pos_r
                {
                    let d =
                        ((p[0] - hp[0]).powi(2) + (p[1] - hp[1]).powi(2) + (p[2] - hp[2]).powi(2))
                            .sqrt();
                    if d <= hr {
                        owner = hk;
                    }
                }
                if owner.is_empty() {
                    self.strict.push(p);
                } else if ignore.contains(&owner) {
                    continue;
                } else if scope.contact.contains(&owner) {
                    self.contact.push(p);
                } else if let Some(idx) = extra_keys.iter().position(|(k, _)| *k == owner) {
                    self.uncertain[idx].1.push(p);
                } else {
                    self.strict.push(p);
                }
            }
        }
        self.brush.clear();
        if let Some(zone) = scope.touch {
            self.set_apart(zone, mem);
        }
        if mem.doubts.heeded {
            for p in mem.doubts.open_questions() {
                self.strict.push(p);
            }
        }
        self.uncertain.retain(|(_, cloud)| !cloud.is_empty());
        self.table_z = mem.esdf.table_z();
        self.quantization_m = mem.esdf.quantization_error_m();
    }

    /// Move what may be brushed against out of the other clouds.
    fn set_apart(&mut self, zone: TouchZone, mem: &WorldMemory) {
        let slots = mem.objects.active_slots();
        // What is in the hand moves with it. Points near it are the places it may brush.
        let held = VisibilityState::HeldByGripper as u8;
        let is_moving = |s: &ObjectSlot| {
            s.visibility != held && s.vel_world.iter().any(|v| v.abs() > MOVING_M_S)
        };
        let delicate: Vec<ObjectKey> = slots
            .iter()
            .filter(|s| s.fragility >= DELICATE || is_moving(s))
            .map(|s| s.key)
            .collect();
        let is_touchable = |p: [f32; 3]| {
            zone.contains(p)
                && (delicate.is_empty() || !delicate.contains(&mem.esdf.owner_of(p, slots)))
        };
        let clouds = std::iter::once(&mut self.strict)
            .chain(self.uncertain.iter_mut().map(|(_, cloud)| cloud));
        for cloud in clouds {
            let mut kept = PointCloudSoA::with_capacity(cloud.len());
            for k in 0..cloud.len() {
                let p = [cloud.x[k], cloud.y[k], cloud.z[k]];
                let to = if is_touchable(p) {
                    &mut self.brush
                } else {
                    &mut kept
                };
                to.push(p);
            }
            *cloud = kept;
        }
    }

    pub fn from_memory(
        mem: &WorldMemory,
        scope: ObstacleScope<'_>,
        held: Option<HeldVolume>,
    ) -> Self {
        let mut s = Self::with_capacity(mem.esdf.occupied_count());
        s.rebuild(mem, scope, held);
        s
    }
}

/// Upper bound (m) on how far any robot point (including a held payload) travels along the
/// straight C-space segment `q_a -> q_b`.
pub fn segment_motion_bound_m(
    spec: &RobotSpec,
    q_a: &[f64],
    q_b: &[f64],
    held: Option<HeldVolume>,
) -> f64 {
    let payload = held.map(|h| h.reach_from_ee_m()).unwrap_or(0.0);
    (0..spec.dof)
        .map(|j| {
            let r_ee = spec.joint_ee_radius_m[j];
            let r = if r_ee > 0.0 {
                spec.joint_sweep_radius_m[j].max(r_ee + payload)
            } else {
                spec.joint_sweep_radius_m[j]
            };
            (q_b[j] - q_a[j]).abs() * r
        })
        .sum()
}

/// Static clearance report for one configuration. Margins are `distance - requirement` (m).
#[derive(Clone, Copy, Debug)]
pub struct Clearance {
    /// Smallest raw obstacle/table/self distance (for telemetry).
    pub min_distance_m: f32,
    /// Smallest margin over obstacle and table constraints (consumed at most at rate 1x motion).
    pub env_margin_m: f32,
    /// Self-collision margin (two links move, consumed at most at rate 2x motion).
    pub self_margin_m: f32,
    worst_fault: Option<SafetyFault>,
    worst_violation: f32,
}

impl Clearance {
    fn new() -> Self {
        Self {
            min_distance_m: f32::MAX,
            env_margin_m: f32::MAX,
            self_margin_m: f32::MAX,
            worst_fault: None,
            worst_violation: 0.0,
        }
    }

    fn record(&mut self, distance: f32, required: f32, link: u32, is_self: bool) {
        let margin = distance - required;
        self.min_distance_m = self.min_distance_m.min(distance);
        if is_self {
            self.self_margin_m = self.self_margin_m.min(margin);
        } else {
            self.env_margin_m = self.env_margin_m.min(margin);
        }
        if margin < self.worst_violation {
            self.worst_violation = margin;
            self.worst_fault = Some(SafetyFault::swept_collision(link, distance, required));
        }
    }

    /// Fault describing the worst violated constraint, if any.
    pub fn violation(&self) -> Option<SafetyFault> {
        self.worst_fault
    }

    pub fn into_result(self) -> Result<Clearance, SafetyFault> {
        match self.worst_fault {
            Some(f) => Err(f),
            None => Ok(self),
        }
    }
}

/// Distances that differ by less than this are the same: one picture to the next they change more (m). Without it a
/// way out was refused because it came a hundredth of a millimetre closer than the start. The shield keeps its own
/// limit for the whole motion.
const SAME_M: f32 = 0.001;

/// How far a motion that starts with this margin may fall short of the required distances (m).
fn may_fall_short(margin_m: f32) -> f32 {
    if margin_m < 0.0 {
        SAME_M - margin_m
    } else {
        0.0
    }
}

/// Parts of the robot that keep different distances in a touch zone.
#[derive(Clone, Copy, PartialEq)]
enum Part {
    /// Fingers and payload.
    Tip,
    /// Housing of the hand.
    Hand,
    Arm,
}

pub struct SweptVerifier {
    obstacles: ObstacleSet,
    caps: CapsuleSetSoA,
    effector_free_caps: CapsuleSetSoA,
    effector_free_idx: Vec<u32>,
    q_interp: Vec<f64>,
    pub ccd_checks: u32,
}

impl Default for SweptVerifier {
    fn default() -> Self {
        Self::new()
    }
}

impl SweptVerifier {
    pub fn new() -> Self {
        Self {
            obstacles: ObstacleSet::with_capacity(4096),
            caps: CapsuleSetSoA::default(),
            effector_free_caps: CapsuleSetSoA::default(),
            effector_free_idx: Vec::new(),
            q_interp: Vec::new(),
            ccd_checks: 0,
        }
    }

    pub fn reset_counters(&mut self) {
        self.ccd_checks = 0;
    }

    /// Evaluate every clearance constraint at configuration `q`.
    pub fn clearance_at(
        &mut self,
        backend: &dyn RobotBackend,
        q: &[f64],
        obs: &ObstacleSet,
        held: Option<HeldVolume>,
        spatial: &SpatialConfig,
    ) -> Clearance {
        self.ccd_checks = self.ccd_checks.saturating_add(1);
        let (ee_pos, ee_rot) = backend.forward_kinematics_capsules(q, &mut self.caps);
        let arm_cap_count = self.caps.len();
        let max_group = self.caps.group.iter().copied().max().unwrap_or(0);

        if let Some(h) = held.filter(|h| h.radius_m > 0.0 || h.half_extents_local[0] > 0.0) {
            append_held_capsules(&mut self.caps, h, ee_pos, ee_rot, max_group + 1);
        }

        let mut c = Clearance::new();
        let required_obstacle = spatial.safety_clearance_m + obs.quantization_m;

        // 1. Table plane: arm capsules may not penetrate; the payload may rest within one CCD step.
        if let Some(tz) = obs.table_z {
            for i in 0..self.caps.len() {
                let is_payload = i >= arm_cap_count;
                if !is_payload && self.caps.group[i] == 0 {
                    continue; // base pedestal rests on the table
                }
                let vert_r = if is_payload {
                    held.map(|h| h.half_z_m.min(self.caps.rad[i]))
                        .unwrap_or(self.caps.rad[i])
                } else {
                    self.caps.rad[i]
                };
                let z_low = self.caps.az[i].min(self.caps.bz[i]) - vert_r;
                let allow = if is_payload {
                    -spatial.ccd_sweep_step_m
                } else {
                    0.0
                };
                c.record(z_low - tz, allow, i as u32, false);
            }
        }

        // 2. Non-adjacent self-collision.
        let (self_d, self_worst) = self_collision_min_dist(&self.caps, arm_cap_count);
        if self_d < f32::MAX {
            c.record(self_d, 0.0, self_worst, true);
        }

        // 3. Strict obstacles against every capsule (arm + payload).
        if !obs.strict.is_empty() {
            let (d, worst) = cloud_capsules_min_dist(&obs.strict, &self.caps);
            c.record(d, required_obstacle, worst, false);
        }

        // 3b. Uncertain obstacles (occluded, moving/stale, or low-confidence) keep an enlarged
        //     clearance bubble proportional to their live uncertainty.
        for (extra_m, cloud) in &obs.uncertain {
            if !cloud.is_empty() {
                let (d, worst) = cloud_capsules_min_dist(cloud, &self.caps);
                c.record(d, required_obstacle + *extra_m, worst, false);
            }
        }

        // 4. Contact objects: fingers and payload may touch them; the hand housing (palm) may touch
        //    them; every upstream arm link keeps the full clearance requirement.
        if !obs.contact.is_empty() {
            let hand_group = (0..arm_cap_count)
                .filter(|&i| self.caps.is_finger[i] == 0)
                .map(|i| self.caps.group[i])
                .max()
                .unwrap_or(0);
            for hand_pass in [false, true] {
                self.effector_free_caps.clear();
                self.effector_free_idx.clear();
                for i in 0..arm_cap_count {
                    if self.caps.is_finger[i] != 0
                        || (self.caps.group[i] == hand_group) != hand_pass
                    {
                        continue;
                    }
                    self.effector_free_caps.push_tagged(
                        [self.caps.ax[i], self.caps.ay[i], self.caps.az[i]],
                        [self.caps.bx[i], self.caps.by[i], self.caps.bz[i]],
                        self.caps.rad[i],
                        self.caps.group[i],
                        false,
                    );
                    self.effector_free_idx.push(i as u32);
                }
                if self.effector_free_caps.is_empty() {
                    continue;
                }
                let (d, worst) = cloud_capsules_min_dist(&obs.contact, &self.effector_free_caps);
                let link = self
                    .effector_free_idx
                    .get(worst as usize)
                    .copied()
                    .unwrap_or(worst);
                // The hand may rest against a contact object: touching is only resolvable to one
                // voxel quantization, so contact is allowed down to that resolution (the force
                // reflex bounds actual pressing); arm links keep the full requirement.
                let required = if hand_pass {
                    -obs.quantization_m
                } else {
                    required_obstacle
                };
                c.record(d, required, link, false);
            }
        }

        // 5. Touch zone: fingers and payload may brush, the hand housing may come close but not touch.
        for (cloud, part) in [
            (&obs.brush, Part::Tip),
            (&obs.brush, Part::Hand),
            (&obs.brush, Part::Arm),
            (&obs.unseen, Part::Hand),
            (&obs.unseen, Part::Arm),
        ] {
            if cloud.is_empty() {
                continue;
            }
            let required = match part {
                Part::Tip => -obs.quantization_m,
                Part::Hand => obs.quantization_m,
                Part::Arm => required_obstacle,
            };
            self.select_part(part, arm_cap_count);
            if !self.effector_free_caps.is_empty() {
                let (d, worst) = cloud_capsules_min_dist(cloud, &self.effector_free_caps);
                let link = self.effector_free_idx.get(worst as usize).copied();
                c.record(d, required, link.unwrap_or(worst), false);
            }
        }
        c
    }

    /// Put the capsules of this part of the robot into the scratch set. The first `arm_cap_count` are the robot's own.
    fn select_part(&mut self, part: Part, arm_cap_count: usize) {
        let hand = (0..arm_cap_count)
            .filter(|&i| self.caps.is_finger[i] == 0)
            .map(|i| self.caps.group[i])
            .max();
        self.select(|caps, i| {
            let is_tip = i >= arm_cap_count || caps.is_finger[i] != 0;
            let is_hand = !is_tip && Some(caps.group[i]) == hand;
            match part {
                Part::Tip => is_tip,
                Part::Hand => is_hand,
                Part::Arm => !is_tip && !is_hand,
            }
        });
    }

    /// Put the capsules chosen by `keep` into the scratch set.
    fn select(&mut self, keep: impl Fn(&CapsuleSetSoA, usize) -> bool) {
        self.effector_free_caps.clear();
        self.effector_free_idx.clear();
        for i in (0..self.caps.len()).filter(|&i| keep(&self.caps, i)) {
            self.effector_free_caps.push_tagged(
                [self.caps.ax[i], self.caps.ay[i], self.caps.az[i]],
                [self.caps.bx[i], self.caps.by[i], self.caps.bz[i]],
                self.caps.rad[i],
                self.caps.group[i],
                false,
            );
            self.effector_free_idx.push(i as u32);
        }
    }

    /// Static check at configuration `q`; returns the smallest raw distance on success.
    pub fn check_config(
        &mut self,
        backend: &dyn RobotBackend,
        q: &[f64],
        obs: &ObstacleSet,
        held: Option<HeldVolume>,
        spatial: &SpatialConfig,
    ) -> Result<f32, SafetyFault> {
        self.clearance_at(backend, q, obs, held, spatial)
            .into_result()
            .map(|c| c.min_distance_m)
    }

    /// Certify the straight C-space segment `q_a -> q_b` by conservative advancement.
    pub fn verify_segment(
        &mut self,
        backend: &dyn RobotBackend,
        q_a: &[f64],
        q_b: &[f64],
        obs: &ObstacleSet,
        held: Option<HeldVolume>,
        spatial: &SpatialConfig,
    ) -> Result<f32, SafetyFault> {
        self.verify_onward(backend, [q_a, q_b], obs, held, spatial, [f32::MAX; 2])
    }

    /// The same for a segment of a longer path. No distance may fall short by more than `most_short_m` (to things, to
    /// itself), or many small losses would add up along the path.
    fn verify_onward(
        &mut self,
        backend: &dyn RobotBackend,
        [q_a, q_b]: [&[f64]; 2],
        obs: &ObstacleSet,
        held: Option<HeldVolume>,
        spatial: &SpatialConfig,
        most_short_m: [f32; 2],
    ) -> Result<f32, SafetyFault> {
        let bound_m = segment_motion_bound_m(backend.spec(), q_a, q_b, held) as f32;
        let tolerance_m = spatial.ccd_sweep_step_m;
        let mut q = std::mem::take(&mut self.q_interp);
        q.clear();
        q.extend_from_slice(q_a);
        // A segment may start inside a pre-existing intrusion (e.g. a payload still resting against
        // its support right after grasping). It is then certified as non-worsening: no constraint
        // group may drop below the margin it already had at `q_a`, as far as that can be measured at all.
        let c0 = self.clearance_at(backend, &q, obs, held, spatial);
        let relax_env = may_fall_short(c0.env_margin_m).min(most_short_m[0]);
        let relax_self = may_fall_short(c0.self_margin_m).min(most_short_m[1]);
        let mut u = 0.0f32;
        let mut worst = f32::MAX;
        let mut c = c0;
        let result = loop {
            if c.env_margin_m + relax_env < 0.0 || c.self_margin_m + relax_self < 0.0 {
                break Err(c.violation().unwrap_or(SafetyFault::swept_collision(
                    0,
                    c.min_distance_m,
                    0.0,
                )));
            }
            worst = worst.min(c.min_distance_m);
            if u >= 1.0 {
                break Ok(worst);
            }
            if bound_m <= f32::EPSILON {
                u = 1.0;
            } else {
                // Shifted margins are >= 0 here, so each advance covers at least `tolerance / bound`.
                let travel = (c.env_margin_m + relax_env + tolerance_m)
                    .min(0.5 * (c.self_margin_m + relax_self + tolerance_m));
                u = (u + travel / bound_m).min(1.0);
            }
            for j in 0..q_a.len() {
                q[j] = q_a[j] + (q_b[j] - q_a[j]) * u as f64;
            }
            c = self.clearance_at(backend, &q, obs, held, spatial);
        };
        self.q_interp = q;
        result
    }

    /// Certify a multi-waypoint C-space path against `WorldMemory` under `scope`.
    pub fn verify_path(
        &mut self,
        backend: &dyn RobotBackend,
        mem: &WorldMemory,
        path: &[Vec<f64>],
        scope: ObstacleScope<'_>,
        held: Option<HeldVolume>,
    ) -> Result<f32, SafetyFault> {
        if path.is_empty() {
            return Err(SafetyFault::unreachable(1, [0.0; 3]));
        }
        let mut obs = std::mem::take(&mut self.obstacles);
        obs.rebuild(mem, scope, held);
        let res = if path.len() == 1 {
            self.check_config(backend, &path[0], &obs, held, &mem.cfg)
        } else {
            let start = self.clearance_at(backend, &path[0], &obs, held, &mem.cfg);
            let most = [start.env_margin_m, start.self_margin_m].map(|m| SAME_M - m.min(0.0));
            path.windows(2).try_fold(f32::MAX, |acc, w| {
                self.verify_onward(backend, [&w[0], &w[1]], &obs, held, &mem.cfg, most)
                    .map(|c| acc.min(c))
            })
        };
        self.obstacles = obs;
        res
    }
}
