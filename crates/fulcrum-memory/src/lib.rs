pub mod affordance;
mod behind_arm;
pub mod by_colour;
pub mod delta_log;
pub mod denoise;
pub mod doubt;
pub mod esdf;
pub mod eye_bias;
pub mod eyes;
pub mod falling;
pub mod grasp_belief;
pub mod known_bodies;
pub mod motion;
pub mod one_place;
mod own_colour;
pub mod own_shell;
pub mod perception;
pub mod pointed;
pub mod registry;
pub mod segment;
pub mod settled;
mod sight;
pub mod skill_cache;
pub mod skirt;
mod standers;
pub mod tracker;
pub mod transparent;
mod twins;
pub mod visibility;
mod wrong_name;

pub use affordance::{
    ClusterAffordanceC, analyze_cluster_affordance, fulcrum_analyze_cluster_affordance,
};
pub use delta_log::EpisodicDeltaLog;
pub use esdf::SparseEsdf;
pub use perception::{
    DepthPerceptionConfig, RgbdClusterC, estimate_table_z, extract_foreground_clusters,
    extract_foreground_clusters_rgb, fit_oriented_cluster,
    fulcrum_check_capsules_against_depth_cloud, fulcrum_rgbd_extract_clusters,
    fulcrum_rgbd_extract_multiview, localize_from_masks, perceive_from_depth_frames,
    perceive_from_rgbd_frames, perceive_with_signs, sample_cluster_rgb, sample_cluster_rgb_stats,
};
pub use registry::{
    ObjectRegistry, normalize_quat, quat_to_world_to_local_rows, rotate_vec_by_quat,
};
pub use skill_cache::SkillCache;
pub use tracker::{
    ClusterObservation, LiveDisturbanceTracker, ObservedCluster, RelockState, TagObservation,
    compute_shape_signature, compute_visual_signature, compute_visual_signature_with_contrast,
    relock_tags, signature_l2, sort3_extents_desc,
};
pub use visibility::VisibilityGrid;

use fulcrum_shm::{ClusterTableSnapshot, ShmBus};
use fulcrum_simd::{CapsuleSetSoA, DepthCameraSpec, PointCloudSoA};
use fulcrum_types::{
    MAX_CLUSTERS, MaterialClass, ObjectKey, ObjectSlot, SafetyFault, SpatialConfig,
    UnlabeledCluster,
};

/// Unified System 2 physical memory manager synchronized directly to shared memory (`ShmBus`).
///
/// Discovers unlabeled 3D foreground clusters continuously with stable badge IDs `[1], [2], ...`
/// so any VLM can inspect live RGB-D cameras and tag brand-new objects with zero hardcoded poses.
pub struct WorldMemory {
    pub cfg: SpatialConfig,
    pub objects: ObjectRegistry,
    pub esdf: SparseEsdf,
    pub skills: SkillCache,
    pub deltas: EpisodicDeltaLog,
    pub tracker: LiveDisturbanceTracker,
    pub clusters: Vec<UnlabeledCluster>,
    /// What the learned eyes saw last, with real surface points; empty without them.
    pub seen: Vec<eyes::Seen>,
    /// See-through things that may or may not be there.
    pub doubts: doubt::Doubts,
    pub settled: settled::Settled,
    /// What failed grasps say about where things really are.
    pub grasps: grasp_belief::GraspBeliefs,
    /// How far the fixed cameras are off, learned by touch.
    pub eye_bias: eye_bias::EyeBias,
    /// Known-free / occluded-shadow memory (active when calibrated depth cameras feed perception).
    pub visibility: Option<VisibilityGrid>,
    /// Where the hand was last asked to go: the place an extra camera should show first.
    pub hand_goal: Option<[f32; 3]>,
    /// Objects no camera could see through in the current frames; `None` if the frames are unknown
    /// (see `note_views`).
    maybe_hidden: Option<Vec<ObjectKey>>,
    /// Objects of which the arm covers a part in the current frames.
    behind_arm: Vec<ObjectKey>,
    /// Simulation/wall timestamp (ns) of the latest perception tick.
    pub last_tick_ns: u64,
    /// What has which colour in the current picture.
    colours: own_colour::OwnColours,
    /// Active wrist-inspection anchor `(x, y, z)`: while the wrist stays within 4 cm of this
    /// vantage, `perceive_into_memory` keeps fusing `wrist_cam` so newly revealed clusters persist
    /// across idle daemon ticks until the arm moves away.
    pub inspect_anchor: Option<[f32; 3]>,
    cluster_rgbs: Vec<Option<[f32; 3]>>,
    next_cluster_id: u32,
}

/// The seen body that is this object: its middle lies within the object's narrow half.
fn nearest_seen<'s>(
    seen: &'s [eyes::Seen],
    slot: &fulcrum_types::ObjectSlot,
) -> Option<&'s eyes::Seen> {
    let reach = slot.half_extents[0].min(slot.half_extents[1]).max(0.01);
    seen.iter()
        .filter(|s| s.container == (slot.is_container != 0))
        .map(|s| {
            let d = [0, 1, 2].map(|k| s.cluster.centroid[k] - slot.pos_world[k]);
            (d[0].hypot(d[1]).hypot(d[2]), s)
        })
        .filter(|(d, _)| *d < reach)
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, s)| s)
}

impl WorldMemory {
    pub fn new(cfg: SpatialConfig) -> Self {
        let esdf = SparseEsdf::new(&cfg);
        Self {
            cfg,
            objects: ObjectRegistry::new(),
            esdf,
            skills: SkillCache::new(),
            deltas: EpisodicDeltaLog::new(),
            tracker: LiveDisturbanceTracker::new(4),
            clusters: Vec::with_capacity(MAX_CLUSTERS),
            seen: Vec::new(),
            doubts: doubt::Doubts::default(),
            settled: settled::Settled::default(),
            grasps: grasp_belief::GraspBeliefs::default(),
            eye_bias: eye_bias::EyeBias::default(),
            visibility: None,
            hand_goal: None,
            maybe_hidden: None,
            behind_arm: Vec::new(),
            last_tick_ns: 0,
            colours: own_colour::OwnColours::default(),
            inspect_anchor: None,
            cluster_rgbs: Vec::with_capacity(MAX_CLUSTERS),
            next_cluster_id: 1,
        }
    }

    /// Surface points the learned eyes saw of an object, if one of the things they saw is this object.
    pub fn surface_of(&self, slot: &fulcrum_types::ObjectSlot) -> Option<&[[f32; 3]]> {
        nearest_seen(&self.seen, slot).map(|s| s.points.as_slice())
    }

    /// Tell the next `tick` what the cameras measured, so an object that is merely out of sight is
    /// not mistaken for one that left. Without this, unseen objects are treated as gone.
    ///
    /// `arm_pad_m` is the margin that is cut out of the frames together with the `robot`.
    pub fn note_views(
        &mut self,
        frames: &[(Vec<f32>, DepthCameraSpec)],
        robot: &CapsuleSetSoA,
        arm_pad_m: f32,
    ) {
        let is_behind_arm = |s: &&ObjectSlot| {
            let cameras = frames.iter().map(|(_, cam)| cam);
            behind_arm::is_behind_arm(s, cameras, robot, arm_pad_m)
        };
        let slots = self.objects.active_slots();
        self.behind_arm = (slots.iter().filter(is_behind_arm))
            .map(|s| s.key)
            .collect();
        let hidden = self
            .objects
            .active_slots()
            .iter()
            .filter(|s| visibility::may_be_hidden(s, frames, self.cfg.tracking_sigma_m))
            .map(|s| s.key)
            .collect();
        self.maybe_hidden = Some(hidden);
        let sigma = self.cfg.tracking_sigma_m;
        self.tracker
            .standers
            .note_hidden(|s| visibility::may_be_hidden(s, frames, sigma));
    }

    /// Run one 60–200 Hz System 2 update: re-track human disturbances (position & orientation),
    /// refresh unlabeled foreground clusters, update ESDF, and publish to SHM.
    pub fn tick(
        &mut self,
        cloud: &PointCloudSoA,
        observed: &[ObservedCluster],
        now_ns: u64,
        shm: Option<&ShmBus>,
    ) -> Vec<(ObjectKey, [f32; 3])> {
        let is_new_picture = now_ns > self.last_tick_ns;
        let since_last_s = now_ns.saturating_sub(self.last_tick_ns) as f32 * 1e-9;
        self.last_tick_ns = now_ns;
        self.settled
            .move_on(self.objects.active_slots_mut(), now_ns, since_last_s);
        let observed = &skirt::without_support(observed, cloud)[..];
        let observed =
            &known_bodies::separate_known_bodies(observed, self.objects.active_slots(), cloud)[..];
        let mut hidden = self.maybe_hidden.clone().unwrap_or_default();
        hidden.append(&mut self.behind_arm);
        let relocated = self.tracker.update(
            cloud,
            observed,
            &mut self.objects,
            &mut self.deltas,
            &self.cfg,
            self.maybe_hidden.take().as_deref(),
            &self.colours,
            now_ns,
        );
        if is_new_picture {
            self.tracker.standers.note(
                observed,
                self.objects.active_slots(),
                &self.colours,
                now_ns,
            );
            let slots = self.objects.active_slots_mut();
            self.settled.learn_sizes(slots, observed, &hidden);
        }
        self.colours.end_picture();
        let view = |key| self.tracker.view_of(key, now_ns);
        self.settled
            .settle(self.objects.active_slots_mut(), now_ns, view);
        self.check_release(now_ns);
        self.sync_clusters(observed);
        self.esdf
            .update_from_cloud(cloud, self.objects.active_slots(), now_ns);
        // Preserve tracked objects that are currently occluded in ESDF memory so motion planning
        // and the 1 kHz safety shield continue protecting them while hidden from view.
        for slot in self.objects.active_slots() {
            if slot.visibility == fulcrum_types::VisibilityState::Occluded as u8 {
                self.esdf.stamp_object_obb(slot, now_ns);
                if let Some(pos_world) = self.settled.last_seen_at(slot.key) {
                    let stopped = fulcrum_types::ObjectSlot { pos_world, ..*slot };
                    self.esdf.stamp_object_obb(&stopped, now_ns);
                }
            }
        }
        if let Some(bus) = shm {
            self.publish_to_shm(bus);
        }
        relocated
    }

    /// Compare where a thing lies now with where the hand let it go.
    fn check_release(&mut self, now_ns: u64) {
        let Some((key, since_ns)) = self.eye_bias.waits_for() else {
            return;
        };
        let at = self
            .objects
            .get(key)
            .and_then(|s| self.settled.at_rest(s, since_ns));
        if let Some(at) = at {
            let step = self.eye_bias.seen_after(key, at.map(f64::from), now_ns);
            self.correct_places(step);
        }
    }

    /// The believed shift of the cameras changed: what was seen so far lies elsewhere.
    pub fn correct_places(&mut self, step: Option<[f64; 2]>) {
        let Some(by) = step.map(|s| s.map(|v| -v as f32)) else {
            return;
        };
        self.settled.shift(by);
        for s in self.objects.active_slots_mut() {
            if s.visibility != fulcrum_types::VisibilityState::HeldByGripper as u8 {
                s.pos_world[0] += by[0];
                s.pos_world[1] += by[1];
            }
        }
    }

    /// Maintain stable 1-based `cluster_id`s across frames and link each cluster to its
    /// tagged `ObjectKey` (if a VLM has tagged it) or `ObjectKey::EMPTY` (open-world unlabeled).
    fn sync_clusters(&mut self, observed: &[ObservedCluster]) {
        let prev = std::mem::take(&mut self.clusters);
        self.cluster_rgbs.clear();
        let mut used_prev = vec![false; prev.len()];
        let assoc_r = self.cfg.disturbance_reacquire_radius_m.max(0.12);

        for obs in observed.iter().take(MAX_CLUSTERS) {
            // Preserve existing cluster_id by matching nearest compatible previous cluster.
            let mut best_prev: Option<(usize, f32)> = None;
            for (pi, pc) in prev.iter().enumerate() {
                if used_prev[pi] {
                    continue;
                }
                let d = (obs.centroid[0] - pc.centroid[0])
                    .hypot(obs.centroid[1] - pc.centroid[1])
                    .hypot(obs.centroid[2] - pc.centroid[2]);
                if d > assoc_r {
                    continue;
                }
                let size_err = (obs.half_extents[0] - pc.half_extents[0]).abs()
                    + (obs.half_extents[1] - pc.half_extents[1]).abs()
                    + (obs.half_extents[2] - pc.half_extents[2]).abs();
                let scale =
                    (pc.half_extents[0] + pc.half_extents[1] + pc.half_extents[2]).max(1e-3);
                if size_err > 1.0 * scale {
                    continue;
                }
                let score = d + 0.4 * size_err;
                if best_prev.is_none_or(|(_, bs)| score < bs) {
                    best_prev = Some((pi, score));
                }
            }

            let cid = if let Some((pi, _)) = best_prev {
                used_prev[pi] = true;
                prev[pi].cluster_id
            } else {
                let id = self.next_cluster_id;
                self.next_cluster_id += 1;
                id
            };

            // Check if any tagged ObjectSlot owns this cluster right now.
            let mut tagged_key = ObjectKey::EMPTY;
            let mut best_slot_d = self.cfg.tracker_assoc_radius_m.max(0.06);
            for slot in self.objects.active_slots() {
                let d = (obs.centroid[0] - slot.pos_world[0])
                    .hypot(obs.centroid[1] - slot.pos_world[1])
                    .hypot(obs.centroid[2] - slot.pos_world[2]);
                if d < best_slot_d {
                    best_slot_d = d;
                    tagged_key = slot.key;
                }
            }

            self.clusters.push(UnlabeledCluster {
                cluster_id: cid,
                point_count: obs.point_count,
                centroid: obs.centroid,
                half_extents: obs.half_extents,
                quat_world: normalize_quat(obs.quat.unwrap_or([1.0, 0.0, 0.0, 0.0])),
                tagged_key,
            });
            self.cluster_rgbs.push(obs.mean_rgb);
        }
    }

    /// Bind an open-world VLM semantic tag directly to a live discovered 3D cluster (`cluster_id`).
    /// Reads the cluster's exact live `(centroid, quat_world, half_extents)` — zero hardcoded poses!
    #[allow(clippy::too_many_arguments)]
    pub fn tag_cluster(
        &mut self,
        cluster_id: u32,
        label: &str,
        instance_id: u32,
        material: MaterialClass,
        fragility: f32,
        is_container: bool,
        has_liquid: bool,
        now_ns: u64,
    ) -> Result<ObjectKey, SafetyFault> {
        let idx = self
            .clusters
            .iter()
            .position(|c| c.cluster_id == cluster_id)
            .ok_or_else(|| SafetyFault::invalid_target(ObjectKey::new(0, cluster_id)))?;
        let cl = self.clusters[idx];
        let rgb = self.cluster_rgbs.get(idx).copied().flatten();
        let key = self.objects.upsert_object(
            label,
            instance_id.max(1),
            cl.centroid,
            cl.quat_world,
            cl.half_extents,
            material,
            fragility,
            0.35,
            is_container,
            now_ns,
        )?;
        if let Some(c_rgb) = rgb {
            self.objects.set_visual_rgb(key, c_rgb);
        }
        if let Some(slot) = self.objects.get_mut(key) {
            slot.has_liquid = u8::from(has_liquid);
        }
        self.settled.forget(key);
        self.clusters[idx].tagged_key = key;
        Ok(key)
    }

    pub fn clusters_snapshot(&self) -> ClusterTableSnapshot {
        let mut snap = ClusterTableSnapshot {
            count: self.clusters.len().min(MAX_CLUSTERS) as u32,
            _pad: 0,
            clusters: [UnlabeledCluster::default(); MAX_CLUSTERS],
        };
        for (i, c) in self.clusters.iter().take(MAX_CLUSTERS).enumerate() {
            snap.clusters[i] = *c;
        }
        snap
    }

    pub fn publish_to_shm(&self, bus: &ShmBus) {
        bus.publish_objects(&self.objects.snapshot());
        bus.publish_skills(&self.skills.snapshot());
        bus.publish_deltas(&self.deltas.snapshot());
        bus.publish_clusters(&self.clusters_snapshot());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fulcrum_types::{MaterialClass, VisibilityState};

    #[test]
    fn system2_reacquires_human_moved_and_rotated_object_without_waking_vlm() {
        let cfg =
            SpatialConfig::derive_from_sensor(0.004, 0.002, 0.003, 0.03, 200_000_000).unwrap();
        let mut mem = WorldMemory::new(cfg);
        mem.esdf.set_table_z(0.0);

        // Start completely untagged -> System 2 discovers unlabeled cluster [1] first!
        let mut cloud0 = PointCloudSoA::default();
        for ix in -2..=2 {
            for iy in -2..=2 {
                cloud0.push([0.45 + ix as f32 * 0.01, iy as f32 * 0.01, 0.04]);
            }
        }
        let obs0 = [ObservedCluster {
            centroid: [0.45, 0.00, 0.04],
            half_extents: [0.035, 0.035, 0.04],
            quat: Some([1.0, 0.0, 0.0, 0.0]),
            point_count: 25,
            mean_rgb: None,
        }];
        mem.tick(&cloud0, &obs0, 10_000_000, None);
        assert_eq!(mem.clusters.len(), 1);
        assert_eq!(mem.clusters[0].cluster_id, 1);
        assert!(mem.clusters[0].tagged_key.is_empty());

        // VLM visually tags cluster [1] -> binds live geometry with zero hardcoded coordinates!
        let key = mem
            .tag_cluster(
                1,
                "ceramic_mug",
                1,
                MaterialClass::Ceramic,
                0.7,
                true,
                false,
                10_000_000,
            )
            .unwrap();
        assert_eq!(mem.clusters[0].tagged_key, key);

        // Human slides the mug 14 cm to +Y AND rotates it 45 deg around Z — zero VLM calls!
        let mut cloud = PointCloudSoA::default();
        for ix in -2..=2 {
            for iy in -2..=2 {
                cloud.push([0.45 + ix as f32 * 0.01, 0.14 + iy as f32 * 0.01, 0.04]);
            }
        }
        let half_45 = (45.0_f32.to_radians()) * 0.5;
        let q45 = [half_45.cos(), 0.0, 0.0, half_45.sin()];
        let clusters = [ObservedCluster {
            centroid: [0.45, 0.14, 0.04],
            half_extents: [0.035, 0.035, 0.04],
            quat: Some(q45),
            point_count: 25,
            mean_rgb: None,
        }];

        let relocated = mem.tick(&cloud, &clusters, 30_000_000, None);
        assert_eq!(relocated.len(), 1);
        assert_eq!(relocated[0].0, key);
        let slot = mem
            .objects
            .require_tracked(key, 30_000_000, cfg.tracking_max_age_ns)
            .unwrap();
        assert!((slot.pos_world[1] - 0.14).abs() < 1e-4);
        assert!(
            (slot.quat_world[3] - q45[3]).abs() < 1e-3,
            "orientation not updated: {:?}",
            slot.quat_world
        );
        assert_eq!(slot.visibility, VisibilityState::Visible as u8);
        assert_eq!(mem.clusters[0].cluster_id, 1);
        assert_eq!(mem.clusters[0].tagged_key, key);
    }

    #[test]
    fn vanished_object_triggers_fail_fast_tracking_lost() {
        let cfg =
            SpatialConfig::derive_from_sensor(0.004, 0.002, 0.003, 0.03, 100_000_000).unwrap();
        let mut mem = WorldMemory::new(cfg);
        let key = mem
            .objects
            .upsert_object(
                "glass",
                1,
                [0.50, 0.0, 0.05],
                [1.0, 0.0, 0.0, 0.0],
                [0.03, 0.03, 0.05],
                MaterialClass::Glass,
                0.9,
                0.15,
                false,
                0,
            )
            .unwrap();

        let empty = PointCloudSoA::default();
        mem.tick(&empty, &[], 150_000_000, None);
        let err = mem
            .objects
            .require_tracked(key, 150_000_000, cfg.tracking_max_age_ns)
            .unwrap_err();
        assert_eq!(err.kind, fulcrum_types::FaultKind::TrackingLost);
    }

    #[test]
    fn global_visual_sig_reidentifies_45cm_workspace_jump_without_vlm() {
        let cfg =
            SpatialConfig::derive_from_sensor(0.004, 0.002, 0.003, 0.03, 100_000_000).unwrap();
        let mut mem = WorldMemory::new(cfg);
        let key = mem
            .objects
            .upsert_object(
                "long_bar",
                1,
                [0.40, -0.22, 0.03],
                [1.0, 0.0, 0.0, 0.0],
                [0.060, 0.018, 0.025],
                MaterialClass::Wood,
                0.2,
                1.0,
                false,
                10_000_000,
            )
            .unwrap();
        let orig_track = mem.objects.get(key).unwrap().track_id;
        assert!(orig_track >= 1);

        // Human picks up the bar and sets it 46 cm across the table rotated 90 deg, next to a distractor cube.
        let cloud = PointCloudSoA::default();
        let clusters = [
            ObservedCluster {
                centroid: [0.42, 0.24, 0.03],
                half_extents: [0.018, 0.060, 0.025], // rotated 90 deg!
                quat: Some([0.7071, 0.0, 0.0, 0.7071]),
                point_count: 45,
                mean_rgb: None,
            },
            ObservedCluster {
                centroid: [0.55, 0.10, 0.06],
                half_extents: [0.065, 0.065, 0.060], // big distractor box
                quat: None,
                point_count: 180,
                mean_rgb: None,
            },
        ];
        let relocated = mem.tick(&cloud, &clusters, 40_000_000, None);
        assert_eq!(relocated.len(), 1);
        assert_eq!(relocated[0].0, key);
        let slot = mem
            .objects
            .require_tracked(key, 40_000_000, cfg.tracking_max_age_ns)
            .unwrap();
        assert_eq!(slot.track_id, orig_track);
        assert!((slot.pos_world[1] - 0.24).abs() < 1e-4);
    }

    /// The wanted thing disappears while a thing of the same size stands elsewhere.
    #[test]
    fn a_lost_thing_is_not_a_twin_that_stood_there_all_along() {
        let cfg =
            SpatialConfig::derive_from_sensor(0.004, 0.002, 0.003, 0.03, 250_000_000).unwrap();
        let mut mem = WorldMemory::new(cfg);
        let half = [0.022f32, 0.015, 0.035];
        let body = |x: f32, y: f32| ObservedCluster {
            centroid: [x, y, 0.035],
            half_extents: half,
            quat: Some([1.0, 0.0, 0.0, 0.0]),
            point_count: 125,
            mean_rgb: None,
        };
        let cloud = |at: &[[f32; 2]]| {
            let mut cloud = PointCloudSoA::with_capacity(400);
            for [x, y] in at {
                for i in 0..125 {
                    let f = |k: i32, h: f32| (k as f32 / 2.0 - 1.0) * h;
                    cloud.push([
                        x + f(i % 5, half[0]),
                        y + f(i / 5 % 5, half[1]),
                        0.035 + f(i / 25, half[2]),
                    ]);
                }
            }
            cloud
        };
        let (plug, twin) = ([0.486, 0.197], [0.503, -0.023]);
        let both = [body(plug[0], plug[1]), body(twin[0], twin[1])];
        let tick = 60_000_000;
        mem.tick(&cloud(&[plug, twin]), &both, tick, None);
        let id = mem.clusters[0].cluster_id;
        let key = mem
            .tag_cluster(
                id,
                "plug",
                1,
                MaterialClass::Unknown,
                0.0,
                false,
                false,
                tick,
            )
            .unwrap();
        for t in 2..=30 {
            mem.tick(&cloud(&[plug, twin]), &both, t * tick, None);
        }
        for t in 31..=33 {
            mem.tick(&cloud(&[twin]), &both[1..], t * tick, None);
        }
        let at = mem.objects.get(key).unwrap().pos_world;
        assert!((at[1] - plug[1]).abs() < 0.01, "taken for the twin: {at:?}");
    }

    #[test]
    fn global_signature_refuses_ambiguous_identical_clones() {
        let cfg =
            SpatialConfig::derive_from_sensor(0.004, 0.002, 0.003, 0.03, 100_000_000).unwrap();
        let mut mem = WorldMemory::new(cfg);
        let key = mem
            .objects
            .upsert_object(
                "mug",
                1,
                [0.40, -0.25, 0.04],
                [1.0, 0.0, 0.0, 0.0],
                [0.035, 0.035, 0.045],
                MaterialClass::Ceramic,
                0.7,
                0.5,
                true,
                10_000_000,
            )
            .unwrap();
        let cloud = PointCloudSoA::default();
        // Two identical unowned mugs appear far away -> refuse silent swap (TrackingLost after timeout)!
        let clones = [
            ObservedCluster {
                centroid: [0.42, 0.22, 0.04],
                half_extents: [0.035, 0.035, 0.045],
                quat: None,
                point_count: 50,
                mean_rgb: None,
            },
            ObservedCluster {
                centroid: [0.52, 0.26, 0.04],
                half_extents: [0.035, 0.035, 0.045],
                quat: None,
                point_count: 50,
                mean_rgb: None,
            },
        ];
        mem.tick(&cloud, &clones, 160_000_000, None);
        let err = mem
            .objects
            .require_tracked(key, 160_000_000, cfg.tracking_max_age_ns)
            .unwrap_err();
        assert_eq!(err.kind, fulcrum_types::FaultKind::TrackingLost);
    }

    #[test]
    fn rgb_visual_sig_separates_identical_size_different_color_swap_45cm() {
        let cfg =
            SpatialConfig::derive_from_sensor(0.004, 0.002, 0.003, 0.03, 100_000_000).unwrap();
        let mut mem = WorldMemory::new(cfg);

        // Two IDENTICALLY-SIZED cans: red soup vs blue beans.
        let cloud0 = PointCloudSoA::default();
        let obs0 = [
            ObservedCluster {
                centroid: [0.42, -0.22, 0.046],
                half_extents: [0.032, 0.032, 0.046],
                quat: None,
                point_count: 60,
                mean_rgb: Some([0.88, 0.16, 0.14]),
            },
            ObservedCluster {
                centroid: [0.42, 0.22, 0.046],
                half_extents: [0.032, 0.032, 0.046],
                quat: None,
                point_count: 60,
                mean_rgb: Some([0.14, 0.26, 0.86]),
            },
        ];
        mem.tick(&cloud0, &obs0, 10_000_000, None);
        let red_id = mem
            .clusters
            .iter()
            .find(|c| c.centroid[1] < 0.0)
            .unwrap()
            .cluster_id;
        let blue_id = mem
            .clusters
            .iter()
            .find(|c| c.centroid[1] > 0.0)
            .unwrap()
            .cluster_id;
        let red_key = mem
            .tag_cluster(
                red_id,
                "red_can",
                1,
                MaterialClass::Metal,
                0.2,
                false,
                false,
                10_000_000,
            )
            .unwrap();
        let blue_key = mem
            .tag_cluster(
                blue_id,
                "blue_can",
                1,
                MaterialClass::Metal,
                0.2,
                false,
                false,
                10_000_000,
            )
            .unwrap();
        let red_tid = mem.objects.get(red_key).unwrap().track_id;
        let blue_tid = mem.objects.get(blue_key).unwrap().track_id;

        // Human SWAPS both identically-sized cans 44 cm across the table (with slight lighting drift)!
        let swapped = [
            ObservedCluster {
                centroid: [0.42, 0.22, 0.046],
                half_extents: [0.032, 0.032, 0.046],
                quat: None,
                point_count: 60,
                mean_rgb: Some([0.84, 0.18, 0.16]),
            },
            ObservedCluster {
                centroid: [0.42, -0.22, 0.046],
                half_extents: [0.032, 0.032, 0.046],
                quat: None,
                point_count: 60,
                mean_rgb: Some([0.16, 0.29, 0.82]),
            },
        ];
        mem.tick(&cloud0, &swapped, 40_000_000, None);
        let r_slot = mem
            .objects
            .require_tracked(red_key, 40_000_000, cfg.tracking_max_age_ns)
            .unwrap();
        let b_slot = mem
            .objects
            .require_tracked(blue_key, 40_000_000, cfg.tracking_max_age_ns)
            .unwrap();
        assert_eq!(r_slot.track_id, red_tid);
        assert_eq!(b_slot.track_id, blue_tid);
        assert!(
            (r_slot.pos_world[1] - 0.22).abs() < 1e-4,
            "red_can should re-lock to +0.22, got {:?}",
            r_slot.pos_world
        );
        assert!(
            (b_slot.pos_world[1] + 0.22).abs() < 1e-4,
            "blue_can should re-lock to -0.22, got {:?}",
            b_slot.pos_world
        );
    }

    /// A can moved 5.5 cm by a person still leaves a few of its points in its old place.
    fn can_after_a_short_move(hidden: bool) -> f32 {
        let cfg = SpatialConfig::derive_from_sensor(0.004, 0.001, 0.002, 0.024, 400_000_000)
            .expect("cfg");
        let mut mem = WorldMemory::new(cfg);
        let key = mem
            .objects
            .upsert_object(
                "can",
                1,
                [0.58, -0.280, 0.040],
                [1.0, 0.0, 0.0, 0.0],
                [0.026, 0.029, 0.043],
                MaterialClass::Metal,
                0.0,
                0.35,
                false,
                0,
            )
            .expect("slot");
        let mut cloud = PointCloudSoA::with_capacity(2048);
        for a in 0..60 {
            for z in 1..10 {
                let (s, c) = (a as f32 * 0.10472).sin_cos();
                cloud.push([0.576 + 0.026 * c, -0.224 + 0.028 * s, 0.008 * z as f32]);
            }
        }
        let seen = ObservedCluster {
            centroid: [0.576, -0.224, 0.040],
            half_extents: [0.026, 0.026, 0.040],
            quat: None,
            point_count: cloud.len() as u32,
            mean_rgb: None,
        };
        for tick in 1..4u64 {
            mem.maybe_hidden = Some(if hidden { vec![key] } else { Vec::new() });
            mem.tick(&cloud, &[seen], tick * 16_000_000, None);
        }
        mem.objects.get(key).expect("slot").pos_world[1]
    }

    #[test]
    fn stray_points_do_not_hold_an_object_in_a_place_seen_empty() {
        assert!((can_after_a_short_move(false) + 0.224).abs() < 0.002);
        assert!((can_after_a_short_move(true) + 0.280).abs() < 0.002);
    }
}
