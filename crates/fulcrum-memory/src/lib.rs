pub mod delta_log;
pub mod esdf;
pub mod registry;
pub mod skill_cache;
pub mod tracker;

pub use delta_log::EpisodicDeltaLog;
pub use esdf::SparseEsdf;
pub use registry::{ObjectRegistry, normalize_quat, quat_to_world_to_local_rows, rotate_vec_by_quat};
pub use skill_cache::SkillCache;
pub use tracker::{LiveDisturbanceTracker, ObservedCluster};

use fulcrum_shm::ShmBus;
use fulcrum_simd::PointCloudSoA;
use fulcrum_types::{ObjectKey, SpatialConfig};

/// Unified System 2 physical memory manager synchronized directly to shared memory (`ShmBus`).
pub struct WorldMemory {
    pub cfg: SpatialConfig,
    pub objects: ObjectRegistry,
    pub esdf: SparseEsdf,
    pub skills: SkillCache,
    pub deltas: EpisodicDeltaLog,
    pub tracker: LiveDisturbanceTracker,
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
        }
    }

    /// Run one 60–200 Hz System 2 update: re-track human disturbances, refresh ESDF, publish to SHM.
    pub fn tick(
        &mut self,
        cloud: &PointCloudSoA,
        clusters: &[ObservedCluster],
        now_ns: u64,
        shm: Option<&ShmBus>,
    ) -> Vec<(ObjectKey, [f32; 3])> {
        let relocated = self.tracker.update(
            cloud,
            clusters,
            &mut self.objects,
            &mut self.deltas,
            &self.cfg,
            now_ns,
            self.esdf.table_z(),
        );
        self.esdf
            .update_from_cloud(cloud, self.objects.active_slots(), now_ns);
        if let Some(bus) = shm {
            self.publish_to_shm(bus);
        }
        relocated
    }

    pub fn publish_to_shm(&self, bus: &ShmBus) {
        bus.publish_objects(&self.objects.snapshot());
        bus.publish_skills(&self.skills.snapshot());
        bus.publish_deltas(&self.deltas.snapshot());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fulcrum_types::{MaterialClass, VisibilityState};

    #[test]
    fn system2_reacquires_human_moved_object_without_waking_vlm() {
        let cfg = SpatialConfig::derive_from_sensor(0.004, 0.002, 0.003, 0.03, 200_000_000).unwrap();
        let mut mem = WorldMemory::new(cfg);
        mem.esdf.set_table_z(0.0);

        let key = mem
            .objects
            .upsert_object(
                "ceramic_mug",
                1,
                [0.45, 0.00, 0.04],
                [1.0, 0.0, 0.0, 0.0],
                [0.035, 0.035, 0.04],
                MaterialClass::Ceramic,
                0.7,
                0.25,
                false,
                10_000_000,
            )
            .unwrap();

        // Human slides the mug 14 cm to +Y; original OBB is now empty!
        let mut cloud = PointCloudSoA::default();
        for ix in -2..=2 {
            for iy in -2..=2 {
                cloud.push([0.45 + ix as f32 * 0.01, 0.14 + iy as f32 * 0.01, 0.04]);
            }
        }
        let clusters = [ObservedCluster {
            centroid: [0.45, 0.14, 0.04],
            half_extents: [0.035, 0.035, 0.04],
            quat: None,
            point_count: 25,
        }];

        let relocated = mem.tick(&cloud, &clusters, 30_000_000, None);
        assert_eq!(relocated.len(), 1);
        assert_eq!(relocated[0].0, key);
        let slot = mem.objects.require_tracked(key, 30_000_000, cfg.tracking_max_age_ns).unwrap();
        assert!((slot.pos_world[1] - 0.14).abs() < 1e-4);
        assert_eq!(slot.visibility, VisibilityState::Visible as u8);
        assert_eq!(mem.deltas.since(0).len(), 1);
    }

    #[test]
    fn vanished_object_triggers_fail_fast_tracking_lost() {
        let cfg = SpatialConfig::derive_from_sensor(0.004, 0.002, 0.003, 0.03, 100_000_000).unwrap();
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
}
