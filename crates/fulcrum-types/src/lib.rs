pub mod config;
pub mod episode;
pub mod fault;
pub mod hash;
pub mod state;
pub mod trace;

pub use config::{
    KernelConfig, LinkCapsule, MAX_DOF, MAX_LINK_CAPSULES, MotionConfig, RobotSpec, SafetyConfig,
    SpatialConfig,
};
pub use episode::{EpisodeRecord, HarnessReport, op_name};
pub use fault::{FaultKind, SafetyFault};
pub use hash::{ObjectKey, class_hash};
pub use state::{
    CommandOp, CommandPacket, CommandReceipt, ControllerMode, DELTA_RING_CAPACITY, DeltaEvent,
    DeltaEventKind, GraspMode, MAX_CLUSTERS, MAX_OBJECT_SLOTS, MAX_SKILL_ENTRIES, MaterialClass,
    ObjectSlot, RobotTelemetry, SkillEntry, UnlabeledCluster, VisibilityState,
};
pub use trace::{
    CommandTrace, MAX_TRACE_STAGES, StageTiming, TRACE_RING_CAPACITY, TraceSummaryJson,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_hash_is_deterministic_and_normalized() {
        assert_eq!(class_hash("Tall Glass"), class_hash("tall_glass"));
        assert_eq!(class_hash("  red-cube "), class_hash("RED_CUBE"));
        assert_ne!(class_hash("mug"), class_hash("bowl"));
    }

    #[test]
    fn spatial_config_derives_from_sensor_without_hardcoding() {
        let fine =
            SpatialConfig::derive_from_sensor(0.002, 0.001, 0.002, 0.025, 250_000_000).unwrap();
        let coarse =
            SpatialConfig::derive_from_sensor(0.008, 0.003, 0.004, 0.050, 250_000_000).unwrap();
        assert!(fine.voxel_size_m < coarse.voxel_size_m);
        assert!(fine.safety_clearance_m < coarse.safety_clearance_m);
        assert!(SpatialConfig::derive_from_sensor(0.0, 0.001, 0.002, 0.02, 100).is_err());
    }

    #[test]
    fn repr_c_structs_are_compact_and_copy() {
        let mut slot = ObjectSlot::default();
        slot.key = ObjectKey::from_label("ceramic_mug", 1);
        slot.set_label("ceramic_mug");
        assert_eq!(slot.label_str(), "ceramic_mug");
        assert!(std::mem::size_of::<ObjectSlot>() <= 192);
    }
}
