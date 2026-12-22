//! Tier 3 Object-Centric Skill Memory (`SkillCache[class_hash]`).
//! Stores grasp offsets, adaptive grip forces, and flip axes strictly in the object's local frame.

use fulcrum_shm::SkillTableSnapshot;
use fulcrum_types::{FaultKind, GraspMode, MAX_SKILL_ENTRIES, SkillEntry};

pub struct SkillCache {
    entries: [SkillEntry; MAX_SKILL_ENTRIES],
    count: usize,
}

impl Default for SkillCache {
    fn default() -> Self {
        Self::new()
    }
}

impl SkillCache {
    pub fn new() -> Self {
        Self {
            entries: [SkillEntry::default(); MAX_SKILL_ENTRIES],
            count: 0,
        }
    }

    pub fn get(&self, class_hash: u64) -> Option<&SkillEntry> {
        self.entries[..self.count]
            .iter()
            .find(|e| e.class_hash == class_hash)
    }

    pub fn get_or_init(
        &mut self,
        class_hash: u64,
        default_force_n: f32,
        default_clearance_m: f32,
    ) -> &mut SkillEntry {
        if let Some(pos) = self.entries[..self.count]
            .iter()
            .position(|e| e.class_hash == class_hash)
        {
            return &mut self.entries[pos];
        }
        let idx = if self.count < MAX_SKILL_ENTRIES {
            let i = self.count;
            self.count += 1;
            i
        } else {
            MAX_SKILL_ENTRIES - 1
        };
        self.entries[idx] = SkillEntry {
            class_hash,
            preferred_grasp: GraspMode::TopPinch as u8,
            _pad: [0; 3],
            learned_grip_force_n: default_force_n,
            local_grasp_offset: [0.0, 0.0, 0.0],
            local_grasp_quat: [1.0, 0.0, 0.0, 0.0],
            local_flip_axis: [1.0, 0.0, 0.0],
            approach_clearance_m: default_clearance_m,
            successes: 0,
            slips: 0,
            jams: 0,
            last_fault_kind: FaultKind::None as u32,
        };
        &mut self.entries[idx]
    }

    pub fn record_success(
        &mut self,
        class_hash: u64,
        grasp_mode: GraspMode,
        grip_force_n: f32,
        default_clearance_m: f32,
    ) {
        let entry = self.get_or_init(class_hash, grip_force_n, default_clearance_m);
        entry.preferred_grasp = grasp_mode as u8;
        entry.learned_grip_force_n = 0.7 * entry.learned_grip_force_n + 0.3 * grip_force_n;
        entry.successes = entry.successes.saturating_add(1);
        entry.last_fault_kind = FaultKind::None as u32;
    }

    /// Adapt object-local grip force upward cleanly after a physical slip event, bounded by max force.
    pub fn record_slip(
        &mut self,
        class_hash: u64,
        max_grip_force_n: f32,
        default_clearance_m: f32,
    ) {
        let entry = self.get_or_init(class_hash, 0.5 * max_grip_force_n, default_clearance_m);
        entry.slips = entry.slips.saturating_add(1);
        entry.learned_grip_force_n = (entry.learned_grip_force_n * 1.25).min(max_grip_force_n);
        entry.last_fault_kind = FaultKind::SlipDetected as u32;
    }

    pub fn record_jam(&mut self, class_hash: u64, default_force_n: f32, default_clearance_m: f32) {
        let entry = self.get_or_init(class_hash, default_force_n, default_clearance_m);
        entry.jams = entry.jams.saturating_add(1);
        entry.last_fault_kind = FaultKind::ForceLimitExceeded as u32;
    }

    /// Learn from a physical contact jam, stall, or clearance fault on `class_hash` by storing the
    /// exact fault and stepping `approach_clearance_m` up by one voxel (bounded by `max_clearance_m`).
    pub fn record_contact_fault(
        &mut self,
        class_hash: u64,
        fault_kind: FaultKind,
        default_force_n: f32,
        default_clearance_m: f32,
        step_m: f32,
        max_clearance_m: f32,
    ) {
        let entry = self.get_or_init(class_hash, default_force_n, default_clearance_m);
        entry.jams = entry.jams.saturating_add(1);
        entry.last_fault_kind = fault_kind as u32;
        if step_m > 0.0 && max_clearance_m > default_clearance_m {
            entry.approach_clearance_m = (entry.approach_clearance_m + step_m).min(max_clearance_m);
        }
    }

    /// Learned entries, for persisting across daemon restarts.
    pub fn entries(&self) -> &[SkillEntry] {
        &self.entries[..self.count]
    }

    /// Replace the cache with previously persisted entries (extra entries beyond capacity are dropped).
    pub fn restore(&mut self, entries: &[SkillEntry]) {
        let n = entries.len().min(MAX_SKILL_ENTRIES);
        self.entries[..n].copy_from_slice(&entries[..n]);
        self.count = n;
    }

    pub fn snapshot(&self) -> SkillTableSnapshot {
        SkillTableSnapshot {
            count: self.count as u32,
            _pad: 0,
            entries: self.entries,
        }
    }
}
