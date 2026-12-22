//! Tier 1 Working Object Memory: fixed-capacity Entity-Component Registry (`ObjectSlot[128]`).

use fulcrum_shm::ObjectTableSnapshot;
use fulcrum_types::{
    MAX_OBJECT_SLOTS, MaterialClass, ObjectKey, ObjectSlot, SafetyFault, VisibilityState,
    class_hash,
};

pub struct ObjectRegistry {
    slots: [ObjectSlot; MAX_OBJECT_SLOTS],
    count: usize,
    next_track_id: u32,
}

impl Default for ObjectRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ObjectRegistry {
    pub fn new() -> Self {
        Self {
            slots: [ObjectSlot::default(); MAX_OBJECT_SLOTS],
            count: 0,
            next_track_id: 1,
        }
    }

    /// Register or update semantic priors for an object (typically called once by VLM/Agent).
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_object(
        &mut self,
        label: &str,
        instance_id: u32,
        pos_world: [f32; 3],
        quat_world: [f32; 4],
        half_extents: [f32; 3],
        material: MaterialClass,
        fragility: f32,
        tilt_limit_rad: f32,
        is_container: bool,
        timestamp_ns: u64,
    ) -> Result<ObjectKey, SafetyFault> {
        let key = ObjectKey::new(class_hash(label), instance_id);
        let (idx, is_new) = match self.find_index(key) {
            Some(i) => (i, false),
            None => {
                if self.count >= MAX_OBJECT_SLOTS {
                    return Err(SafetyFault::invalid_target(key));
                }
                let i = self.count;
                self.count += 1;
                (i, true)
            }
        };
        let assigned_track = if is_new {
            let tid = self.next_track_id;
            self.next_track_id = self.next_track_id.saturating_add(1).max(1);
            tid
        } else {
            self.slots[idx].track_id.max(1)
        };
        let slot = &mut self.slots[idx];
        slot.key = key;
        slot.set_label(label);
        slot.pos_world = pos_world;
        slot.quat_world = normalize_quat(quat_world);
        slot.vel_world = [0.0; 3];
        slot.half_extents = half_extents;
        slot.top_normal_world = rotate_vec_by_quat(slot.quat_world, [0.0, 0.0, 1.0]);
        slot.material = material as u8;
        slot.fragility = fragility.clamp(0.0, 1.0);
        slot.tilt_limit_rad = tilt_limit_rad;
        slot.confidence = 1.0;
        slot.last_seen_ns = timestamp_ns;
        slot.occluded_by_slot = -1;
        slot.visibility = VisibilityState::Visible as u8;
        slot.is_container = u8::from(is_container);
        slot.track_id = assigned_track;
        slot.visual_sig = crate::tracker::compute_shape_signature(pos_world, half_extents);
        Ok(key)
    }

    #[inline]
    pub fn find_index(&self, key: ObjectKey) -> Option<usize> {
        self.slots[..self.count].iter().position(|s| s.key == key)
    }

    #[inline]
    pub fn get(&self, key: ObjectKey) -> Option<&ObjectSlot> {
        self.find_index(key).map(|i| &self.slots[i])
    }

    #[inline]
    pub fn get_mut(&mut self, key: ObjectKey) -> Option<&mut ObjectSlot> {
        self.find_index(key).map(|i| &mut self.slots[i])
    }

    /// Attach calibrated RGB appearance (`[0..1]`) to an existing slot's `visual_sig[8]`.
    pub fn set_visual_rgb(&mut self, key: ObjectKey, rgb: [f32; 3]) {
        if let Some(slot) = self.get_mut(key) {
            slot.visual_sig = crate::tracker::compute_visual_signature(
                slot.pos_world,
                slot.half_extents,
                Some(rgb),
            );
        }
    }

    /// Strict lookup: fails fast if object is missing or its tracking confidence is lost.
    pub fn require_tracked(
        &self,
        key: ObjectKey,
        now_ns: u64,
        max_age_ns: u64,
    ) -> Result<&ObjectSlot, SafetyFault> {
        let slot = self
            .get(key)
            .ok_or_else(|| SafetyFault::invalid_target(key))?;
        if slot.visibility == VisibilityState::TrackingLost as u8 {
            let age_ms = now_ns.saturating_sub(slot.last_seen_ns) as f32 / 1e6;
            return Err(SafetyFault::tracking_lost(key, age_ms));
        }
        if slot.visibility != VisibilityState::HeldByGripper as u8
            && now_ns.saturating_sub(slot.last_seen_ns) > max_age_ns
        {
            let age_ms = now_ns.saturating_sub(slot.last_seen_ns) as f32 / 1e6;
            return Err(SafetyFault::tracking_lost(key, age_ms));
        }
        Ok(slot)
    }

    /// Like `require_tracked`, but the pose must be confirmed by perception (not belief): use it
    /// for postconditions, where trusting a stale pose turns a failure into a silent success.
    pub fn require_observed(
        &self,
        key: ObjectKey,
        now_ns: u64,
        max_age_ns: u64,
    ) -> Result<&ObjectSlot, SafetyFault> {
        let slot = self.require_tracked(key, now_ns, max_age_ns)?;
        if slot.visibility != VisibilityState::Visible as u8 {
            let age_ms = now_ns.saturating_sub(slot.last_seen_ns) as f32 / 1e6;
            return Err(SafetyFault::tracking_lost(key, age_ms));
        }
        Ok(slot)
    }

    #[inline]
    pub fn active_slots(&self) -> &[ObjectSlot] {
        &self.slots[..self.count]
    }

    #[inline]
    pub fn active_slots_mut(&mut self) -> &mut [ObjectSlot] {
        &mut self.slots[..self.count]
    }

    /// Grasping is verified by the jaws, so it confirms the object. Releasing is not an
    /// observation: the object may have been snatched or dropped, so it stays unconfirmed until
    /// perception sees it again (see `require_observed`).
    pub fn set_held(&mut self, key: ObjectKey, held: bool, now_ns: u64) {
        if let Some(slot) = self.get_mut(key) {
            if held {
                slot.visibility = VisibilityState::HeldByGripper as u8;
                slot.last_seen_ns = now_ns;
                slot.confidence = 1.0;
            } else {
                slot.visibility = VisibilityState::MovedUnconfirmed as u8;
            }
        }
    }

    pub fn snapshot(&self) -> ObjectTableSnapshot {
        ObjectTableSnapshot {
            count: self.count as u32,
            _pad: 0,
            slots: self.slots,
        }
    }
}

pub fn normalize_quat(q: [f32; 4]) -> [f32; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 1e-6 {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

pub fn rotate_vec_by_quat(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let [w, x, y, z] = normalize_quat(q);
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]
}

/// 3x3 world-to-local rotation matrix (row-major transpose of quaternion rotation).
pub fn quat_to_world_to_local_rows(q: [f32; 4]) -> [f32; 9] {
    let [w, x, y, z] = normalize_quat(q);
    let r00 = 1.0 - 2.0 * (y * y + z * z);
    let r01 = 2.0 * (x * y - w * z);
    let r02 = 2.0 * (x * z + w * y);
    let r10 = 2.0 * (x * y + w * z);
    let r11 = 1.0 - 2.0 * (x * x + z * z);
    let r12 = 2.0 * (y * z - w * x);
    let r20 = 2.0 * (x * z - w * y);
    let r21 = 2.0 * (y * z + w * x);
    let r22 = 1.0 - 2.0 * (x * x + y * y);
    // Transpose (world -> local)
    [r00, r10, r20, r01, r11, r21, r02, r12, r22]
}
