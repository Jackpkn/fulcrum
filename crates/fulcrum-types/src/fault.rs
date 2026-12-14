//! Fail-fast physical safety faults. Zero silent fallbacks anywhere in the kernel.

use crate::hash::ObjectKey;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Numeric fault discriminant mirrored verbatim in C/Python shared memory.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FaultKind {
    None = 0,
    BlockedBy = 1,
    SweptCollision = 2,
    TrackingLost = 3,
    ForceLimitExceeded = 4,
    SlipDetected = 5,
    UnstableStack = 6,
    UnreachablePose = 7,
    InvalidTarget = 8,
    GripperEmpty = 9,
    GripperOccupied = 10,
    EmergencyStop = 11,
    /// A commanded waypoint stopped making progress (obstruction, unreachable contact, stale goal).
    MotionStalled = 12,
    /// The client cancelled the command (queued or mid-motion); the arm holds its pose.
    Cancelled = 13,
}

/// Fixed-size `#[repr(C)]` safety fault packet suitable for zero-copy shared memory.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SafetyFault {
    pub kind: FaultKind,
    pub link_or_code: u32,
    pub subject: ObjectKey,
    pub blocker: ObjectKey,
    pub metric_a: f32,
    pub metric_b: f32,
    pub vec_a: [f32; 3],
    pub _pad: u32,
}

impl Default for SafetyFault {
    fn default() -> Self {
        Self::NONE
    }
}

impl SafetyFault {
    pub const NONE: Self = Self {
        kind: FaultKind::None,
        link_or_code: 0,
        subject: ObjectKey::EMPTY,
        blocker: ObjectKey::EMPTY,
        metric_a: 0.0,
        metric_b: 0.0,
        vec_a: [0.0; 3],
        _pad: 0,
    };

    pub fn blocked_by(
        subject: ObjectKey,
        blocker: ObjectKey,
        clearance_gap_m: f32,
        suggested_park_xyz: [f32; 3],
    ) -> Self {
        Self {
            kind: FaultKind::BlockedBy,
            link_or_code: 0,
            subject,
            blocker,
            metric_a: clearance_gap_m,
            metric_b: 0.0,
            vec_a: suggested_park_xyz,
            _pad: 0,
        }
    }

    pub fn swept_collision(link_index: u32, min_sdf_m: f32, required_clearance_m: f32) -> Self {
        Self {
            kind: FaultKind::SweptCollision,
            link_or_code: link_index,
            subject: ObjectKey::EMPTY,
            blocker: ObjectKey::EMPTY,
            metric_a: min_sdf_m,
            metric_b: required_clearance_m,
            vec_a: [0.0; 3],
            _pad: 0,
        }
    }

    pub fn tracking_lost(subject: ObjectKey, age_ms: f32) -> Self {
        Self {
            kind: FaultKind::TrackingLost,
            link_or_code: 0,
            subject,
            blocker: ObjectKey::EMPTY,
            metric_a: age_ms,
            metric_b: 0.0,
            vec_a: [0.0; 3],
            _pad: 0,
        }
    }

    pub fn force_limit(force_n: f32, limit_n: f32, force_axis: [f32; 3]) -> Self {
        Self {
            kind: FaultKind::ForceLimitExceeded,
            link_or_code: 0,
            subject: ObjectKey::EMPTY,
            blocker: ObjectKey::EMPTY,
            metric_a: force_n,
            metric_b: limit_n,
            vec_a: force_axis,
            _pad: 0,
        }
    }

    pub fn slip_detected(jaw_width_m: f32, payload_drop_n: f32) -> Self {
        Self {
            kind: FaultKind::SlipDetected,
            link_or_code: 0,
            subject: ObjectKey::EMPTY,
            blocker: ObjectKey::EMPTY,
            metric_a: jaw_width_m,
            metric_b: payload_drop_n,
            vec_a: [0.0; 3],
            _pad: 0,
        }
    }

    pub fn unstable_stack(
        subject: ObjectKey,
        base: ObjectKey,
        com_offset_m: f32,
        max_margin_m: f32,
    ) -> Self {
        Self {
            kind: FaultKind::UnstableStack,
            link_or_code: 0,
            subject,
            blocker: base,
            metric_a: com_offset_m,
            metric_b: max_margin_m,
            vec_a: [0.0; 3],
            _pad: 0,
        }
    }

    pub fn unreachable(code: u32, target_xyz: [f32; 3]) -> Self {
        Self {
            kind: FaultKind::UnreachablePose,
            link_or_code: code,
            subject: ObjectKey::EMPTY,
            blocker: ObjectKey::EMPTY,
            metric_a: 0.0,
            metric_b: 0.0,
            vec_a: target_xyz,
            _pad: 0,
        }
    }

    pub fn motion_stalled(
        waypoint: u32,
        residual_m: f32,
        tolerance_m: f32,
        target_xyz: [f32; 3],
    ) -> Self {
        Self {
            kind: FaultKind::MotionStalled,
            link_or_code: waypoint,
            subject: ObjectKey::EMPTY,
            blocker: ObjectKey::EMPTY,
            metric_a: residual_m,
            metric_b: tolerance_m,
            vec_a: target_xyz,
            _pad: 0,
        }
    }

    pub fn invalid_target(subject: ObjectKey) -> Self {
        Self {
            kind: FaultKind::InvalidTarget,
            link_or_code: 0,
            subject,
            blocker: ObjectKey::EMPTY,
            metric_a: 0.0,
            metric_b: 0.0,
            vec_a: [0.0; 3],
            _pad: 0,
        }
    }

    pub fn simple(kind: FaultKind) -> Self {
        Self { kind, ..Self::NONE }
    }
}

impl fmt::Display for SafetyFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            FaultKind::BlockedBy => write!(
                f,
                "BlockedBy(blocker={:#x}#{}, gap={:.4}m, park={:?})",
                self.blocker.class_hash, self.blocker.instance_id, self.metric_a, self.vec_a
            ),
            FaultKind::SweptCollision => write!(
                f,
                "SweptCollision(link={}, min_sdf={:.4}m < req={:.4}m)",
                self.link_or_code, self.metric_a, self.metric_b
            ),
            FaultKind::TrackingLost => write!(
                f,
                "TrackingLost(obj={:#x}#{}, age={:.1}ms)",
                self.subject.class_hash, self.subject.instance_id, self.metric_a
            ),
            FaultKind::ForceLimitExceeded => write!(
                f,
                "ForceLimitExceeded({:.2}N > {:.2}N, axis={:?})",
                self.metric_a, self.metric_b, self.vec_a
            ),
            FaultKind::SlipDetected => write!(
                f,
                "SlipDetected(jaw={:.4}m, drop={:.2}N)",
                self.metric_a, self.metric_b
            ),
            FaultKind::UnstableStack => write!(
                f,
                "UnstableStack(offset={:.4}m > margin={:.4}m)",
                self.metric_a, self.metric_b
            ),
            other => write!(f, "{other:?}(code={})", self.link_or_code),
        }
    }
}

impl std::error::Error for SafetyFault {}
