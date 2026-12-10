//! Deterministic FNV-1a 64-bit class hashing and stable object identity keys.

use serde::{Deserialize, Serialize};

const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x00000100000001b3;

/// Compute a deterministic, case-insensitive, whitespace-normalized 64-bit FNV-1a class hash.
pub fn class_hash(label: &str) -> u64 {
    let mut h = FNV_OFFSET_BASIS;
    let mut prev_space = true;
    for b in label.trim().bytes() {
        let ch = b.to_ascii_lowercase();
        let is_ws = ch.is_ascii_whitespace() || ch == b'-' || ch == b'_';
        if is_ws {
            if !prev_space {
                h ^= u64::from(b'_');
                h = h.wrapping_mul(FNV_PRIME);
                prev_space = true;
            }
            continue;
        }
        prev_space = false;
        h ^= u64::from(ch);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Stable cross-frame object key combining semantic class hash and instance ordinal.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ObjectKey {
    pub class_hash: u64,
    pub instance_id: u32,
    pub _pad: u32,
}

impl ObjectKey {
    pub const EMPTY: Self = Self {
        class_hash: 0,
        instance_id: 0,
        _pad: 0,
    };

    #[inline]
    pub const fn new(class_hash: u64, instance_id: u32) -> Self {
        Self {
            class_hash,
            instance_id,
            _pad: 0,
        }
    }

    #[inline]
    pub fn from_label(label: &str, instance_id: u32) -> Self {
        Self::new(class_hash(label), instance_id)
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.class_hash == 0 && self.instance_id == 0
    }
}
