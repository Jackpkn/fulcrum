//! Tier 4 Episodic Delta Log: compact ring buffer of discrete physical state transitions.

use fulcrum_shm::DeltaLogSnapshot;
use fulcrum_types::{DELTA_RING_CAPACITY, DeltaEvent, DeltaEventKind, FaultKind, ObjectKey};

pub struct EpisodicDeltaLog {
    events: [DeltaEvent; DELTA_RING_CAPACITY],
    write_seq: u64,
}

impl Default for EpisodicDeltaLog {
    fn default() -> Self {
        Self::new()
    }
}

impl EpisodicDeltaLog {
    pub fn new() -> Self {
        Self {
            events: [DeltaEvent::default(); DELTA_RING_CAPACITY],
            write_seq: 0,
        }
    }

    pub fn push(
        &mut self,
        timestamp_ns: u64,
        kind: DeltaEventKind,
        subject: ObjectKey,
        secondary: ObjectKey,
        pos_world: [f32; 3],
        metric: f32,
        fault_kind: FaultKind,
    ) -> u64 {
        self.write_seq = self.write_seq.wrapping_add(1);
        let idx = (self.write_seq as usize - 1) % DELTA_RING_CAPACITY;
        self.events[idx] = DeltaEvent {
            seq: self.write_seq,
            timestamp_ns,
            kind: kind as u32,
            fault_kind: fault_kind as u32,
            subject,
            secondary,
            pos_world,
            metric,
        };
        self.write_seq
    }

    /// Number of the latest event.
    pub fn last_seq(&self) -> u64 {
        self.write_seq
    }

    pub fn since(&self, after_seq: u64) -> Vec<DeltaEvent> {
        let mut out: Vec<DeltaEvent> = self
            .events
            .iter()
            .copied()
            .filter(|e| e.seq > after_seq)
            .collect();
        out.sort_by_key(|e| e.seq);
        out
    }

    pub fn snapshot(&self) -> DeltaLogSnapshot {
        DeltaLogSnapshot {
            write_seq: self.write_seq,
            events: self.events,
        }
    }
}
