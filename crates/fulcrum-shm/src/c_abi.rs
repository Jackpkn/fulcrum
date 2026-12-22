//! Direct C-ABI exports so Python/C/C++ agents attach to the exact same `mmap` Blackboard
//! with sub-microsecond latency — zero HTTP, zero WebSockets, zero UDP, zero JSON serialization.

use crate::region::ShmBus;
use fulcrum_types::{
    CommandPacket, CommandReceipt, CommandTrace, DELTA_RING_CAPACITY, DeltaEvent, MAX_CLUSTERS,
    MAX_OBJECT_SLOTS, MAX_SKILL_ENTRIES, ObjectSlot, RobotTelemetry, SkillEntry,
    TRACE_RING_CAPACITY, UnlabeledCluster,
};
use std::ffi::CStr;
use std::os::raw::c_char;

#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_shm_attach(path: *const c_char) -> *mut ShmBus {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(cstr) = unsafe { CStr::from_ptr(path) }.to_str() else {
        return std::ptr::null_mut();
    };
    match ShmBus::attach(cstr) {
        Ok(bus) => Box::into_raw(Box::new(bus)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_shm_close(handle: *mut ShmBus) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_shm_read_telemetry(
    handle: *const ShmBus,
    out: *mut RobotTelemetry,
) -> i32 {
    if handle.is_null() || out.is_null() {
        return -1;
    }
    let telem = unsafe { &*handle }.read_telemetry();
    unsafe {
        *out = telem;
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_shm_read_objects(
    handle: *const ShmBus,
    out_slots: *mut ObjectSlot,
    max_slots: u32,
) -> i32 {
    if handle.is_null() || out_slots.is_null() {
        return -1;
    }
    let snap = unsafe { &*handle }.read_objects();
    let count = (snap.count as usize)
        .min(MAX_OBJECT_SLOTS)
        .min(max_slots as usize);
    unsafe {
        std::ptr::copy_nonoverlapping(snap.slots.as_ptr(), out_slots, count);
    }
    count as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_shm_read_skills(
    handle: *const ShmBus,
    out_entries: *mut SkillEntry,
    max_entries: u32,
) -> i32 {
    if handle.is_null() || out_entries.is_null() {
        return -1;
    }
    let snap = unsafe { &*handle }.read_skills();
    let count = (snap.count as usize)
        .min(MAX_SKILL_ENTRIES)
        .min(max_entries as usize);
    unsafe {
        std::ptr::copy_nonoverlapping(snap.entries.as_ptr(), out_entries, count);
    }
    count as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_shm_read_deltas(
    handle: *const ShmBus,
    since_seq: u64,
    out_events: *mut DeltaEvent,
    max_events: u32,
) -> i32 {
    if handle.is_null() || out_events.is_null() {
        return -1;
    }
    let snap = unsafe { &*handle }.read_deltas();
    let mut written = 0usize;
    let cap = max_events as usize;
    for ev in snap.events.iter() {
        if ev.seq > since_seq && written < cap && written < DELTA_RING_CAPACITY {
            unsafe {
                *out_events.add(written) = *ev;
            }
            written += 1;
        }
    }
    written as i32
}

#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_shm_push_command(
    handle: *const ShmBus,
    cmd: *const CommandPacket,
) -> i32 {
    if handle.is_null() || cmd.is_null() {
        return -1;
    }
    let ok = unsafe { &*handle }.push_command(unsafe { *cmd });
    if ok { 0 } else { -2 }
}

/// Look up the receipt of `cmd_id`: 1 = found (written to `out`), 0 = still pending,
/// -1 = null argument, -3 = bus stalled (daemon crashed mid-update).
#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_shm_find_receipt(
    handle: *const ShmBus,
    cmd_id: u64,
    out: *mut CommandReceipt,
) -> i32 {
    if handle.is_null() || out.is_null() {
        return -1;
    }
    match unsafe { &*handle }.find_receipt(cmd_id) {
        Err(_) => -3,
        Ok(None) => 0,
        Ok(Some(r)) => {
            unsafe {
                *out = r;
            }
            1
        }
    }
}

/// Read stored command flight-recorder traces (ordered newest-first) out of shared memory.
#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_shm_read_traces(
    handle: *const ShmBus,
    out_traces: *mut CommandTrace,
    max_traces: u32,
) -> i32 {
    if handle.is_null() || out_traces.is_null() {
        return -1;
    }
    let snap = unsafe { &*handle }.read_traces();
    let total = (snap.write_seq as usize).min(TRACE_RING_CAPACITY);
    let count = total.min(max_traces as usize);
    for i in 0..count {
        let seq = snap.write_seq.wrapping_sub(1 + i as u64);
        let idx = (seq as usize) % TRACE_RING_CAPACITY;
        unsafe {
            *out_traces.add(i) = snap.traces[idx];
        }
    }
    count as i32
}

/// Read unlabeled 3D foreground clusters discovered by System 2 for open-world VLM tagging.
#[unsafe(no_mangle)]
pub extern "C" fn fulcrum_shm_read_clusters(
    handle: *const ShmBus,
    out_clusters: *mut UnlabeledCluster,
    max_clusters: u32,
) -> i32 {
    if handle.is_null() || out_clusters.is_null() {
        return -1;
    }
    let snap = unsafe { &*handle }.read_clusters();
    let count = (snap.count as usize)
        .min(MAX_CLUSTERS)
        .min(max_clusters as usize);
    unsafe {
        std::ptr::copy_nonoverlapping(snap.clusters.as_ptr(), out_clusters, count);
    }
    count as i32
}
