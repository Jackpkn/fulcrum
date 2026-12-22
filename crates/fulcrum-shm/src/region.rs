//! POSIX file-backed / shared-memory (`mmap`) Blackboard mapping across processes.
//!
//! Works uniformly on macOS and Linux (including sandboxed/containerized environments)
//! using a memory-mapped file descriptor (`MAP_SHARED`) with zero daemon processes,
//! zero socket syscalls, and constant ~100 ns latency.

use crate::ring::SpscRing;
use crate::seqlock::SeqLock;
use fulcrum_types::{
    CommandPacket, CommandReceipt, CommandTrace, DELTA_RING_CAPACITY, DeltaEvent, MAX_CLUSTERS,
    MAX_OBJECT_SLOTS, MAX_SKILL_ENTRIES, ObjectSlot, RobotTelemetry, SkillEntry,
    TRACE_RING_CAPACITY, UnlabeledCluster,
};
use std::fs::OpenOptions;
use std::io;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

pub const SHM_MAGIC: u64 = 0x4655_4C43_5255_4D31; // "FULCRUM1"
pub const SHM_VERSION: u32 = 5;
pub const CMD_RING_CAP: usize = 32;
/// Receipts kept readable by command id (non-consuming, so any number of clients can wait).
pub const RECEIPT_HISTORY_CAP: usize = 64;
/// Concurrent per-command cancel requests remembered (older requests are overwritten).
pub const CANCEL_SLOTS: usize = 32;
/// How long a polling client waits for a consistent snapshot before reporting a stalled writer.
pub const STALL_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(100);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ObjectTableSnapshot {
    pub count: u32,
    pub _pad: u32,
    pub slots: [ObjectSlot; MAX_OBJECT_SLOTS],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SkillTableSnapshot {
    pub count: u32,
    pub _pad: u32,
    pub entries: [SkillEntry; MAX_SKILL_ENTRIES],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeltaLogSnapshot {
    pub write_seq: u64,
    pub events: [DeltaEvent; DELTA_RING_CAPACITY],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TraceRingSnapshot {
    pub write_seq: u64,
    pub traces: [CommandTrace; TRACE_RING_CAPACITY],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ReceiptHistorySnapshot {
    pub write_seq: u64,
    pub receipts: [CommandReceipt; RECEIPT_HISTORY_CAP],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ClusterTableSnapshot {
    pub count: u32,
    pub _pad: u32,
    pub clusters: [UnlabeledCluster; MAX_CLUSTERS],
}

/// Exact `#[repr(C, align(64))]` shared-memory layout mapped directly by Rust, C, and Python.
#[repr(C, align(64))]
pub struct BlackboardLayout {
    pub magic: AtomicU64,
    pub version: u32,
    pub layout_bytes: u32,
    pub kernel_heartbeat_ns: AtomicU64,
    pub telemetry: SeqLock<RobotTelemetry>,
    pub objects: SeqLock<ObjectTableSnapshot>,
    pub skills: SeqLock<SkillTableSnapshot>,
    pub deltas: SeqLock<DeltaLogSnapshot>,
    pub traces: SeqLock<TraceRingSnapshot>,
    pub clusters: SeqLock<ClusterTableSnapshot>,
    pub commands: SpscRing<CommandPacket, CMD_RING_CAP>,
    pub receipts: SeqLock<ReceiptHistorySnapshot>,
    /// Global command-id allocator shared by every client process.
    pub next_cmd_id: AtomicU64,
    /// Producer lock (holder pid, `0` = free) making the SPSC command ring safe for multiple
    /// submitting clients; a lock left by a crashed client is reclaimed.
    pub push_lock: AtomicU64,
    /// Command the kernel is executing right now (`0` = idle).
    pub active_cmd_id: AtomicU64,
    /// Every command with an id below this watermark is cancelled (emergency stop).
    pub cancel_below: AtomicU64,
    pub cancel_ids: [AtomicU64; CANCEL_SLOTS],
    pub cancel_seq: AtomicU64,
}

/// Owned memory-mapped handle to a Fulcrum shared-memory Blackboard.
pub struct ShmBus {
    ptr: NonNull<BlackboardLayout>,
    len: usize,
    path: PathBuf,
    unlink_on_drop: bool,
}

unsafe impl Send for ShmBus {}
unsafe impl Sync for ShmBus {}

impl ShmBus {
    /// Create (and zero-initialize) a new shared-memory Blackboard at `path`.
    pub fn create<P: AsRef<Path>>(path: P, unlink_on_drop: bool) -> io::Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        if let Some(parent) = path_buf.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let len = std::mem::size_of::<BlackboardLayout>();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path_buf)?;
        file.set_len(len as u64)?;
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        unsafe {
            std::ptr::write_bytes(raw as *mut u8, 0, len);
            let layout = &*(raw as *const BlackboardLayout);
            (*(raw as *mut BlackboardLayout)).version = SHM_VERSION;
            (*(raw as *mut BlackboardLayout)).layout_bytes = len as u32;
            layout.magic.store(SHM_MAGIC, Ordering::Release);
        }
        let ptr = NonNull::new(raw as *mut BlackboardLayout)
            .ok_or_else(|| io::Error::other("null mmap pointer"))?;
        Ok(Self {
            ptr,
            len,
            path: path_buf,
            unlink_on_drop,
        })
    }

    /// Attach as a client (Agent / MCP / Python) to an existing shared-memory Blackboard.
    pub fn attach<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let expected_len = std::mem::size_of::<BlackboardLayout>();
        let file = OpenOptions::new().read(true).write(true).open(&path_buf)?;
        let meta = file.metadata()?;
        if (meta.len() as usize) < expected_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("shm file too small: {} < {}", meta.len(), expected_len),
            ));
        }
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                expected_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let layout = unsafe { &*(raw as *const BlackboardLayout) };
        if layout.magic.load(Ordering::Acquire) != SHM_MAGIC || layout.version != SHM_VERSION {
            unsafe {
                libc::munmap(raw, expected_len);
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid Fulcrum SHM magic or version",
            ));
        }
        let ptr = NonNull::new(raw as *mut BlackboardLayout)
            .ok_or_else(|| io::Error::other("null mmap pointer"))?;
        Ok(Self {
            ptr,
            len: expected_len,
            path: path_buf,
            unlink_on_drop: false,
        })
    }

    #[inline]
    pub fn layout(&self) -> &BlackboardLayout {
        unsafe { self.ptr.as_ref() }
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn publish_telemetry(&self, telem: &RobotTelemetry) {
        self.layout().telemetry.write(telem);
        self.layout()
            .kernel_heartbeat_ns
            .store(telem.timestamp_ns, Ordering::Release);
    }

    #[inline]
    pub fn read_telemetry(&self) -> RobotTelemetry {
        self.layout().telemetry.read()
    }

    #[inline]
    pub fn publish_objects(&self, snap: &ObjectTableSnapshot) {
        self.layout().objects.write(snap);
    }

    #[inline]
    pub fn read_objects(&self) -> ObjectTableSnapshot {
        self.layout().objects.read()
    }

    #[inline]
    pub fn publish_skills(&self, snap: &SkillTableSnapshot) {
        self.layout().skills.write(snap);
    }

    #[inline]
    pub fn read_skills(&self) -> SkillTableSnapshot {
        self.layout().skills.read()
    }

    #[inline]
    pub fn publish_deltas(&self, snap: &DeltaLogSnapshot) {
        self.layout().deltas.write(snap);
    }

    #[inline]
    pub fn read_deltas(&self) -> DeltaLogSnapshot {
        self.layout().deltas.read()
    }

    #[inline]
    pub fn publish_trace(&self, trace: &CommandTrace) {
        let mut snap = self.layout().traces.read();
        let slot = (snap.write_seq as usize) % TRACE_RING_CAPACITY;
        snap.traces[slot] = *trace;
        snap.write_seq = snap.write_seq.wrapping_add(1);
        self.layout().traces.write(&snap);
    }

    #[inline]
    pub fn read_traces(&self) -> TraceRingSnapshot {
        self.layout().traces.read()
    }

    #[inline]
    pub fn publish_clusters(&self, snap: &ClusterTableSnapshot) {
        self.layout().clusters.write(snap);
    }

    #[inline]
    pub fn read_clusters(&self) -> ClusterTableSnapshot {
        self.layout().clusters.read()
    }

    /// Allocate a command id unique across all client processes attached to this bus.
    #[inline]
    pub fn alloc_cmd_id(&self) -> u64 {
        self.layout().next_cmd_id.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Run `f` holding the cross-process producer lock. Waits up to ~50 ms; a lock whose holder
    /// process no longer exists is reclaimed so one crashed client cannot wedge the bus.
    fn with_push_lock<R>(&self, f: impl FnOnce() -> R) -> Option<R> {
        let lock = &self.layout().push_lock;
        let me = u64::from(std::process::id());
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(50);
        loop {
            match lock.compare_exchange(0, me, Ordering::Acquire, Ordering::Relaxed) {
                Ok(_) => {
                    let out = f();
                    lock.store(0, Ordering::Release);
                    return Some(out);
                }
                Err(holder) if holder != me && !process_alive(holder) => {
                    let _ = lock.compare_exchange(holder, 0, Ordering::AcqRel, Ordering::Relaxed);
                }
                Err(_) if std::time::Instant::now() >= deadline => return None,
                Err(_) => std::thread::yield_now(),
            }
        }
    }

    /// Push a packet whose `cmd_id` the caller already set (single-producer tools and tests).
    pub fn push_command(&self, cmd: CommandPacket) -> bool {
        self.with_push_lock(|| self.layout().commands.try_push(cmd))
            .unwrap_or(false)
    }

    /// Assign a fresh id and enqueue atomically, so ring order always equals id order.
    /// `None` if the ring is full or the bus is contended for too long.
    pub fn submit_command(&self, mut cmd: CommandPacket) -> Option<u64> {
        self.with_push_lock(|| {
            cmd.cmd_id = self.alloc_cmd_id();
            self.layout().commands.try_push(cmd).then_some(cmd.cmd_id)
        })
        .flatten()
    }

    #[inline]
    pub fn pop_command(&self) -> Option<CommandPacket> {
        self.layout().commands.try_pop()
    }

    /// Kernel side: record a finished command's receipt in the readable history.
    pub fn publish_receipt(&self, receipt: CommandReceipt) {
        let mut snap = self.layout().receipts.read();
        let slot = (snap.write_seq as usize) % RECEIPT_HISTORY_CAP;
        snap.receipts[slot] = receipt;
        snap.write_seq = snap.write_seq.wrapping_add(1);
        self.layout().receipts.write(&snap);
    }

    /// Client side: the receipt for `cmd_id` if finished (`Ok(None)` while pending);
    /// `Err` if the writer stalled mid-update (daemon crashed).
    pub fn find_receipt(&self, cmd_id: u64) -> Result<Option<CommandReceipt>, BusStalled> {
        let snap = self
            .layout()
            .receipts
            .try_read(STALL_TIMEOUT)
            .ok_or(BusStalled)?;
        Ok(snap
            .receipts
            .iter()
            .find(|r| r.cmd_id == cmd_id && cmd_id != 0)
            .copied())
    }

    /// Highest command id with a published receipt (commands execute in FIFO order).
    pub fn latest_receipt_id(&self) -> Result<u64, BusStalled> {
        let snap = self
            .layout()
            .receipts
            .try_read(STALL_TIMEOUT)
            .ok_or(BusStalled)?;
        Ok(snap.receipts.iter().map(|r| r.cmd_id).max().unwrap_or(0))
    }

    #[inline]
    pub fn set_active_cmd(&self, cmd_id: u64) {
        self.layout().active_cmd_id.store(cmd_id, Ordering::Release);
    }

    #[inline]
    pub fn active_cmd(&self) -> u64 {
        self.layout().active_cmd_id.load(Ordering::Acquire)
    }

    /// Ask the kernel to stop `cmd_id` (queued or running) at its next control check.
    pub fn request_cancel(&self, cmd_id: u64) {
        let l = self.layout();
        let slot = (l.cancel_seq.fetch_add(1, Ordering::AcqRel) as usize) % CANCEL_SLOTS;
        l.cancel_ids[slot].store(cmd_id, Ordering::Release);
    }

    /// Cancel every command issued before `cmd_id` (emergency stop issues itself, then this).
    pub fn cancel_all_before(&self, cmd_id: u64) {
        self.layout()
            .cancel_below
            .fetch_max(cmd_id, Ordering::AcqRel);
    }

    pub fn is_cancelled(&self, cmd_id: u64) -> bool {
        let l = self.layout();
        cmd_id != 0
            && (cmd_id < l.cancel_below.load(Ordering::Acquire)
                || l.cancel_ids
                    .iter()
                    .any(|c| c.load(Ordering::Acquire) == cmd_id))
    }
}

/// The kernel stopped mid-publication (crashed while writing shared memory).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BusStalled;

impl std::fmt::Display for BusStalled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Fulcrum bus stalled mid-update (daemon crashed?); restart fulcrum_daemon"
        )
    }
}

impl std::error::Error for BusStalled {}

fn process_alive(pid: u64) -> bool {
    let Ok(pid) = libc::pid_t::try_from(pid) else {
        return false;
    };
    // Signal 0 only checks existence; EPERM still means the process exists.
    let alive = unsafe { libc::kill(pid, 0) } == 0;
    alive || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

impl Drop for ShmBus {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr.as_ptr() as *mut libc::c_void, self.len);
        }
        if self.unlink_on_drop {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}
