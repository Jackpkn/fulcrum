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
pub const SHM_VERSION: u32 = 3;
pub const CMD_RING_CAP: usize = 32;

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
    pub receipts: SpscRing<CommandReceipt, CMD_RING_CAP>,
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

    #[inline]
    pub fn push_command(&self, cmd: CommandPacket) -> bool {
        self.layout().commands.try_push(cmd)
    }

    #[inline]
    pub fn pop_command(&self) -> Option<CommandPacket> {
        self.layout().commands.try_pop()
    }

    #[inline]
    pub fn push_receipt(&self, receipt: CommandReceipt) -> bool {
        self.layout().receipts.try_push(receipt)
    }

    #[inline]
    pub fn pop_receipt(&self) -> Option<CommandReceipt> {
        self.layout().receipts.try_pop()
    }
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
