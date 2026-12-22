//! Cache-line-aligned lock-free SeqLock for wait-free single-writer, multi-reader IPC.
//! Zero syscalls, zero heap allocations, ~40-80 ns snapshot reads across processes.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, Ordering, fence};

#[repr(C, align(64))]
pub struct SeqLock<T: Copy> {
    seq: AtomicU64,
    value: UnsafeCell<T>,
}

unsafe impl<T: Copy + Send> Send for SeqLock<T> {}
unsafe impl<T: Copy + Send> Sync for SeqLock<T> {}

impl<T: Copy> SeqLock<T> {
    /// Wait-free single-writer publication into shared memory.
    #[inline]
    pub fn write(&self, next: &T) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        unsafe {
            std::ptr::write_volatile(self.value.get(), *next);
        }
        fence(Ordering::Release);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    /// Lock-free multi-reader consistent snapshot read.
    #[inline]
    pub fn read(&self) -> T {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let val = unsafe { std::ptr::read_volatile(self.value.get()) };
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Acquire);
            if s1 == s2 {
                return val;
            }
            std::hint::spin_loop();
        }
    }

    /// Like `read`, but gives up after `timeout` if no consistent snapshot appears (a writer
    /// that died mid-update leaves the sequence odd forever). Polling clients use this so a
    /// crashed daemon surfaces as an error instead of a hang.
    pub fn try_read(&self, timeout: std::time::Duration) -> Option<T> {
        let start = std::time::Instant::now();
        let mut spins = 0u32;
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 == 0 {
                let val = unsafe { std::ptr::read_volatile(self.value.get()) };
                fence(Ordering::Acquire);
                if self.seq.load(Ordering::Acquire) == s1 {
                    return Some(val);
                }
            }
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(1024) && start.elapsed() >= timeout {
                return None;
            }
            std::hint::spin_loop();
        }
    }

    #[inline]
    pub fn sequence(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_read_reports_a_writer_that_died_mid_update() {
        let lock = SeqLock {
            seq: AtomicU64::new(0),
            value: UnsafeCell::new(7u64),
        };
        lock.write(&9);
        assert_eq!(lock.try_read(std::time::Duration::from_millis(5)), Some(9));
        lock.seq.store(3, Ordering::Release); // odd: write started, never finished
        let t = std::time::Instant::now();
        assert_eq!(lock.try_read(std::time::Duration::from_millis(20)), None);
        assert!(t.elapsed() < std::time::Duration::from_secs(1));
    }
}
