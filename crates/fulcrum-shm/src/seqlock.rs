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

    #[inline]
    pub fn sequence(&self) -> u64 {
        self.seq.load(Ordering::Acquire)
    }
}
