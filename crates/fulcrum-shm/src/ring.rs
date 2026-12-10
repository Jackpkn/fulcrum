//! Cache-line-aligned lock-free Single-Producer Single-Consumer (SPSC) ring buffer.
//! Used for zero-copy CommandPacket (Agent -> Kernel) and CommandReceipt (Kernel -> Agent).

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, Ordering};

#[repr(C, align(64))]
struct AlignedAtomic(AtomicU64);

#[repr(C, align(64))]
pub struct SpscRing<T: Copy, const N: usize> {
    head: AlignedAtomic,
    tail: AlignedAtomic,
    slots: [UnsafeCell<T>; N],
}

unsafe impl<T: Copy + Send, const N: usize> Send for SpscRing<T, N> {}
unsafe impl<T: Copy + Send, const N: usize> Sync for SpscRing<T, N> {}

impl<T: Copy, const N: usize> SpscRing<T, N> {
    #[inline]
    pub fn try_push(&self, item: T) -> bool {
        debug_assert!(N.is_power_of_two());
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= N as u64 {
            return false;
        }
        let idx = (tail as usize) & (N - 1);
        unsafe {
            std::ptr::write_volatile(self.slots[idx].get(), item);
        }
        self.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        true
    }

    #[inline]
    pub fn try_pop(&self) -> Option<T> {
        debug_assert!(N.is_power_of_two());
        let head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let idx = (head as usize) & (N - 1);
        let item = unsafe { std::ptr::read_volatile(self.slots[idx].get()) };
        self.head.0.store(head.wrapping_add(1), Ordering::Release);
        Some(item)
    }

    #[inline]
    pub fn len(&self) -> usize {
        let tail = self.tail.0.load(Ordering::Acquire);
        let head = self.head.0.load(Ordering::Acquire);
        tail.wrapping_sub(head) as usize
    }
}
