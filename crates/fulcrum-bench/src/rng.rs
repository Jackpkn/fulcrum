//! Repeatable random numbers. Each purpose gets its own stream, so adding noise never changes a layout.

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64, stream: &str) -> Self {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for b in stream.bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        Self(h)
    }

    pub fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * ((self.bits() >> 11) as f64 / (1u64 << 53) as f64)
    }

    /// Even spread around zero.
    pub fn about(&mut self, half: f64) -> f64 {
        self.range(-half, half)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.bits() % n.max(1) as u64) as usize
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.below(i + 1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stream_repeats_and_differs_from_other_streams_and_seeds() {
        let draw = |s, n| Rng::new(s, n).bits();
        assert_eq!(draw(3, "layout"), draw(3, "layout"));
        assert_ne!(draw(3, "layout"), draw(3, "sensor"));
        assert_ne!(draw(3, "layout"), draw(4, "layout"));
    }

    #[test]
    fn range_stays_inside_and_shuffle_keeps_every_item() {
        let mut r = Rng::new(1, "t");
        assert!((0..1000).all(|_| (2.0..3.0).contains(&r.range(2.0, 3.0))));
        let mut v: Vec<_> = (0..20).collect();
        r.shuffle(&mut v);
        assert_ne!(v, (0..20).collect::<Vec<_>>());
        v.sort_unstable();
        assert_eq!(v, (0..20).collect::<Vec<_>>());
    }
}
