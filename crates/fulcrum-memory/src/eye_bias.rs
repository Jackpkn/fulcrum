//! How far the cameras are off, learned from what the hand touches.
//!
//! A camera a few millimetres or a fraction of a degree from where it is believed to be sees everything shifted by
//! about the same amount, however many pictures are taken. The hand knows better: pads that close on a thing bring
//! it to their middle, but leave it where it is along their faces. The thing is then off in the hand by the part of
//! the shift along the faces, and that part turns with the hand. Where the thing is seen after it was let go, or
//! where an opening was found by feel, is therefore a measurement of the shift. Every one narrows the belief.

use fulcrum_types::ObjectKey;

type V2 = [f64; 2];
type M2 = [[f64; 2]; 2];

/// Usual shift of a camera set up by hand, and the error of one measurement by touch (m).
const USUAL_M: f64 = 0.004;
const TOUCH_M: f64 = 0.002;
/// A larger difference than this was not the camera: the thing slid, rolled or was moved (m).
const MOST_M: f64 = 0.020;

/// How a thing was gripped: direction along the pads and turn of the hand (rad).
#[derive(Clone, Copy, Debug)]
struct Grip {
    key: ObjectKey,
    along: V2,
    hand_yaw: f64,
}

#[derive(Clone, Copy, Debug)]
struct Release {
    key: ObjectKey,
    shows: M2,
    believed: V2,
    at_ns: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct EyeBias {
    mean: V2,
    cov: M2,
    grip: Option<Grip>,
    release: Option<Release>,
}

impl Default for EyeBias {
    fn default() -> Self {
        let v = USUAL_M * USUAL_M;
        Self {
            mean: [0.0; 2],
            cov: [[v, 0.0], [0.0, v]],
            grip: None,
            release: None,
        }
    }
}

fn mul(a: M2, b: M2) -> M2 {
    [0, 1].map(|i| [0, 1].map(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j]))
}

fn apply(a: M2, v: V2) -> V2 {
    [0, 1].map(|i| a[i][0] * v[0] + a[i][1] * v[1])
}

fn transposed(a: M2) -> M2 {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
}

impl EyeBias {
    /// What the cameras see is shifted by this much.
    pub fn shift(&self) -> V2 {
        self.mean
    }

    pub fn gripped(&mut self, key: ObjectKey, along: V2, hand_yaw: f64) {
        let n = along[0].hypot(along[1]).max(1e-9);
        self.release = None;
        self.grip = Some(Grip {
            key,
            along: along.map(|a| a / n),
            hand_yaw,
        });
    }

    /// How a shift shows as the distance between a held thing's seen and believed place, the hand turned to `yaw`.
    fn shows(&self, key: ObjectKey, yaw: f64) -> Option<M2> {
        let g = self.grip.filter(|g| g.key == key)?;
        let (s, c) = (yaw - g.hand_yaw).sin_cos();
        let [x, y] = g.along;
        let turned = [c * x - s * y, s * x + c * y];
        Some([
            [1.0 - turned[0] * x, -turned[0] * y],
            [-turned[1] * x, 1.0 - turned[1] * y],
        ])
    }

    /// The thing was let go where it was believed to be at `believed`.
    pub fn released(&mut self, key: ObjectKey, hand_yaw: f64, believed: V2, at_ns: u64) {
        self.release = self.shows(key, hand_yaw).map(|shows| Release {
            key,
            shows,
            believed,
            at_ns,
        });
        self.grip = None;
    }

    /// The thing whose place would be a measurement, and since when it lies there.
    pub fn waits_for(&self) -> Option<(ObjectKey, u64)> {
        self.release.map(|r| (r.key, r.at_ns))
    }

    /// The thing is seen lying still at `seen`. Returns by how much the believed shift changed.
    pub fn seen_after(&mut self, key: ObjectKey, seen: V2, at_ns: u64) -> Option<V2> {
        let r = self.release.filter(|r| r.key == key && at_ns > r.at_ns)?;
        self.release = None;
        self.measure(r.shows, [0, 1].map(|i| seen[i] - r.believed[i]))
    }

    /// The held thing had to go this much further than believed to meet what the cameras showed.
    pub fn felt(&mut self, key: ObjectKey, hand_yaw: f64, further: V2) -> Option<V2> {
        let shows = self.shows(key, hand_yaw)?;
        self.measure(shows, further.map(|v| -v))
    }

    /// Bayesian update with `difference = shows * shift + noise`.
    fn measure(&mut self, shows: M2, difference: V2) -> Option<V2> {
        let size = difference[0].hypot(difference[1]);
        if !size.is_finite() || size > MOST_M {
            return None;
        }
        let ht = transposed(shows);
        let pht = mul(self.cov, ht);
        let mut s = mul(shows, pht);
        for (i, row) in s.iter_mut().enumerate() {
            row[i] += TOUCH_M * TOUCH_M;
        }
        let det = s[0][0] * s[1][1] - s[0][1] * s[1][0];
        let inverse = [
            [s[1][1] / det, -s[0][1] / det],
            [-s[1][0] / det, s[0][0] / det],
        ];
        let gain = mul(pht, inverse);
        // The cameras are already corrected by the mean, so the difference shows only what is still missing.
        let step = apply(gain, difference);
        let kh = mul(gain, shows);
        let left = [0, 1].map(|i| [0, 1].map(|j| f64::from(u8::from(i == j)) - kh[i][j]));
        self.cov = mul(left, self.cov);
        self.mean = [0, 1].map(|i| self.mean[i] + step[i]);
        Some(step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    const SHIFT: V2 = [0.005, -0.003];

    fn key() -> ObjectKey {
        ObjectKey::from_label("thing", 1)
    }

    /// Grip along `along`, turn the hand, let go, look; the cameras are off by `SHIFT`.
    fn carry(b: &mut EyeBias, along: V2, turn: f64) {
        let off = [0, 1].map(|i| SHIFT[i] - b.shift()[i]);
        let part = off[0] * along[0] + off[1] * along[1];
        let (s, c) = turn.sin_cos();
        // The thing is really this far from where the hand believes it.
        let wrong = [
            -(c * along[0] - s * along[1]) * part,
            -(s * along[0] + c * along[1]) * part,
        ];
        b.gripped(key(), along, 0.3);
        b.released(key(), 0.3 + turn, [0.5, 0.1], 5);
        let seen = [0.5 + wrong[0] + off[0], 0.1 + wrong[1] + off[1]];
        b.seen_after(key(), seen, 9);
    }

    fn error(b: &EyeBias) -> f64 {
        (b.shift()[0] - SHIFT[0]).hypot(b.shift()[1] - SHIFT[1])
    }

    #[test]
    fn letting_go_after_half_a_turn_shows_the_whole_shift() {
        let mut b = EyeBias::default();
        carry(&mut b, [1.0, 0.0], PI);
        assert!(error(&b) < 0.0012, "{:?}", b.shift());
        carry(&mut b, [0.0, 1.0], PI);
        assert!(error(&b) < 0.0005, "{:?}", b.shift());
    }

    #[test]
    fn without_a_turn_only_the_part_across_the_pads_shows() {
        let mut b = EyeBias::default();
        carry(&mut b, [1.0, 0.0], 0.0);
        assert!(b.shift()[0].abs() < 1e-9 && (b.shift()[1] - SHIFT[1]).abs() < 0.001);
    }

    #[test]
    fn an_opening_found_by_feel_shows_the_shift() {
        let mut b = EyeBias::default();
        b.gripped(key(), [1.0, 0.0], 0.0);
        // Half a turn: twice the shift along the pads, once across them, in the other direction.
        b.felt(key(), PI, [-2.0 * SHIFT[0], -SHIFT[1]]);
        assert!(error(&b) < 0.0012, "{:?}", b.shift());
    }

    #[test]
    fn a_thing_that_was_moved_teaches_nothing() {
        let mut b = EyeBias::default();
        b.gripped(key(), [1.0, 0.0], 0.0);
        b.released(key(), 1.0, [0.5, 0.1], 5);
        assert!(b.seen_after(key(), [0.55, 0.1], 9).is_none());
        assert_eq!(b.shift(), [0.0; 2]);
        assert!(
            b.felt(ObjectKey::from_label("other", 1), 0.0, [0.001; 2])
                .is_none()
        );
    }
}
