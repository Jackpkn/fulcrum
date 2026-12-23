//! Fit a held payload's footprint into a measured opening: turn it only when it does not fit as held.

use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_PI_2, PI};

const EASY_PLAY_M: f64 = 0.010; // with this much room on each side the payload needs no aligning
const MEASURE_ERROR_M: f64 = 0.005; // an aligned payload may read this much too large for its slot

/// Free rectangle between the walls of a receptacle or one of its compartments.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
pub struct Opening {
    pub center_xy: [f64; 2],
    pub half_extents_xy: [f64; 2],
    pub yaw_rad: f64,
}

/// A rectangular payload footprint; `yaw_rad` is the world direction of its first half extent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Footprint {
    pub half_extents_xy: [f64; 2],
    pub yaw_rad: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fit {
    pub xy: [f64; 2],
    /// Turn from the held yaw, at most a quarter turn (`0` when the payload already fits as held).
    pub turn_rad: f64,
    /// World direction with the least play, along which a blocked payload is most likely off.
    pub tight_axis: [f64; 2],
}

impl Opening {
    /// Room left on each side, in the opening's frame, for `foot` turned by `turn`.
    fn play(&self, foot: Footprint, turn: f64) -> [f64; 2] {
        let (s, c) = (foot.yaw_rad + turn - self.yaw_rad).sin_cos();
        let [a, b] = foot.half_extents_xy;
        [
            self.half_extents_xy[0] - (c.abs() * a + s.abs() * b),
            self.half_extents_xy[1] - (s.abs() * a + c.abs() * b),
        ]
    }

    fn tight_axis(&self, play: [f64; 2]) -> [f64; 2] {
        let (s, c) = self.yaw_rad.sin_cos();
        if play[0] <= play[1] { [c, s] } else { [-s, c] }
    }

    /// The point nearest to `want` where a footprint with this much play stays between the walls.
    fn clamp(&self, want: [f64; 2], play: [f64; 2]) -> [f64; 2] {
        let (s, c) = self.yaw_rad.sin_cos();
        let d = [want[0] - self.center_xy[0], want[1] - self.center_xy[1]];
        let room = play.map(|p| (p - EASY_PLAY_M).max(0.0)); // centered when the fit is tight
        let u = (d[0] * c + d[1] * s).clamp(-room[0], room[0]);
        let v = (-d[0] * s + d[1] * c).clamp(-room[1], room[1]);
        [
            self.center_xy[0] + u * c - v * s,
            self.center_xy[1] + u * s + v * c,
        ]
    }

    /// Smallest change that puts `foot` between the walls; `None` when no orientation fits.
    pub fn fit(&self, foot: Footprint, want: [f64; 2]) -> Option<Fit> {
        let fits = |turn: f64, least: f64| {
            let play = self.play(foot, turn);
            (play[0].min(play[1]) >= least).then_some(play)
        };
        if let Some(play) = fits(0.0, EASY_PLAY_M) {
            return Some(Fit {
                xy: self.clamp(want, play),
                turn_rad: 0.0,
                tight_axis: self.tight_axis(play),
            });
        }
        let align = self.yaw_rad - foot.yaw_rad;
        [align, align + FRAC_PI_2]
            .into_iter()
            .filter_map(|turn| fits(turn, -MEASURE_ERROR_M).map(|play| (turn, play)))
            .max_by(|a, b| a.1[0].min(a.1[1]).total_cmp(&b.1[0].min(b.1[1])))
            .map(|(turn, play)| Fit {
                xy: self.clamp(want, play),
                // A half turn leaves the footprint unchanged, so the short way round is always enough.
                turn_rad: (turn + FRAC_PI_2).rem_euclid(PI) - FRAC_PI_2,
                tight_axis: self.tight_axis(play),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SLOT: Opening = Opening {
        center_xy: [0.1, 0.2],
        half_extents_xy: [0.028, 0.062],
        yaw_rad: 0.0,
    };

    fn book(yaw_rad: f64) -> Footprint {
        Footprint {
            half_extents_xy: [0.057, 0.018],
            yaw_rad,
        }
    }

    #[test]
    fn a_long_payload_is_turned_along_a_narrow_slot() {
        for yaw in [0.0, 0.5, -1.0, 2.8] {
            let f = SLOT.fit(book(yaw), [0.09, 0.21]).unwrap();
            assert!(
                (yaw + f.turn_rad).cos().abs() < 1e-9,
                "long side not along the slot"
            );
            assert!(
                f.tight_axis[0].abs() < 1e-9,
                "the book's ends have the least play"
            );
            assert!(f.turn_rad.abs() <= FRAC_PI_2 + 1e-9, "the long way round");
            assert!((f.xy[0] - 0.1).abs() < 1e-9 && (f.xy[1] - 0.2).abs() < 1e-9);
        }
    }

    #[test]
    fn a_payload_that_fits_as_held_is_left_alone() {
        let wide = Opening {
            half_extents_xy: [0.1, 0.1],
            ..SLOT
        };
        let f = wide.fit(book(0.7), [0.11, 0.19]).unwrap();
        assert_eq!(f.turn_rad, 0.0);
        assert!((f.xy[0] - 0.11).abs() < 1e-12 && (f.xy[1] - 0.19).abs() < 1e-12);
    }

    #[test]
    fn a_target_beside_the_wall_moves_only_as_far_as_needed() {
        let wide = Opening {
            half_extents_xy: [0.1, 0.1],
            ..SLOT
        };
        let f = wide.fit(book(0.0), [0.19, 0.2]).unwrap();
        assert!((f.xy[0] - (0.1 + 0.043 - EASY_PLAY_M)).abs() < 1e-9);
        assert!((f.xy[1] - 0.2).abs() < 1e-9);
    }

    #[test]
    fn a_tight_fit_is_aligned_even_when_it_would_just_go_in_or_reads_slightly_small() {
        let square = |h| Opening {
            half_extents_xy: [h, h],
            ..SLOT
        };
        for h in [0.062, 0.054] {
            let f = square(h).fit(book(0.2), [0.12, 0.2]).unwrap();
            let off = (0.2 + f.turn_rad).rem_euclid(FRAC_PI_2);
            assert!(off.min(FRAC_PI_2 - off) < 1e-9);
        }
    }

    #[test]
    fn too_large_a_payload_has_no_fit() {
        let big = Footprint {
            half_extents_xy: [0.07, 0.03],
            yaw_rad: 0.0,
        };
        assert!(SLOT.fit(big, SLOT.center_xy).is_none());
    }
}
