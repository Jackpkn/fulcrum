//! Time-align hand-camera evidence and pad feedback without treating flow as slip.
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Deserialize, Serialize)]
pub struct LocalMotion {
    pub points: usize,
    pub median_px: [f64; 2],
}

#[derive(Default)]
pub struct WristHistory {
    latest: Option<(usize, [Option<LocalMotion>; 2])>,
    weak: [bool; 2],
}

#[derive(Serialize)]
pub struct ContactChange {
    tick: usize,
    frame_tick: usize,
    weak_pads: [bool; 2],
    motion: [Option<LocalMotion>; 2],
}

impl WristHistory {
    /// Pair each change during the test lift with at most one camera period
    /// of history (100 Hz feedback, 20 Hz video). Missing texture stays unknown.
    pub fn observe(
        &mut self,
        tick: usize,
        frame: Option<[Option<LocalMotion>; 2]>,
        proof_lift: bool,
        weak: [bool; 2],
    ) -> Option<ContactChange> {
        if let Some(motion) = frame {
            self.latest = Some((tick, motion));
        }
        if !proof_lift {
            self.weak = [false; 2];
            return None;
        }
        if self.weak == weak {
            return None;
        }
        self.weak = weak;
        let (frame_tick, motion) = self.latest?;
        (tick.checked_sub(frame_tick)? < 5).then_some(ContactChange {
            tick,
            frame_tick,
            weak_pads: weak,
            motion,
        })
    }
}

#[test]
fn drop_stale_motion_and_keep_occlusion_explicit() {
    let mut history = WristHistory::default();
    let motion = LocalMotion {
        points: 7,
        median_px: [0., 1.],
    };
    history.observe(5, Some([Some(motion), None]), false, [false; 2]);
    let e = history.observe(7, None, true, [true, false]).unwrap();
    assert_eq!(e.frame_tick, 5);
    assert!(e.motion[1].is_none());
    assert!(history.observe(8, None, true, [true, false]).is_none());
    assert!(history.observe(10, None, true, [true, true]).is_none());
    let e = history
        .observe(11, Some([None, None]), true, [false, true])
        .unwrap();
    assert!(e.motion[0].is_none());
}
