//! Asymmetric two-finger edge entry for the simulated Panda pads.
use super::*;

const PITCH: f64 = 0.40;
const OPEN: f64 = 0.016;

// Tool origin is at the center of the gap. Each pad extends 8 mm
// outward from its jaw and 9 mm below the origin in tool coordinates.
fn height(gap: f64) -> f64 {
    0.009 * PITCH.cos() + (gap + 0.008) * PITCH.sin()
}

fn orient(home: Rot<f64>, outward: Vector3<f64>) -> Rot<f64> {
    let jaw = home * Vector3::y();
    let side = if jaw.dot(&outward) < 0. { -1. } else { 1. };
    let axis = outward * side;
    let yaw = jaw.cross(&axis).z.atan2(jaw.dot(&axis));
    Rot::from_axis_angle(&Vector3::z_axis(), yaw)
        * home
        * Rot::from_axis_angle(&Vector3::x_axis(), side * PITCH)
}

impl PairServo {
    pub(super) fn enter_edge(&mut self, p: &mut Pair, outward: [Vector3<f64>; 2]) -> ResultT<()> {
        self.gap = [[OPEN; 2]; 2];
        self.hold(20, "set edge span")?;
        for i in 0..2 {
            p[i].rotation = orient(self.home[i].rotation, outward[i]);
            p[i].translation.vector += outward[i] * 0.006;
            p[i].translation.z = 0.065;
        }
        self.go(*p, 0.12, [0.; 2], "align edge")?;
        for arm in p.iter_mut() {
            arm.translation.z = height(OPEN) + 0.001;
        }
        self.go(*p, 0.045, [0.; 2], "seat outer pad")?;
        // Each hand stops advancing independently on sustained pad pressure.
        // Table contact can also produce this signal. Only the lift verifies a grip.
        let mut seated = [false; 2];
        for _ in 0..5 {
            for i in 0..2 {
                if !seated[i] {
                    p[i].translation.vector -= outward[i] * 0.0045;
                    p[i].translation.z = height(OPEN) + 0.0005;
                }
            }
            self.go(*p, 0.024, [0.; 2], "skim hem")?;
            for (i, stop) in seated.iter_mut().enumerate() {
                *stop |= self.obs.contact[i].iter().any(|f| *f > 0.12);
            }
            if seated.iter().all(|s| *s) {
                break;
            }
        }
        // Keep the lower pad near the bench as closing changes its height.
        for gap in [0.012, 0.008, 0.004] {
            self.gap = [[gap; 2]; 2];
            for arm in p.iter_mut() {
                arm.translation.z = height(gap) + 0.0005;
            }
            self.go(*p, 0.030, [0.; 2], "close over hem")?;
        }
        Ok(())
    }
}

#[test]
fn outer_pad_leads_on_both_sides() {
    let home = Rot::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI);
    for out in [Vector3::x(), -Vector3::x(), Vector3::y(), -Vector3::y()] {
        let r = orient(home, out);
        let axis = r * Vector3::y();
        let outer = axis * axis.dot(&out).signum();
        assert!(outer.z < 0. && outer.dot(&out) > 0.9);
        let toe = outer * (OPEN + 0.008) + r * Vector3::z() * 0.009;
        assert!((toe.z + height(OPEN)).abs() < 1e-8);
    }
}
