//! What the arm has learned about its own motors.
//!
//! A real joint delivers a little more or less torque than asked and loses some to dry friction. The momentum
//! observer sees both as an outside force, so an arm that does not know its motors stops short of its goal and feels
//! touches that are not there. While the arm moves freely nothing else can explain the difference: it is used to
//! learn, per joint, a scale error and a friction, which are then made up for. Nothing here is trained beforehand;
//! the belief starts at "perfect motors" and is limited to what a sound joint can show.

/// Largest believed errors: share of the torque, and friction (N m).
const MOST_SCALE: f64 = 0.08;
const MOST_FRICTION_NM: f64 = 1.5;
/// Expected errors before anything was measured, and the noise of one control step's measurement (N m).
/// The steps follow each other closely, so one of them counts for little.
const USUAL_SCALE: f64 = 0.04;
const USUAL_FRICTION_NM: f64 = 0.4;
const STEP_NOISE_NM: f64 = 1.5;
/// Friction fades out below this speed (rad/s), so that a resting joint does not chatter.
const SLOW_RAD_S: f64 = 0.03;
/// A larger difference than this is a touch or a push, not the motor.
const TOUCH_NM: f64 = 1.5;

#[derive(Clone, Copy, Debug)]
struct Joint {
    /// Normal equations of the least-squares fit: [scale^2, scale*friction, friction^2] and the right side.
    a: [f64; 3],
    b: [f64; 2],
    scale: f64,
    friction_nm: f64,
}

impl Default for Joint {
    fn default() -> Self {
        Self {
            a: [USUAL_SCALE.powi(-2), 0.0, USUAL_FRICTION_NM.powi(-2)],
            b: [0.0; 2],
            scale: 0.0,
            friction_nm: 0.0,
        }
    }
}

fn direction(qdot: f64) -> f64 {
    (qdot / SLOW_RAD_S).tanh()
}

impl Joint {
    /// Torque that reaches the link when `sent` is asked for.
    fn delivered(&self, sent: f64, qdot: f64) -> f64 {
        (1.0 + self.scale) * sent - self.friction_nm * direction(qdot)
    }

    fn learn(self, sent: f64, qdot: f64, missing: f64) -> Self {
        let weight = STEP_NOISE_NM.powi(-2);
        let x = [sent, -direction(qdot)];
        let a = [
            self.a[0] + weight * x[0] * x[0],
            self.a[1] + weight * x[0] * x[1],
            self.a[2] + weight * x[1] * x[1],
        ];
        let b = [0, 1].map(|i| self.b[i] + weight * x[i] * missing);
        let det = a[0] * a[2] - a[1] * a[1];
        Self {
            a,
            b,
            scale: ((a[2] * b[0] - a[1] * b[1]) / det).clamp(-MOST_SCALE, MOST_SCALE),
            friction_nm: ((a[0] * b[1] - a[1] * b[0]) / det).clamp(0.0, MOST_FRICTION_NM),
        }
    }
}

#[derive(Clone, Debug)]
pub struct MotorBelief {
    joints: Vec<Joint>,
}

impl MotorBelief {
    pub fn new(dof: usize) -> Self {
        Self {
            joints: vec![Joint::default(); dof],
        }
    }

    /// What to ask of the motors so that `wanted` arrives.
    pub fn command(&self, wanted: &[f64], qdot: &[f64], limits: &[f64]) -> Vec<f64> {
        (0..wanted.len())
            .map(|i| {
                let j = &self.joints[i];
                let sent = (wanted[i] + j.friction_nm * direction(qdot[i])) / (1.0 + j.scale);
                sent.clamp(-limits[i], limits[i])
            })
            .collect()
    }

    /// Learn from one step of free motion: `unexplained` is the torque the observer cannot account for after
    /// `sent` was asked for and `wanted` expected.
    pub fn learn(&mut self, sent: &[f64], wanted: &[f64], qdot: &[f64], unexplained: &[f64]) {
        let is_motor = |i: usize| {
            let expected = self.joints[i].delivered(sent[i], qdot[i]) - wanted[i];
            (unexplained[i] - expected).abs() < TOUCH_NM + MOST_SCALE * sent[i].abs()
        };
        if !(0..self.joints.len()).all(is_motor) {
            return;
        }
        for (i, j) in self.joints.iter_mut().enumerate() {
            let missing = wanted[i] + unexplained[i] - sent[i];
            *j = j.learn(sent[i], qdot[i], missing);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A joint with 4 % too little torque and 0.6 N m of dry friction.
    fn real(sent: f64, qdot: f64) -> f64 {
        0.96 * sent - 0.6 * (qdot / 0.02).tanh()
    }

    fn motion(t: usize) -> (f64, f64) {
        let s = t as f64 * 1e-3;
        (25.0 + 5.0 * s.sin(), 0.5 * (3.0 * s).sin())
    }

    fn after_moving(ticks: usize, outside: f64) -> MotorBelief {
        let mut m = MotorBelief::new(1);
        for t in 0..ticks {
            let (wanted, qdot) = motion(t);
            let sent = m.command(&[wanted], &[qdot], &[87.0])[0];
            let unexplained = real(sent, qdot) - wanted + outside;
            m.learn(&[sent], &[wanted], &[qdot], &[unexplained]);
        }
        m
    }

    #[test]
    fn unknown_motors_are_asked_for_what_is_wanted() {
        let m = MotorBelief::new(2);
        assert_eq!(
            m.command(&[3.0, -4.0], &[0.1, 0.0], &[87.0; 2]),
            [3.0, -4.0]
        );
    }

    #[test]
    fn two_seconds_of_free_motion_teach_the_motor() {
        let m = after_moving(2000, 0.0);
        for (wanted, qdot) in [(28.0, 0.4), (22.0, -0.4), (25.0, 0.0)] {
            let got = real(m.command(&[wanted], &[qdot], &[87.0])[0], qdot);
            assert!((got - wanted).abs() < 0.12, "{wanted}: {got}");
        }
    }

    #[test]
    fn a_hard_touch_teaches_nothing() {
        let m = after_moving(2000, 9.0);
        assert_eq!(m.command(&[20.0], &[0.0], &[87.0]), [20.0]);
    }

    #[test]
    fn the_command_keeps_the_torque_limit() {
        let m = after_moving(2000, 0.0);
        assert_eq!(m.command(&[86.9], &[0.5], &[87.0]), [87.0]);
    }
}
