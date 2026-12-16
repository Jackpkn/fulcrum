//! Bounded, simulation-only contact policies. Inputs are sampled at 200 Hz.
use crate::scene_cache::fulcrum_pinch_scale;
use serde::{Deserialize, Serialize};
const DT: f64 = 0.005;
#[derive(Deserialize, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    Egg,
    Bottle,
    Cloth,
}
#[derive(Deserialize)]
pub struct Plan {
    pub task: Task,
    pub travel: f64,
    pub effort: f64,
}
#[derive(Default, Deserialize)]
pub struct Feedback {
    pub loads: [f64; 2],
    pub height: f64,
    pub angle: f64,
    pub torque: f64,
    pub speed: f64,
    pub edge: [f64; 2],
    pub skew: f64,
    pub load_z: f64,
}
#[derive(Default, Serialize, Clone, Copy)]
pub struct Command {
    pub jaws: f64,
    pub lift: f64,
    pub yaw: f64,
    pub edge: [f64; 2],
    pub release: bool,
    pub phase: &'static str,
    pub done: bool,
    pub mass_g: f64,
}
pub struct Controller {
    plan: Plan,
    cmd: Command,
    ticks: u32,
    stable: u32,
    progress: f64,
    age: u32,
}
impl Controller {
    pub fn new(plan: Plan) -> Result<Self, &'static str> {
        let ranges = match plan.task {
            Task::Egg => (0.05..=0.14, 0.35..=1.2),
            Task::Bottle => (6.28..=6.6, 0.6..=1.8),
            Task::Cloth => (0.08..=0.17, 0.12..=0.35),
        };
        if !ranges.0.contains(&plan.travel) || !ranges.1.contains(&plan.effort) {
            return Err("plan outside simulated envelope");
        }
        Ok(Self {
            plan,
            cmd: Command {
                phase: "approach",
                edge: [-0.168, 0.004],
                ..Default::default()
            },
            ticks: 0,
            stable: 0,
            progress: 0.,
            age: 0,
        })
    }
    fn enter(&mut self, phase: &'static str) {
        self.cmd.phase = phase;
        self.age = 0;
        self.stable = 0
    }
    fn finish(&mut self, phase: &'static str) {
        self.enter(phase);
        self.cmd.done = true
    }
    pub fn tick(&mut self, f: &Feedback) -> Command {
        if self.cmd.done {
            return self.cmd;
        }
        self.ticks += 1;
        self.age += 1;
        if self.ticks > 1600 {
            self.finish("timeout")
        } else if [
            f.height, f.angle, f.torque, f.speed, f.skew, f.load_z, f.edge[0], f.edge[1],
        ]
        .iter()
        .any(|x| !x.is_finite())
            || f.loads.iter().any(|x| !x.is_finite() || *x < 0.)
        {
            self.finish("invalid sensor")
        } else if matches!(self.plan.task, Task::Cloth) {
            self.fold(f)
        } else {
            self.pinch(f)
        }
        self.cmd
    }
    fn fold(&mut self, f: &Feedback) {
        if self.cmd.release {
            if self.age >= 110 {
                self.finish("settled")
            }
            return;
        }
        if f.skew > 0.018 {
            self.finish("uneven clips");
            return;
        }
        if (self.cmd.edge[0] - f.edge[0]).hypot(self.cmd.edge[1] - f.edge[1]) > 0.012 {
            return;
        }
        if self.progress >= 1. {
            self.cmd.release = true;
            self.enter("release");
            return;
        }
        if self.age == 1 && self.cmd.phase == "approach" {
            self.enter("fold")
        }
        self.progress = (self.progress + self.plan.effort * DT / 0.52).min(1.);
        let theta = self.progress * std::f64::consts::PI;
        self.cmd.edge = [
            -0.168 * theta.cos(),
            0.004 + 0.006 * self.progress + self.plan.travel * theta.sin(),
        ];
    }
    fn pinch(&mut self, f: &Feedback) {
        let egg = matches!(self.plan.task, Task::Egg);
        let [a, b] = f.loads;
        let scale = fulcrum_pinch_scale(a, b, if egg { 1.6 } else { 2.6 }, f.speed, 0.25);
        if scale < 0. {
            self.finish("limit");
            return;
        }
        if self.cmd.phase == "release" {
            self.cmd.jaws = (self.cmd.jaws - 0.00045).max(0.0);
            if self.age >= 110 {
                self.finish("released")
            }
            return;
        }
        let target = self.plan.effort;
        let error = target - (a + b) * 0.5;
        self.cmd.jaws =
            (self.cmd.jaws + (error * 0.00055).clamp(-0.0002, 0.0002 * scale)).clamp(0., 0.029);
        if self.cmd.phase == "approach" {
            if a.min(b) > target * 0.7 {
                self.stable += 1
            } else {
                self.stable = 0
            }
            if self.stable >= 20 {
                self.enter(if egg { "lift" } else { "turn" })
            }
            return;
        }
        if a.min(b) < target * 0.35 {
            self.stable += 1;
            if self.stable > 30 {
                self.finish("lost grip")
            }
            return;
        }
        self.stable = 0;
        match self.plan.task {
            Task::Egg => self.lift(f, scale),
            Task::Bottle => self.turn(f),
            Task::Cloth => unreachable!("fold does not use jaws"),
        }
    }
    fn lift(&mut self, f: &Feedback, scale: f64) {
        let lag = self.cmd.lift - f.height;
        if lag > 0.008 {
            self.finish("slipped");
            return;
        }
        if self.cmd.phase == "hold" {
            self.cmd.mass_g += 0.08 * (f.load_z * 1000. / 9.81 - self.cmd.mass_g);
            if self.age >= 160 {
                self.finish("held")
            }
        } else {
            self.cmd.lift = (self.cmd.lift + 0.00045 * scale).min(self.plan.travel);
            if self.cmd.lift >= self.plan.travel {
                self.enter("hold")
            }
        }
    }
    fn turn(&mut self, f: &Feedback) {
        if f.torque.abs() > 0.051 {
            self.finish("excess torque");
            return;
        }
        if f.angle > 6.25 && f.torque.abs() > 0.012 {
            self.enter("release");
            return;
        }
        if -self.cmd.yaw - f.angle > 0.14 {
            self.finish("rotation slip");
            return;
        }
        self.cmd.yaw =
            (self.cmd.yaw - DT * if f.angle > 6.0 { 0.65 } else { 2.5 }).max(-self.plan.travel);
        self.cmd.lift = -0.00159 * f.angle;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn jam_never_releases() {
        let mut c = Controller::new(Plan {
            task: Task::Bottle,
            travel: 6.35,
            effort: 1.2,
        })
        .unwrap();
        let mut sample = Feedback {
            loads: [1.2; 2],
            ..Default::default()
        };
        for _ in 0..20 {
            c.tick(&sample);
        }
        sample.torque = 0.055;
        assert_eq!(c.tick(&sample).phase, "excess torque");
    }
    #[test]
    fn clips_wait_for_motion_and_abort_skew() {
        let mut c = Controller::new(Plan {
            task: Task::Cloth,
            travel: 0.14,
            effort: 0.2,
        })
        .unwrap();
        let f = Feedback::default();
        assert_eq!(c.tick(&f).edge, [-0.168, 0.004]);
        assert_eq!(c.tick(&Feedback { skew: 0.02, ..f }).phase, "uneven clips");
    }
    fn egg() -> Controller {
        Controller::new(Plan {
            task: Task::Egg,
            travel: 0.1,
            effort: 0.7,
        })
        .unwrap()
    }
    #[test]
    fn no_blind_lift() {
        let mut c = egg();
        for _ in 0..1601 {
            assert_eq!(c.tick(&Feedback::default()).lift, 0.)
        }
        assert_eq!(c.cmd.phase, "timeout")
    }
    #[test]
    fn stop_latches() {
        let mut c = egg();
        c.tick(&Feedback {
            loads: [1.7, 0.],
            ..Default::default()
        });
        assert_eq!(c.tick(&Feedback::default()).phase, "limit")
    }
    #[test]
    fn reject_invalid() {
        assert!(
            Controller::new(Plan {
                task: Task::Cloth,
                travel: f64::NAN,
                effort: 0.2
            })
            .is_err()
        )
    }
    #[test]
    fn slip_stops() {
        let mut c = egg();
        for _ in 0..150 {
            c.tick(&Feedback {
                loads: [0.7; 2],
                ..Default::default()
            });
        }
        assert_eq!(c.cmd.phase, "slipped")
    }
}
