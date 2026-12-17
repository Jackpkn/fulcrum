//! Sensor-only controller for two joint-driven Panda arms in one physics world.
use fulcrum_control::live::wrist::{LocalMotion, WristHistory};
use fulcrum_control::live::{Shape, Sight, Track, landings};
use fulcrum_control::panda_pair::*;
use nalgebra::{Translation3, UnitQuaternion as Rot, Vector3};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::json;
use std::io::{self, BufRead, Write};

mod cap;
mod edge;
mod fabric;
mod intercept;
mod load;

type Point = [f64; 3];
type Arms = [Joints; 2];
#[derive(Deserialize)]
struct Config {
    #[serde(default)]
    pinch_cloth: bool,
    #[serde(default)]
    age_ticks: usize,
    chains: [Chain; 2],
    initial: Sample,
    steps: Vec<Step>,
}
#[derive(Deserialize)]
struct Sample {
    wrist_rgb: Option<[Option<LocalMotion>; 2]>,
    aperture: Option<[f64; 2]>,
    q: Arms,
    contact: [[f64; 2]; 2],
    vac: [f64; 2],
    wrist: [f64; 2],
    axial: [f64; 2],
    err: Option<String>,
    sight: Option<Sight>,
    cloth: Option<Vec<Point>>,
}
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "lowercase")]
enum Step {
    Lift {
        at: [Point; 2],
        depth: f64,
        span: f64,
        rise: f64,
        force: f64,
    },
    Close {
        at: Point,
        to: Point,
        span: f64,
        body_span: f64,
        depth: f64,
        turn: f64,
    },
    Fold {
        at: [Point; 2],
        to: [Point; 2],
        smooth: bool,
    },
}
fn read<T: DeserializeOwned>() -> ResultT<T> {
    let mut l = String::new();
    io::stdin().lock().read_line(&mut l).map_err(|_| "pipe")?;
    serde_json::from_str(&l).map_err(|_| "bad response")
}
fn ask<T: DeserializeOwned>(x: serde_json::Value) -> ResultT<T> {
    println!("{x}");
    io::stdout().flush().map_err(|_| "pipe")?;
    read()
}
fn place(p: &mut Pose, xyz: Point) {
    p.translation = Translation3::from(xyz);
}
struct PairServo {
    pinch_cloth: bool,
    robot: Robot,
    home: Pair,
    obs: Sample,
    q: Arms,
    gap: [[f64; 2]; 2],
    suction: [bool; 2],
    force: [f64; 2],
    retry: usize,
    track: Track,
    wrist_history: WristHistory,
    coverage: fulcrum_control::live::Coverage,
    ticks: usize,
    has_camera: bool,
}
fn pinch_confirmed(width: Option<[f64; 2]>, pad: [[f64; 2]; 2]) -> bool {
    width.is_some_and(|w| w.iter().all(|v| *v > 0.002 && *v < 0.035))
        && pad.iter().flatten().all(|f| *f > 0.07 && *f < 3.2)
}
impl PairServo {
    fn tick(&mut self, label: &str) -> ResultT<()> {
        let s: Sample = ask(json!({"phase":label,"q":self.q,"gap":self.gap,"vac":self.suction}))?;
        if s.err.is_some() {
            return Err("physical stop");
        }
        if !s
            .q
            .iter()
            .flatten()
            .chain(s.contact.iter().flatten())
            .chain(&s.wrist)
            .chain(&s.axial)
            .chain(&s.vac)
            .all(|v| v.is_finite())
        {
            return Err("invalid feedback");
        }
        if matches!(label, "seat outer pad" | "skim hem" | "close over hem")
            && s.contact.iter().flatten().any(|v| v.abs() > 2.0)
        {
            return Err("edge load limit");
        }
        self.ticks += 1;
        if let Some(event) = self.wrist_history.observe(
            self.ticks,
            s.wrist_rgb,
            label == "test corner lift",
            s.contact.map(|pads| pads.iter().any(|f| *f < 0.07)),
        ) {
            let _: bool = ask(json!({"metrics":{"wrist_contact_change":event}}))?;
        }
        if let Some(v) = &s.sight {
            self.track.update(v);
        }
        if let Some(points) = &s.cloth {
            if !self.coverage.update(points) {
                return Err("fabric view lost");
            }
            let _: bool = ask(
                json!({"metrics":{"tick":self.ticks,"visible_centroid":self.coverage.latest}}),
            )?;
        }
        self.obs = s;
        for i in 0..2 {
            for j in 0..2 {
                let f = self.obs.contact[i][j];
                if f > 3.2 {
                    return Err("finger overload");
                }
                if self.force[i] > 0. {
                    self.gap[i][j] = (self.gap[i][j]
                        + if self.has_camera && f < 0.01 && label == "force regulated pinch" {
                            -0.00038
                        } else {
                            ((f - self.force[i]) * 0.00029).clamp(-0.00015, 0.0002)
                        })
                    .clamp(if self.pinch_cloth { 0.0005 } else { 0.002 }, 0.04)
                }
            }
        }
        Ok(())
    }
    fn hold(&mut self, n: usize, label: &str) -> ResultT<()> {
        for _ in 0..n {
            self.tick(label)?
        }
        Ok(())
    }
    fn go(&mut self, p: Pair, speed: f64, arc: [f64; 2], label: &str) -> ResultT<()> {
        self.go_observed(p, speed, arc, label, None)
    }
    fn go_observed(
        &mut self,
        p: Pair,
        speed: f64,
        arc: [f64; 2],
        label: &str,
        targets: Option<[Point; 2]>,
    ) -> ResultT<()> {
        let timer = std::time::Instant::now();
        let path = self.robot.trajectory(self.q, p, arc, speed)?;
        let clear: bool = ask(
            json!({"check":path,"gap":self.gap,"phase":label,"plan_us":timer.elapsed().as_micros()}),
        )?;
        if !clear {
            return Err("collision forecast");
        }
        let mut dry = [0; 2];
        for q in path {
            if let Some(at) = &targets {
                if !self.track.confirms(at, self.ticks as f64 / 100.) {
                    return Err("intercept target unconfirmed");
                }
            }
            self.q = q;
            self.tick(label)?;
            for i in 0..2 {
                if self.suction[i] && self.obs.vac[i] < 0.02
                    || self.force[i] > 0. && self.obs.contact[i].iter().any(|&v| v < 0.07)
                {
                    dry[i] += 1
                } else {
                    dry[i] = 0
                }
                if dry[i] > 4 {
                    return Err(if self.suction[i] || self.pinch_cloth {
                        "fabric contact lost"
                    } else {
                        "grip lost"
                    });
                }
            }
        }
        self.hold(21, "settle")?;
        let actual = self.robot.fk(&self.obs.q);
        for i in 0..2 {
            if (actual[i].translation.vector - p[i].translation.vector).norm() > 0.004 {
                return Err("tracking error");
            }
        }
        Ok(())
    }
    fn pinch(&mut self, which: [bool; 2], target: f64) -> ResultT<()> {
        if !(0.1..=2.0).contains(&target) {
            return Err("invalid load");
        }
        for i in 0..2 {
            if which[i] {
                self.force[i] = target
            }
        }
        let mut stable = 0;
        for _ in 0..205 {
            self.tick("force regulated pinch")?;
            if (0..2).all(|i| !which[i] || load::balanced(self.obs.contact[i], target)) {
                stable += 1
            } else {
                stable = 0
            }
            if stable >= 9 {
                return Ok(());
            }
        }
        Err("grip unconfirmed")
    }
}
fn main() -> ResultT<()> {
    let cfg: Config = read()?;
    let robot = Robot { chains: cfg.chains };
    let q = cfg.initial.q;
    let home = robot.fk(&q);
    let mut track = Track::default();
    if let Some(v) = &cfg.initial.sight {
        track.update(v);
    }
    let mut r = PairServo {
        pinch_cloth: cfg.pinch_cloth,
        coverage: Default::default(),
        track,
        wrist_history: WristHistory::default(),
        ticks: 0,
        has_camera: cfg.initial.sight.is_some(),
        robot,
        home,
        obs: cfg.initial,
        q,
        gap: [[0.036; 2]; 2],
        suction: [false; 2],
        force: [0.; 2],
        retry: 0,
    };
    if cfg.age_ticks > 0 {
        if cfg.age_ticks > 3000 || !r.has_camera {
            return Err("invalid camera delay");
        }
        // Replay measured scan-to-assignment time with physical motion and
        // camera updates. Only the neutral pose is commanded before assignment.
        if let Err(reason) = r.hold(cfg.age_ticks, "awaiting assignment") {
            println!("{}", json!({"status":reason,"stages":0}));
            return Ok(());
        }
        if !r.track.ready(r.ticks as f64 / 100.) {
            println!("{}", json!({"status":"expired observation","stages":0}));
            return Ok(());
        }
    }
    let mut completed = 0;
    for step in cfg.steps {
        let res = match step {
            Step::Lift {
                at,
                depth,
                span,
                rise,
                force,
            } => r.lift(at, depth, span, rise, force),
            Step::Close {
                at,
                to,
                span,
                body_span,
                depth,
                turn,
            } => r.cap(at, to, span, body_span, depth, turn),
            Step::Fold { at, to, smooth } => {
                r.gap = [[0.004; 2]; 2];
                if r.pinch_cloth {
                    r.open_fingers();
                }
                let first = r.fold(at, to, smooth, false);
                if matches!(first, Err("fabric contact lost" | "fabric not acquired")) {
                    r.suction = [false; 2];
                    // With material around the pads, a full-open step can overload
                    // the remaining grip. Ease both hands before any retreat.
                    let release = if r.pinch_cloth {
                        r.release_corner()
                    } else {
                        Ok(())
                    };
                    if let Err(reason) = release.and_then(|_| r.hold(20, "drop detection")) {
                        println!("{}", json!({"status":reason,"stages":completed}));
                        return Ok(());
                    }
                    let mut clear = r.robot.fk(&r.q);
                    for arm in &mut clear {
                        arm.translation.z = arm.translation.z.max(0.12);
                    }
                    r.go(clear, 0.18, [0.; 2], "release and clear")
                        .and_then(|_| r.go(r.home, 0.32, [0.; 2], "look again"))
                        .and_then(|_| r.fold(at, to, smooth, true))
                } else {
                    first
                }
            }
        };
        if let Err(reason) = res {
            println!("{}", json!({"status":reason,"stages":completed}));
            return Ok(());
        }
        completed += 1;
    }
    println!(
        "{}",
        json!({"status":"sequence complete","stages":completed})
    );
    Ok(())
}

#[test]
fn cloth_requires_two_pad_contacts_and_material_between_each_pair() {
    let mut pads = [[0.5; 2]; 2];
    assert!(pinch_confirmed(Some([0.006, 0.009]), pads));
    assert!(!pinch_confirmed(None, pads));
    assert!(!pinch_confirmed(Some([0., 0.01]), pads));
    pads[0][1] = 0.;
    assert!(!pinch_confirmed(Some([0.006, 0.009]), pads));
}
