//! Camera-guided Cartesian skills. Only calibrated rays, encoder, touch and
//! actuator readings cross this boundary. No scene name, seed or body keys.
use serde::Deserialize;
use serde_json::json;
use std::f64::consts::PI;

type Point = [f64; 3];
pub type ResultT<T> = Result<T, &'static str>;
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "lowercase")]
pub enum Move {
    Lift {
        at: Point,
        span: f64,
        depth: f64,
        rise: f64,
        yaw: f64,
        force: f64,
    },
    Turn {
        at: Point,
        to: Point,
        span: f64,
        depth: f64,
        force: f64,
        angle: f64,
    },
    Fold {
        at: [Option<Point>; 2],
        to: [Option<Point>; 2],
    },
}
fn mix(x: f64, y: f64, u: f64) -> f64 {
    x + (y - x) * u
}
fn valid(p: Point) -> bool {
    p.iter().all(|x| x.is_finite())
        && p[0].abs() < 0.37
        && p[1].abs() < 0.30
        && (0.0..0.36).contains(&p[2])
}
fn xyz(a: &[f64]) -> Point {
    [a[0], a[1], a[2]]
}
fn dist(a: Point, b: Point) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}
pub trait Device {
    fn read(&mut self, msg: serde_json::Value) -> ResultT<Vec<f64>>;
}
struct Servo<D> {
    dev: D,
    q: Vec<f64>,
    u: Vec<f64>,
    force: f64,
    mass: f64,
    retries: usize,
    home: Point,
}
impl<D: Device> Servo<D> {
    fn tick(&mut self, label: &str) -> ResultT<()> {
        let v = self.dev.read(json!({"phase":label,"u":self.u}))?;
        if v.len() != self.q.len() || v.iter().any(|x| !x.is_finite()) {
            return Err("missing reading");
        }
        self.q = v;
        if self.u.len() == 6 {
            let peak = self.q[5].max(self.q[7]);
            if peak > 2.6 {
                return Err("pad overload");
            }
            if self.force > 0. {
                for (i, sensor) in [(4, 5), (5, 7)] {
                    self.u[i] = (self.u[i]
                        + ((self.force - self.q[sensor]) * 0.00029).clamp(-0.00022, 0.00014))
                    .clamp(0., 0.035);
                }
            }
        }
        Ok(())
    }
    fn path(&mut self, end: Vec<f64>, label: &str, n: usize) -> ResultT<()> {
        let start = self.u.clone();
        for i in 1..=n {
            let u = 0.5 - 0.5 * (PI * i as f64 / n as f64).cos();
            for j in 0..end.len() {
                self.u[j] = mix(start[j], end[j], u)
            }
            self.tick(label)?;
        }
        Ok(())
    }
    fn glide(&mut self, p: Point, label: &str, speed: f64) -> ResultT<()> {
        if !valid(p) {
            return Err("outside reach");
        }
        let n = (dist(xyz(&self.u), p) * 150. / speed).ceil() as usize;
        self.path(p.to_vec(), label, n.max(10))?;
        for _ in 0..10 {
            self.tick(label)?
        }
        if dist(xyz(&self.q), p) > 0.006 {
            return Err("approach blocked");
        }
        Ok(())
    }
    fn pinch(&mut self, mut at: Point, depth: f64, force: f64, span: f64) -> ResultT<()> {
        if self.q.len() != 10 || !(0.004..=0.05).contains(&depth) || !(0.2..=1.5).contains(&force) {
            return Err("bad pinch");
        }
        at[2] -= depth;
        self.glide([at[0], at[1], self.u[2].max(at[2] + 0.04)], "align", 0.43)?;
        // Pre-shape from the visible width before entering a crowded gap.
        if !(0.012..=0.065).contains(&span) {
            return Err("unmeasured span");
        }
        let offset = (0.04 - span / 2. - 0.006).max(0.);
        let mut prepared = self.u.clone();
        prepared[4..].fill(offset);
        self.path(prepared, "prepare", 35)?;
        self.glide(at, "descend", 0.18)?;
        self.force = force;
        let mut steady = 0;
        for _ in 0..155 {
            self.tick("pinch")?;
            if self.q[5].min(self.q[7]) > force * 0.5 {
                steady += 1
            } else {
                steady = 0
            }
            if steady >= 15 {
                return Ok(());
            }
        }
        Err("no bilateral contact")
    }
    fn weigh(&mut self) -> ResultT<()> {
        self.mass = 0.;
        for _ in 0..35 {
            self.tick("weigh")?;
            if self.q[5].min(self.q[7]) < 0.12 {
                return Err("grip lost");
            }
            self.mass += 1000. * self.q[8] / (35. * 9.81);
        }
        if self.mass < 3. {
            return Err("empty grasp");
        }
        Ok(())
    }
    fn turn(&mut self, to: Point, angle: f64) -> ResultT<()> {
        if !(0.1..=9.).contains(&angle) || !valid(to) {
            return Err("bad turn");
        }
        let above = to[2] + 0.052;
        self.glide([self.u[0], self.u[1], above], "lift", 0.20)?;
        self.weigh()?;
        self.glide([to[0], to[1], above], "transfer", 0.20)?;
        self.glide([to[0], to[1], to[2] + 0.013], "align neck", 0.10)?;
        let mut stopped = false;
        let mut loaded = 0;
        for i in 0..840 {
            if self.q[5].min(self.q[7]) < 0.08 {
                return Err("cap slip");
            }
            if self.q[9].abs() > 0.052 {
                return Err("torque limit");
            }
            let reaction = self.mass * 0.00981 - self.q[8];
            if reaction > 2.0 {
                return Err("axial limit");
            }
            self.u[2] += ((reaction - 0.65) * 0.00024).clamp(-0.00022, 0.0003);
            if self.u[2] < to[2] - 0.015 {
                return Err("no seat");
            }
            if i >= 35 {
                let resistance = self.q[9].abs();
                // A torque pulse at first thread contact is insufficient proof of seating.
                if resistance > 0.027 && self.q[2] < to[2] - 0.002 {
                    loaded += 1
                } else {
                    loaded = 0
                }
                if loaded >= 6 {
                    stopped = true;
                    break;
                }
                self.u[3] -= (0.013 * (1. - resistance / 0.045)).clamp(0., 0.013);
            }
            if self.q[3].abs() > angle {
                stopped = true;
                break;
            }
            self.tick("tighten")?;
        }
        if !stopped {
            return Err("turn timeout");
        }
        // A seated cap resists a small upward load beyond its measured weight.
        // Terminate the probe at 5 mm even if the cap simply lifts free.
        let start_z = self.q[2];
        let mut sustained = 0;
        for _ in 0..155 {
            if self.q[5].min(self.q[7]) < 0.08 {
                return Err("probe slip");
            }
            let extra = self.q[8] - self.mass * 0.00981;
            if extra > 0.19 {
                sustained += 1;
            } else {
                sustained = 0;
                self.u[2] += 0.00004;
            }
            if sustained == 6 {
                break;
            }
            if self.q[2] - start_z > 0.005 {
                break;
            }
            self.tick("retention probe")?;
        }
        let retained = sustained >= 6;
        // Return to the observed seating height before letting go.
        let mut seat = self.u.clone();
        seat.truncate(3);
        seat[2] = start_z;
        self.path(seat, "reseat", 35)?;
        for _ in 0..12 {
            self.tick("settle")?
        }
        self.force = 0.;
        for _ in 0..40 {
            for j in [4, 5] {
                self.u[j] = (self.u[j] - 0.0008).max(0.)
            }
            self.tick("release")?
        }
        self.glide([to[0], to[1], above + 0.04], "withdraw", 0.14)?;
        self.glide([self.home[0], self.home[1], above + 0.04], "inspect", 0.40)?;
        if !retained {
            return Err("retention unverified");
        }
        Ok(())
    }
    fn fold(&mut self, mut a: [Option<Point>; 2], b: [Option<Point>; 2]) -> ResultT<()> {
        if self.q.len() != 8 || a == [None, None] {
            return Err("requires two tools");
        }
        let home = self.u.clone();
        // Update pinch depths on the newly visible surface after every fold.
        if let [Some(left), Some(right)] = a {
            let xy = self.dev.read(json!({"edge":[left,right]}))?;
            if xy.len() != 6 {
                return Err("hem missing");
            }
            let (l, r) = (xyz(&xy), xyz(&xy[3..]));
            if dist(l, left) > 0.054 || dist(r, right) > 0.054 || dist(l, r) < 0.08 {
                return Err("hem changed");
            }
            a = [Some(l), Some(r)];
        }
        for attempt in 0..=1 {
            let mut hover = home.clone();
            let mut reach = 0.0_f64;
            for i in 0..2 {
                if let (Some(p), Some(q)) = (a[i], b[i]) {
                    if !valid(p) || !valid(q) || dist(p, q) > 0.43 {
                        return Err("invalid fold");
                    }
                    reach = reach.max(dist(p, q));
                    hover[4 * i..4 * i + 3].copy_from_slice(&[p[0], p[1], 0.105]);
                } else if a[i] != b[i] {
                    return Err("missing pair");
                }
            }
            self.path(hover.clone(), "approach", 90)?;
            let mut down = hover;
            for i in 0..2 {
                if let Some(p) = a[i] {
                    down[i * 4 + 2] = (p[2] + 0.002).clamp(0.010, 0.052)
                }
            }
            self.path(down, "seek fabric", 45)?;
            for _ in 0..20 {
                for i in 0..2 {
                    let j = i * 4;
                    if a[i].is_some() {
                        if self.q[j + 3] < 0.03 {
                            self.u[j + 2] = (self.u[j + 2] - 0.0006).max(0.009)
                        } else {
                            self.u[j + 3] = 1.
                        }
                    }
                }
                self.tick("acquire")?;
            }
            let start = self.u.clone();
            let steps = (reach * 450.).ceil().max(78.) as usize;
            let mut lost = false;
            for k in 1..=steps {
                let t = k as f64 / steps as f64;
                let v = 0.5 - 0.5 * (PI * t).cos();
                for i in 0..2 {
                    if let (Some(p), Some(q)) = (a[i], b[i]) {
                        let j = i * 4;
                        for l in 0..2 {
                            self.u[j + l] = mix(p[l], q[l], v)
                        }
                        self.u[j + 2] = mix(start[j + 2], (q[2] + 0.019).max(0.027), v)
                            + dist(p, q) * 0.42 * (PI * t).sin();
                    }
                }
                self.tick("fold")?;
                if (0..2).any(|i| a[i].is_some() && self.q[i * 4 + 3] < 0.02) {
                    lost = true;
                    break;
                }
            }
            for i in [3, 7] {
                self.u[i] = 0.;
            }
            for _ in 0..10 {
                self.tick("release")?
            }
            let mut up = self.u.clone();
            for i in [2, 6] {
                up[i] = up[i].max(0.13)
            }
            self.path(up, "clear", 40)?;
            self.path(home.clone(), "withdraw", 85)?;
            for _ in 0..30 {
                self.tick("settle")?
            }
            if !lost {
                return Ok(());
            }
            if attempt == 1 {
                return Err("fabric slipped twice");
            }
            self.retries += 1;
            for p in a.iter_mut().flatten() {
                let r = self.dev.read(json!({"rescan":*p}))?;
                if r.len() != 3 || dist(*p, xyz(&r)) > 0.055 {
                    return Err("cannot reacquire");
                }
                *p = xyz(&r);
            }
        }
        Err("lost")
    }
    fn execute(&mut self, m: Move) -> ResultT<()> {
        match m {
            Move::Lift {
                at,
                span,
                depth,
                rise,
                yaw,
                force,
            } => {
                if self.q.len() != 10
                    || !(0.025..=0.23).contains(&rise)
                    || !(-PI..=PI).contains(&yaw)
                {
                    return Err("bad orientation");
                }
                if !valid(at) || !valid([at[0], at[1], at[2] - depth + rise]) {
                    return Err("outside reach");
                }
                let mut rotated = self.u.clone();
                rotated[3] = yaw;
                self.path(rotated, "orient", 75)?;
                self.pinch(at, depth, force, span)?;
                self.glide([at[0], at[1], self.u[2] + rise], "lift", 0.15)?;
                self.weigh()
            }
            Move::Turn {
                at,
                to,
                span,
                depth,
                force,
                angle,
            } => {
                if !valid(to) || !(0.1..=9.).contains(&angle) {
                    return Err("bad turn");
                }
                self.pinch(at, depth, force, span)?;
                self.turn(to, angle)
            }
            Move::Fold { at, to } => self.fold(at, to),
        }
    }
}
/// Execute a bounded camera program with an injected feedback transport.
pub fn run(dev: impl Device, moves: Vec<Move>, q: Vec<f64>) -> ResultT<serde_json::Value> {
    if moves.is_empty() || moves.len() > 6 || q.iter().any(|x| !x.is_finite()) {
        return Err("invalid input");
    }
    let u = match q.len() {
        10 => vec![q[0], q[1], q[2], q[3], q[4], q[6]],
        8 => vec![q[0], q[1], q[2], 0., q[4], q[5], q[6], 0.],
        _ => return Err("unsupported"),
    };
    let mut servo = Servo {
        dev,
        home: xyz(&q),
        q,
        u,
        force: 0.,
        mass: 0.,
        retries: 0,
    };
    let mut stages = 0;
    let mut status = "finished";
    for m in moves {
        if let Err(reason) = servo.execute(m) {
            status = reason;
            break;
        }
        stages += 1;
    }
    Ok(json!({"status":status,"completed":stages,"mass_g":servo.mass,"retries":servo.retries}))
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Stub(Vec<f64>);
    impl Device for Stub {
        fn read(&mut self, _: serde_json::Value) -> ResultT<Vec<f64>> {
            Ok(self.0.clone())
        }
    }
    fn lift() -> Move {
        Move::Lift {
            at: [0., 0., 0.07],
            depth: 0.028,
            rise: 0.1,
            span: 0.04,
            yaw: 0.,
            force: 0.7,
        }
    }
    #[test]
    fn incomplete_readings_stop() {
        let r = run(Stub(vec![]), vec![lift()], vec![0.; 10]).unwrap();
        assert_eq!(r["status"], "missing reading");
        assert_eq!(r["completed"], 0);
    }
    #[test]
    fn jam_stops_before_lift() {
        let mut q = vec![0.; 10];
        q[7] = 3.;
        let r = run(Stub(q), vec![lift()], vec![0.; 10]).unwrap();
        assert_eq!(r["status"], "pad overload");
    }
    #[test]
    fn tool_mismatch_fails() {
        let r = run(Stub(vec![0.; 8]), vec![lift()], vec![0.; 8]).unwrap();
        assert_eq!(r["completed"], 0);
    }
    #[test]
    fn no_grasp_if_hem_missing() {
        let p = Some([0., 0., 0.01]);
        let r = run(
            Stub(vec![]),
            vec![Move::Fold {
                at: [p, p],
                to: [p, p],
            }],
            vec![0.; 8],
        )
        .unwrap();
        assert_eq!(r["status"], "hem missing");
    }
    #[test]
    fn reject_stale_feedback() {
        assert!(run(Stub(vec![]), vec![lift()], vec![f64::NAN; 10]).is_err());
    }
}
