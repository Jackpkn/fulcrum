use super::*;
impl PairServo {
    pub(super) fn lift(
        &mut self,
        at: [Point; 2],
        depth: f64,
        span: f64,
        rise: f64,
        force: f64,
    ) -> ResultT<()> {
        let mut p = self.home;
        let mut at = at;
        if self.has_camera {
            for p in &mut at {
                *p = self.track.bind(*p).ok_or("ambiguous depth target")?;
            }
        }
        self.gap = [[(span * 0.5 + 0.012).min(0.039); 2]; 2];
        for i in 0..2 {
            let mut approach = at[i];
            if self.track.ready(self.ticks as f64 / 100.) {
                approach = self.track.predict(at[i], self.ticks as f64 / 100. + 3.);
            }
            place(&mut p[i], approach);
            p[i].translation.z += 0.062;
        }
        self.go(p, 0.30, [0.; 2], "approach")?;
        let tracking = self.has_camera;
        let now = self.ticks as f64 / 100.;
        if tracking && !self.track.ready(now) {
            return Err("target occluded");
        }
        let prediction_start = std::time::Instant::now();
        // Check both the touchdown and the escape for each wrist orientation.
        // A failed attempt here has not yet commanded a new pose.
        let mut arrival = now + 1.8 * (0.062 + depth) / 0.065 + 0.38;
        let mut selected = [0.; 2];
        for _ in 0..2 {
            for i in 0..2 {
                let mut goal = self.track.predict(at[i], arrival);
                goal[2] -= depth;
                place(&mut p[i], goal);
                let chain = &self.robot.chains[i];
                let mut valid = false;
                for angle in [0., 0.10, -0.10, 0.18, -0.18, 0.26, -0.26] {
                    p[i].rotation =
                        Rot::from_axis_angle(&Vector3::y_axis(), angle) * self.home[i].rotation;
                    let Ok(q) = chain.solve(self.q[i], &p[i]) else {
                        continue;
                    };
                    let mut up = p[i];
                    up.translation.z += rise;
                    if chain.solve(q, &up).is_ok() {
                        selected[i] = angle;
                        valid = true;
                        break;
                    }
                }
                if !valid {
                    return Err("no reachable intercept and lift");
                }
            }
            arrival =
                now + self.robot.trajectory(self.q, p, [0.; 2], 0.065)?.len() as f64 / 100. + 0.67;
        }
        let _: bool = ask(
            json!({"metrics":{"pitch":selected,"prediction_us":prediction_start.elapsed().as_micros(),"speed":self.track.speed(),"arrival":arrival,"now":now}}),
        )?;
        self.go_observed(p, 0.065, [0.; 2], "lower", tracking.then_some(at))?;
        if tracking {
            let t = self.ticks as f64 / 100.;
            if !self.track.confirms(&at, t) {
                return Err("target lost during descent");
            }
            for i in 0..2 {
                let q = self.track.predict(at[i], t + 0.46);
                if (q[0] - p[i].translation.x).hypot(q[1] - p[i].translation.y) > 0.005 {
                    return Err("intercept drift");
                }
            }
        }
        self.pinch([true, true], force)?;
        for arm in &mut p {
            arm.translation.z += rise
        }
        self.go(p, 0.135, [0.; 2], "lift")?;
        for _ in 0..50 {
            self.tick("proof hold")?;
            if self.obs.contact.iter().flatten().any(|&f| f < 0.10) {
                return Err("payload lost");
            }
        }
        Ok(())
    }
}
