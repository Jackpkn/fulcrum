use super::*;
impl PairServo {
    pub(super) fn cap(
        &mut self,
        at: Point,
        to: Point,
        span: f64,
        body_span: f64,
        depth: f64,
        turn: f64,
    ) -> ResultT<()> {
        let mut p = self.home;
        self.gap = [
            [(span * 0.5 + 0.006).min(0.039); 2],
            [(body_span * 0.5 + 0.005).min(0.04); 2],
        ];
        // Test the complete side approach before committing either shoulder.
        let mut route = None;
        for pitch in [1.32, 1.2, 1.08, 0.96, 0.82, 0.7] {
            let mut hover = p;
            place(
                &mut hover[1],
                [to[0] + body_span + 0.012, to[1], to[2] * 0.42],
            );
            hover[1].rotation =
                Rot::from_axis_angle(&Vector3::y_axis(), pitch) * self.home[1].rotation;
            let mut grip = hover;
            grip[1].translation.x = to[0] + 0.005;
            let Ok(mut path) = self.robot.trajectory(self.q, hover, [0.; 2], 0.28) else {
                continue;
            };
            let Ok(next) = self
                .robot
                .trajectory(*path.last().unwrap(), grip, [0.; 2], 0.12)
            else {
                continue;
            };
            path.extend(next);
            if ask::<bool>(json!({"check":path,"gap":self.gap,"phase":"brace preview"}))? {
                route = Some((hover, grip));
                break;
            }
        }
        let (hover, grip) = route.ok_or("no clear brace")?;
        self.go(hover, 0.28, [0.; 2], "bottle approach")?;
        p = grip;
        self.go(p, 0.12, [0.; 2], "brace")?;
        self.pinch([false, true], 1.45)?;
        place(&mut p[0], [at[0], at[1], at[2] + 0.08]);
        p[0].rotation = Rot::from_axis_angle(&Vector3::z_axis(), 1.05) * self.home[0].rotation;
        self.go(p, 0.3, [0.; 2], "cap approach")?;
        p[0].translation.z = at[2] - depth;
        self.go(p, 0.09, [0.; 2], "lower")?;
        self.pinch([true, false], 1.05)?;
        p[0].translation.z = to[2] + 0.055;
        self.go(p, 0.20, [0.; 2], "lift cap")?;
        let free_load = self.obs.axial[0];
        place(&mut p[0], [to[0], to[1], to[2] + 0.055]);
        self.go(p, 0.20, [0.; 2], "transfer")?;
        p[0].translation.z = to[2] + depth;
        self.go(p, 0.07, [0.; 2], "align")?;
        // Stop, unwind slightly and seek another thread start on early resistance.
        let start = p[0].rotation;
        let mut yaw = 0.;
        let mut seat = false;
        for _ in 0..28 {
            if self.obs.contact.iter().flatten().any(|&v| v < 0.08) {
                return Err("lost grasp");
            }
            if self.obs.wrist[0].abs() > 0.16 {
                return Err("wrist torque limit");
            }
            if self.obs.wrist[0].abs() > 0.045 && yaw < 0.6 && self.retry == 0 {
                self.retry += 1;
                yaw -= 0.17;
                p[0].translation.z += 0.001;
            } else {
                yaw += 0.115;
                // Follow the measured height while seeking. Once the cap meets
                // resistance, reduce axial travel instead of forcing a fixed pitch.
                let observed = self.robot.fk(&self.obs.q)[0].translation.z;
                let lag = (observed - p[0].translation.z).max(0.);
                p[0].translation.z -= (0.00145 - lag).clamp(0.00008, 0.00145);
            }
            p[0].rotation = Rot::from_axis_angle(&Vector3::z_axis(), -yaw) * start;
            self.go(p, 0.06, [0.; 2], "thread search")?;
            if yaw > turn
                || self.obs.wrist[0].abs() > 0.05
                    && yaw > 0.6
                    && p[0].translation.z < to[2] - depth * 0.45
            {
                seat = true;
                break;
            }
        }
        if !seat {
            return Err("turn incomplete");
        }
        // Sample the axial load after each small lift. Free clearance can
        // consume part of the travel before the cap contacts a thread flank.
        let z = p[0].translation.z;
        let mut held = false;
        for _ in 0..8 {
            p[0].translation.z += 0.0008;
            self.go(p, 0.028, [0.; 2], "retention test")?;
            if self.obs.axial[0] - free_load > 0.25 {
                held = true;
                for _ in 0..8 {
                    self.tick("proof load")?;
                    held &= self.obs.axial[0] - free_load > 0.25
                        && self.obs.contact.iter().flatten().all(|&x| x > 0.1);
                }
                break;
            }
        }
        p[0].translation.z = z;
        self.go(p, 0.035, [0.; 2], "reseat")?;
        self.force[0] = 0.;
        self.gap[0] = [0.036; 2];
        self.hold(35, "release")?;
        p[0].translation.z += 0.10;
        self.go(p, 0.12, [0.; 2], "clear cap")?;
        if !held {
            return Err("retention unverified");
        }
        Ok(())
    }
}
