use super::*;
impl PairServo {
    pub(super) fn open_fingers(&mut self) {
        self.force = [0.; 2];
        self.gap = [[0.030; 2]; 2];
    }
    pub(super) fn release_corner(&mut self) -> ResultT<()> {
        // The folded layer can wrap around the outer pad. Do not drive
        // the jaws fully open against it while still down on the cloth.
        self.force = [0.; 2];
        for _ in 0..34 {
            for i in 0..2 {
                for j in 0..2 {
                    if self.obs.contact[i][j] < 1.55 && self.gap[i][j] < 0.008 {
                        self.gap[i][j] = (self.gap[i][j] + 0.00025).min(0.008);
                    }
                }
            }
            self.tick("ease pinch")?;
        }
        // No vertical or lateral retreat while either hand is carrying load.
        let mut quiet = 0;
        for _ in 0..20 {
            self.tick("confirm cloth release")?;
            if self.obs.contact.iter().flatten().all(|f| f.abs() < 0.07) {
                quiet += 1;
                if quiet == 5 {
                    return Ok(());
                }
            } else {
                quiet = 0;
            }
        }
        Err("fabric still on finger")
    }
    fn pinch_edge(&mut self, p: &mut Pair, retry: bool, outward: [Vector3<f64>; 2]) -> ResultT<()> {
        let start = if retry {
            for hand in p.iter_mut() {
                hand.translation.z = 0.013;
            }
            self.gap = [[0.022; 2]; 2];
            self.go(*p, 0.09, [0.; 2], "seat fingertips")?;
            0.022
        } else {
            self.enter_edge(p, outward)?;
            0.004
        };
        for n in 0..=100 {
            for i in 0..2 {
                // A table can load both pads while the jaws are still wide.
                // Keep gathering until the encoders also indicate a thin pinch.
                let width = self.obs.aperture.ok_or("missing jaw encoders")?[i];
                if width <= 0.006 && load::balanced(self.obs.contact[i], 1.1) {
                    continue;
                }
                let closing = (start - 0.00030 * n as f64).max(0.0006);
                for j in 0..2 {
                    let load = self.obs.contact[i][j];
                    self.gap[i][j] = if load > 1.5 {
                        (self.gap[i][j] + 0.0002).min(0.030)
                    } else {
                        closing.max(self.gap[i][j] - 0.00030)
                    };
                }
            }
            self.tick("gather corner")?;
        }
        self.hold(12, "pinch settle")?;
        let width = self.obs.aperture.ok_or("missing jaw encoders")?;
        let _: bool = ask(json!({"metrics":{"aperture":width,"pad_load":self.obs.contact}}))?;
        if width.iter().any(|w| *w < 0.002) {
            return Err("fabric not acquired");
        }
        for hand in p.iter_mut() {
            hand.translation.z += 0.024;
        }
        // Maintain pressure as table reaction disappears during the proof lift.
        self.force = [1.1; 2];
        self.go(*p, 0.05, [0.; 2], "test corner lift")?;
        for _ in 0..15 {
            self.tick("verify pinch")?;
            if !pinch_confirmed(self.obs.aperture, self.obs.contact) {
                return Err("fabric contact lost");
            }
        }
        Ok(())
    }
    pub(super) fn fold(
        &mut self,
        mut at: [Point; 2],
        to: [Point; 2],
        smooth: bool,
        retry: bool,
    ) -> ResultT<()> {
        let mut p = self.home;
        for i in 0..2 {
            place(&mut p[i], [at[i][0], at[i][1], 0.115]);
        }
        let cloud: Vec<Point> = ask(json!({"cloud":true}))?;
        let axis = [at[1][0] - at[0][0], at[1][1] - at[0][1]];
        let before = Shape::observe(&cloud, axis).ok_or("insufficient fabric observation")?;
        // Rebind the edge to the visible silhouette after each deformation.
        let mut to = to;
        let mut outward = [Vector3::zeros(); 2];
        for i in 0..2 {
            let dx = at[i][0] - to[i][0];
            let dy = at[i][1] - to[i][1];
            let len = dx.hypot(dy);
            if len < 0.04 {
                return Err("short fold");
            }
            let (u, v) = (dx / len, dy / len);
            outward[i] = Vector3::new(u, v, 0.);
            let edge = cloud
                .iter()
                .filter_map(|q| {
                    let x = q[0] - at[i][0];
                    let y = q[1] - at[i][1];
                    if (x * v - y * u).abs() < 0.014 && x.hypot(y) < 0.055 {
                        Some(x * u + y * v)
                    } else {
                        None
                    }
                })
                .max_by(f64::total_cmp)
                .ok_or("edge missing")?;
            // Pick the outer row first so loose fabric cannot wrap around
            // the shoe. After slip, seek a wider patch inside the boundary.
            let inset = if self.pinch_cloth {
                // First straddle the edge. A retry gathers a pleat further inside.
                if retry { 0.013 } else { 0.002 }
            } else if retry {
                0.016
            } else {
                0.004
            };
            let delta = (edge - inset).clamp(-0.028, 0.028);
            at[i][0] += delta * u;
            at[i][1] += delta * v;
            if smooth {
                // Retain light lateral tension across the hem.
                let gap = axis[0].hypot(axis[1]);
                for k in 0..2 {
                    to[i][k] += axis[k] / gap * if i == 0 { -0.006 } else { 0.006 };
                }
            }
        }
        let choices = landings(at, to, &cloud);
        if choices.is_empty() {
            return Err("no separated placement");
        }
        let mark: Vec<Point> = ask(json!({"surface":at,"landing":to,"interior":retry}))?;
        if mark.len() != 4 {
            return Err("surface missing");
        }
        self.go(p, 0.30, [0.; 2], "over fabric")?;
        for i in 0..2 {
            at[i] = mark[i];
            place(
                &mut p[i],
                [at[i][0], at[i][1], (at[i][2] + 0.0005).clamp(0.010, 0.043)],
            )
        }
        if self.pinch_cloth {
            self.pinch_edge(&mut p, retry, outward)?;
        } else {
            self.go(p, 0.115, [0.; 2], "seek fabric")?;
            for _ in 0..8 {
                if self.obs.vac.iter().all(|&f| f > 0.12) {
                    break;
                }
                for i in 0..2 {
                    if self.obs.vac[i] < 0.12 {
                        p[i].translation.z = (p[i].translation.z - 0.0007).max(0.009);
                    }
                }
                self.go(p, 0.04, [0.; 2], "seat tool")?;
            }
            self.suction = [true; 2];
            self.hold(16, "acquire")?;
            if self.obs.vac.iter().any(|&x| x < 0.03) {
                return Err("fabric not acquired");
            }
        }
        let mut placed = false;
        let entry = p;
        let variants: &[bool] = if self.pinch_cloth && !retry {
            &[false, true]
        } else {
            &[false]
        };
        'search: for spread in variants {
            for (rank, landing) in choices.iter().enumerate() {
                let mut arc = [0.; 2];
                for i in 0..2 {
                    if *spread {
                        // Increase the outward tilt as the hands converge, keeping
                        // the grasp centers fixed while separating the palms.
                        p[i].rotation = super::edge::spread_palms(entry[i].rotation);
                    }
                    let [x, y, z] = landing[i];
                    place(&mut p[i], [x, y, (z + 0.012).max(0.021)]);
                    arc[i] = 0.49 * (at[i][0] - x).hypot(at[i][1] - y);
                }
                let prior = self.ticks;
                match self.go(p, 0.23, arc, "fold") {
                    Ok(()) => {
                        let _: bool = ask(
                            json!({"metrics":{"spread":spread,"candidate":rank,"landing":landing}}),
                        )?;
                        placed = true;
                        break 'search;
                    }
                    Err("collision forecast" | "outside joint workspace" | "joint rate limit")
                        if self.ticks == prior =>
                    {
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        if !placed {
            return Err("no clear fold path");
        }
        self.suction = [false; 2];
        if self.pinch_cloth {
            self.release_corner()?;
        }
        self.hold(12, "release")?;
        // Set the crease while the two tools are still over the fabric.
        // Keep a compliant force limit and never lower past a failed preview.
        for _ in 0..if self.pinch_cloth { 0 } else { 4 } {
            let mut lower = p;
            for i in 0..2 {
                if self.obs.vac[i] < 0.42 && p[i].translation.z > 0.021 {
                    lower[i].translation.z -= 0.003;
                }
            }
            if lower == p {
                break;
            }
            match self.go(lower, 0.045, [0.; 2], "set crease") {
                Ok(()) => p = lower,
                Err("collision forecast") => break,
                Err(e) => return Err(e),
            }
        }
        self.hold(16, "relax")?;
        if self.pinch_cloth {
            // Pull out along the fold edge, leaving a narrow gap until
            // the layer draped over the finger can slide off its side.
            let edge = [
                p[1].translation.x - p[0].translation.x,
                p[1].translation.y - p[0].translation.y,
            ];
            let span = edge[0].hypot(edge[1]);
            if span < 0.03 {
                return Err("invalid edge");
            }
            for (i, arm) in p.iter_mut().enumerate() {
                let direction = if i == 0 { -1. } else { 1. };
                arm.translation.x += direction * 0.052 * edge[0] / span;
                arm.translation.y += direction * 0.052 * edge[1] / span;
                arm.translation.z += 0.012;
            }
            self.go(p, 0.10, [0.; 2], "slide out of corners")?;
        }
        for hand in &mut p {
            hand.translation.z += 0.075
        }
        self.go(p, 0.18, [0.; 2], "lift tools")?;
        if self.pinch_cloth {
            if self.obs.contact.iter().flatten().any(|f| *f > 0.07) {
                return Err("fabric still on finger");
            }
            self.open_fingers();
        }
        // A valve command is not proof of release. Try a low, outward peel
        // before moving the wrist out of the workspace.
        if self.obs.vac.iter().any(|&f| f > 0.055) {
            for i in 0..2 {
                if self.obs.vac[i] > 0.055 {
                    p[i].translation.z -= 0.042;
                    p[i].translation.y += if at[i][1] > p[i].translation.y {
                        0.016
                    } else {
                        -0.016
                    };
                }
            }
            self.go(p, 0.12, [0.; 2], "peel fabric")?;
            for arm in &mut p {
                arm.translation.z += 0.048;
            }
            self.go(p, 0.15, [0.; 2], "release check")?;
            if self.obs.vac.iter().any(|&f| f > 0.055) {
                return Err("fabric still attached");
            }
        }
        self.go(self.home, 0.36, [0.; 2], "inspect")?;
        for pass in 0..=2 {
            let current: Vec<Point> = ask(json!({"cloud":true}))?;
            let now = Shape::observe(&current, axis).ok_or("fabric lost")?;
            let verified = now.verified(before, smooth);
            let _: bool = ask(
                json!({"metrics":{"before":before,"observed":now,"verified":verified,"pass":pass}}),
            )?;
            if verified {
                return Ok(());
            }
            if now.area < before.area * 0.25 {
                return Err("partial view after fold");
            }
            if pass == 2 || self.pinch_cloth {
                return Err("fold quality unverified");
            }
            // Repress an observed high region vertically. A lateral drag can
            // undo the fold. Alternate sides and rescan after retracting.
            let mid = current.iter().map(|q| q[0]).sum::<f64>() / current.len() as f64;
            let i = pass;
            let patch = current
                .iter()
                .filter(|q| (q[0] < mid) == (i == 0))
                .max_by(|a, b| a[2].total_cmp(&b[2]))
                .ok_or("crease missing")?;
            p = self.home;
            place(&mut p[i], [patch[0], patch[1], patch[2] + 0.07]);
            self.go(p, 0.34, [0.; 2], "crease approach")?;
            p[i].translation.z = patch[2] + 0.005;
            self.go(p, 0.13, [0.; 2], "press crest")?;
            for _ in 0..5 {
                if self.obs.vac[i] > 0.55 || p[i].translation.z < 0.018 {
                    break;
                }
                p[i].translation.z -= 0.002;
                if let Err(e) = self.go(p, 0.05, [0.; 2], "compress") {
                    if e == "collision forecast" {
                        break;
                    }
                    return Err(e);
                }
            }
            p[i].translation.z = patch[2] + 0.07;
            self.go(p, 0.2, [0.; 2], "raise")?;
            self.go(self.home, 0.36, [0.; 2], "inspect")?;
        }
        Ok(())
    }
}
