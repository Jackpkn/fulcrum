//! The learned eyes: which pixels are loose things, which are containers, and which pixels belong together.
//!
//! A small network trained on random simulated scenes (`training/eyes`) says for every pixel what it is and
//! where the middle of its thing lies. It only names what is seen. It never moves the arm, and everything it
//! leaves out stays an obstacle in the depth cloud.

mod group;
mod net;

use crate::perception::fit_oriented_cluster;
use crate::tracker::ObservedCluster;
use fulcrum_simd::{CapsuleSetSoA, DepthCameraSpec};
use net::{Grid, Net};
use std::collections::HashMap;

/// Units the network was trained with (`training/eyes/model.py`).
const STEP_M: f32 = 0.05;
const HEIGHT_M: f32 = 0.1;
const HEIGHT_RANGE_M: (f32, f32) = (-0.05, 0.4);
const INPUTS: usize = 8;
const KINDS: usize = 3;
const THING: usize = 1;
const CONTAINER: usize = 2;

/// Fewest pixels of one thing, over all cameras.
const FEWEST_PIXELS: u32 = 25;
/// Pixels of a container closer than this are one container.
const CONTAINER_LINK_M: f32 = 0.02;

/// One camera's picture. `rgb` has three bytes per pixel.
pub struct Picture<'a> {
    pub depth: &'a [f32],
    pub rgb: &'a [u8],
    pub cam: DepthCameraSpec,
}

/// Limits of what is looked at.
pub struct Scope<'a> {
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub table_z: f32,
    pub robot: &'a CapsuleSetSoA,
    pub robot_pad_m: f32,
}

/// A body and the surface points that were seen of it.
#[derive(Clone, Debug)]
pub struct Seen {
    pub cluster: ObservedCluster,
    pub points: Vec<[f32; 3]>,
    pub container: bool,
}

pub struct Eyes {
    net: Net,
}

#[derive(Default)]
struct Pixels {
    things: Vec<[f32; 3]>,
    middles: Vec<[f32; 3]>,
    containers: Vec<[f32; 3]>,
}

/// Camera axes in the world: right, down, away.
fn axes(cam: &DepthCameraSpec) -> [[f32; 3]; 3] {
    let column = |k: usize, s: f32| [0, 1, 2].map(|i| s * cam.cam_rot[3 * i + k]);
    [column(0, 1.0), column(1, cam.z_sign), column(2, cam.z_sign)]
}

fn to_world(axes: &[[f32; 3]; 3], p: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|i| (0..3).map(|k| axes[k][i] * p[k]).sum())
}

impl Eyes {
    pub fn read(bytes: &[u8]) -> Result<Self, String> {
        let net = Net::read(bytes)?;
        if net.inputs() != INPUTS || net.outputs() != KINDS + 3 {
            return Err("the network has other inputs or outputs".into());
        }
        Ok(Self { net })
    }

    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::read(&bytes)
    }

    /// Whether pictures of this size can be looked at.
    pub fn accepts(&self, width: usize, height: usize) -> bool {
        let step = self.net.side_step();
        width > 0 && height > 0 && width.is_multiple_of(step) && height.is_multiple_of(step)
    }

    /// Everything seen in the pictures, things first.
    pub fn look(&self, pictures: &[Picture<'_>], scope: &Scope<'_>) -> Result<Vec<Seen>, String> {
        let mut all = Pixels::default();
        for p in pictures {
            self.look_at(p, scope, &mut all)?;
        }
        let (owner, things) = group::group(&all.middles, FEWEST_PIXELS);
        let mut parts = vec![(Vec::new(), [0.0f32; 3]); things];
        for ((point, middle), o) in all.things.iter().zip(&all.middles).zip(owner) {
            if o > 0 {
                let (points, sum) = &mut parts[o - 1];
                points.push(*point);
                *sum = [0, 1, 2].map(|k| sum[k] + middle[k]);
            }
        }
        let things = parts.into_iter().filter_map(|(points, sum)| {
            let middle = sum.map(|s| s / points.len() as f32);
            let points = without_ground(points);
            let cluster = around_middle(&points, middle, scope.table_z)?;
            Some(Seen {
                cluster,
                points,
                container: false,
            })
        });
        let containers = connected(&all.containers, CONTAINER_LINK_M);
        let containers = containers.into_iter().filter_map(|points| {
            let enough = points.len() >= FEWEST_PIXELS as usize;
            let cluster = enough.then(|| fit_oriented_cluster(&points, scope.table_z))??;
            Some(Seen {
                cluster,
                points,
                container: true,
            })
        });
        Ok(things.chain(containers).collect())
    }

    fn look_at(&self, p: &Picture<'_>, scope: &Scope<'_>, all: &mut Pixels) -> Result<(), String> {
        let (w, h) = (p.cam.width as usize, p.cam.height as usize);
        let step = self.net.side_step();
        if w * h == 0 || p.depth.len() != w * h || p.rgb.len() != 3 * w * h {
            return Err("picture and camera sizes differ".into());
        }
        if w % step != 0 || h % step != 0 {
            return Err(format!("picture sides must be multiples of {step}"));
        }
        let axes = axes(&p.cam);
        let ray = |i: usize| {
            let (u, v) = ((i % w) as f32, (i / w) as f32);
            [(u - p.cam.cx) / p.cam.fx, (v - p.cam.cy) / p.cam.fy, 1.0]
        };
        let y = self.net.run(&input(p, &axes, &ray, scope.table_z));
        let n = w * h;
        let value = |channel: usize, i: usize| y.data[channel * n + i];
        for i in 0..n {
            let kind = (0..KINDS)
                .max_by(|&a, &b| value(a, i).total_cmp(&value(b, i)))
                .expect("there are kinds");
            let d = p.depth[i];
            if d <= 0.0 || (kind != THING && kind != CONTAINER) {
                continue;
            }
            let at = to_world(&axes, ray(i).map(|r| r * d));
            let at = [0, 1, 2].map(|k| p.cam.cam_pos[k] + at[k]);
            if !scope.covers(at) {
                continue;
            }
            if kind == CONTAINER {
                all.containers.push(at);
                continue;
            }
            let to_middle = to_world(&axes, [0, 1, 2].map(|k| value(KINDS + k, i) * STEP_M));
            all.things.push(at);
            all.middles.push([0, 1, 2].map(|k| at[k] + to_middle[k]));
        }
        Ok(())
    }
}

/// The network's input: height above the table, colour, valid, and which way is up for this camera.
fn input(
    p: &Picture<'_>,
    axes: &[[f32; 3]; 3],
    ray: &dyn Fn(usize) -> [f32; 3],
    table_z: f32,
) -> Grid {
    let n = p.depth.len();
    let mut data = vec![0.0; INPUTS * n];
    let up = axes.map(|a| a[2]);
    for i in 0..n {
        let d = p.depth[i];
        if d > 0.0 {
            let rise: f32 = ray(i).iter().zip(&up).map(|(r, u)| r * u).sum();
            let height = p.cam.cam_pos[2] + rise * d - table_z;
            data[i] = height.clamp(HEIGHT_RANGE_M.0, HEIGHT_RANGE_M.1) / HEIGHT_M;
            data[4 * n + i] = 1.0;
        }
        for k in 0..3 {
            data[(1 + k) * n + i] = f32::from(p.rgb[3 * i + k]) / 255.0;
            data[(5 + k) * n + i] = up[k];
        }
    }
    Grid {
        channels: INPUTS,
        height: p.cam.height as usize,
        width: p.cam.width as usize,
        data,
    }
}

impl Scope<'_> {
    fn covers(&self, p: [f32; 3]) -> bool {
        (0..3).all(|k| (self.min[k]..=self.max[k]).contains(&p[k])) && !self.on_robot(p)
    }

    fn on_robot(&self, p: [f32; 3]) -> bool {
        let r = self.robot;
        (0..r.len()).any(|i| {
            let a = [r.ax[i], r.ay[i], r.az[i]];
            let d = [r.bx[i] - a[0], r.by[i] - a[1], r.bz[i] - a[2]];
            let e = [0, 1, 2].map(|k| p[k] - a[k]);
            let long: f32 = d.iter().map(|v| v * v).sum();
            let t = if long > 1e-12 {
                ((0..3).map(|k| d[k] * e[k]).sum::<f32>() / long).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let gap: f32 = (0..3).map(|k| (e[k] - t * d[k]).powi(2)).sum();
            gap < (r.rad[i] + self.robot_pad_m).powi(2)
        })
    }
}

/// The outline of a thing is a pixel or two too wide and takes a rim of its ground with it. What lies lowest in a
/// raised thing is that rim.
fn without_ground(points: Vec<[f32; 3]>) -> Vec<[f32; 3]> {
    const RIM_M: f32 = 0.006;
    let (low, top) = points.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| {
        (lo.min(p[2]), hi.max(p[2]))
    });
    if top - low < 2.0 * RIM_M {
        return points;
    }
    let raised: Vec<_> = points
        .iter()
        .filter(|p| p[2] > low + RIM_M)
        .copied()
        .collect();
    if raised.len() < FEWEST_PIXELS as usize {
        points
    } else {
        raised
    }
}

/// The value that all but the farthest few stay below: single stray pixels must not set the size.
fn nearly_all(mut v: Vec<f32>) -> f32 {
    const SHARE: f32 = 0.97;
    v.sort_by(f32::total_cmp);
    v[((v.len() - 1) as f32 * SHARE) as usize]
}

/// The box around the points, grown on the hidden side so that the seen middle is its middle.
fn around_middle(points: &[[f32; 3]], middle: [f32; 3], table_z: f32) -> Option<ObservedCluster> {
    let fit = fit_oriented_cluster(points, table_z)?;
    let q = fit.quat.unwrap_or([1.0, 0.0, 0.0, 0.0]);
    let yaw = 2.0 * q[3].atan2(q[0]);
    let (s, c) = yaw.sin_cos();
    let top = points.iter().fold(f32::MIN, |m, p| m.max(p[2]));
    let reach = |along: [f32; 2]| {
        let far =
            |p: &[f32; 3]| ((p[0] - middle[0]) * along[0] + (p[1] - middle[1]) * along[1]).abs();
        nearly_all(points.iter().map(far).collect()).max(0.006)
    };
    let half = [reach([c, s]), reach([-s, c]), (top - middle[2]).max(0.004)];
    Some(ObservedCluster {
        centroid: [middle[0], middle[1], top - half[2]],
        half_extents: half,
        ..fit
    })
}

/// Parts of a point set whose gaps are wider than `link_m`.
fn connected(points: &[[f32; 3]], link_m: f32) -> Vec<Vec<[f32; 3]>> {
    let mut cells: HashMap<[i32; 3], Vec<usize>> = HashMap::new();
    for (i, p) in points.iter().enumerate() {
        let key = p.map(|v| (v / link_m).floor() as i32);
        cells.entry(key).or_default().push(i);
    }
    let mut starts: Vec<[i32; 3]> = cells.keys().copied().collect();
    starts.sort_unstable();
    let mut parts = Vec::new();
    for start in starts {
        let Some(first) = cells.remove(&start) else {
            continue;
        };
        let mut part = first;
        let mut open = vec![start];
        while let Some(k) = open.pop() {
            for i in 0..27 {
                let d = [i / 9 - 1, i / 3 % 3 - 1, i % 3 - 1];
                let next = [0, 1, 2].map(|a| k[a] + d[a]);
                if let Some(more) = cells.remove(&next) {
                    part.extend(more);
                    open.push(next);
                }
            }
        }
        parts.push(part.into_iter().map(|i| points[i]).collect());
    }
    parts
}

#[cfg(test)]
mod tests;
