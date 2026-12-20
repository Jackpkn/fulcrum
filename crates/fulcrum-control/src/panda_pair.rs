//! Calibrated serial-chain IK and synchronized trajectories. No scene state.
mod release;
use nalgebra::{
    Isometry3 as Iso, SMatrix, SVector, Translation3, UnitQuaternion as Rot, Vector3 as V,
};
use serde::Deserialize;

pub type Joints = [f64; 7];
pub type Pose = Iso<f64>;
pub type Pair = [Pose; 2];
pub type ResultT<T> = Result<T, &'static str>;

#[derive(Deserialize)]
pub struct Frame {
    p: [f64; 3],
    q: [f64; 4],
}
impl Frame {
    fn pose(&self) -> Pose {
        let [w, x, y, z] = self.q;
        Iso::from_parts(
            Translation3::from(self.p),
            Rot::new_normalize(nalgebra::Quaternion::new(w, x, y, z)),
        )
    }
}
#[derive(Deserialize)]
#[serde(bound(
    deserialize = "[Frame;N]:Deserialize<'de>,[[f64;2];N]:Deserialize<'de>,[[f64;3];N]:Deserialize<'de>"
))]
pub struct SerialChain<const N: usize> {
    #[serde(default = "z_axes")]
    axes: [[f64; 3]; N],
    base: Frame,
    joints: [Frame; N],
    hand: Frame,
    tool: Frame,
    limits: [[f64; 2]; N],
}
fn z_axes<const N: usize>() -> [[f64; 3]; N] {
    [[0., 0., 1.]; N]
}
pub type Chain = SerialChain<7>;
impl<const N: usize> SerialChain<N> {
    pub fn frame(&self, q: &[f64; N]) -> (Pose, SMatrix<f64, 6, N>) {
        let mut pose = self.base.pose();
        let mut axes = [V::zeros(); N];
        let mut origins = axes;
        for i in 0..N {
            pose *= self.joints[i].pose();
            let axis = nalgebra::Unit::new_normalize(V::from(self.axes[i]));
            axes[i] = pose.rotation * axis.into_inner();
            origins[i] = pose.translation.vector;
            pose.rotation *= Rot::from_axis_angle(&axis, q[i]);
        }
        pose = pose * self.hand.pose() * self.tool.pose();
        let mut jac = SMatrix::<f64, 6, N>::zeros();
        for i in 0..N {
            jac.fixed_view_mut::<3, 1>(0, i)
                .copy_from(&axes[i].cross(&(pose.translation.vector - origins[i])));
            jac.fixed_view_mut::<3, 1>(3, i).copy_from(&axes[i]);
        }
        (pose, jac)
    }
    pub fn solve(&self, mut q: [f64; N], target: &Pose) -> ResultT<[f64; N]> {
        if self
            .axes
            .iter()
            .any(|a| !a.iter().all(|x| x.is_finite()) || V::from(*a).norm() < 1e-8)
        {
            return Err("invalid joint axis");
        }
        for _ in 0..45 {
            let (pose, j) = self.frame(&q);
            let pos = target.translation.vector - pose.translation.vector;
            let rot = (target.rotation * pose.rotation.inverse()).scaled_axis();
            if pos.norm() < 0.00006 && rot.norm() < 0.00035 {
                return Ok(q);
            }
            let e = SVector::<f64, 6>::new(pos.x, pos.y, pos.z, rot.x, rot.y, rot.z);
            let normal = j * j.transpose() + SMatrix::<f64, 6, 6>::identity() * 0.00004;
            let step = j.transpose() * normal.lu().solve(&e).ok_or("singular")?;
            for k in 0..N {
                let [lo, hi] = self.limits[k];
                q[k] = (q[k] + step[k].clamp(-0.095, 0.095)).clamp(lo + 0.012, hi - 0.012);
            }
        }
        Err("outside joint workspace")
    }
}

pub struct PairedChains<const N: usize> {
    pub chains: [SerialChain<N>; 2],
}
pub type Robot = PairedChains<7>;
impl<const N: usize> PairedChains<N> {
    pub fn fk(&self, q: &[[f64; N]; 2]) -> Pair {
        std::array::from_fn(|i| self.chains[i].frame(&q[i]).0)
    }
    /// Precompute synchronized samples. Every target is checked before execution.
    pub fn trajectory(
        &self,
        start: [[f64; N]; 2],
        end: Pair,
        arc: [f64; 2],
        speed: f64,
    ) -> ResultT<Vec<[[f64; N]; 2]>> {
        if !speed.is_finite() || speed <= 0. || arc.iter().any(|z| !z.is_finite()) {
            return Err("invalid speed or arc");
        }
        for (chain, q) in self.chains.iter().zip(&start) {
            if chain
                .limits
                .iter()
                .zip(q)
                .any(|([lo, hi], a)| !(*lo..=*hi).contains(a) || hi - lo < 0.024)
            {
                return Err("invalid joint input");
            }
        }
        let origin = self.fk(&start);
        let mut seconds = 0.22_f64;
        for i in 0..2 {
            let linear = (end[i].translation.vector - origin[i].translation.vector).norm();
            let angle = origin[i].rotation.angle_to(&end[i].rotation);
            seconds = seconds
                .max(1.8 * (linear + arc[i].abs()) / speed)
                .max(1.7 * angle / 1.35);
        }
        if !seconds.is_finite() || seconds > 12. {
            return Err("excess motion");
        }
        let mut n = (seconds * 100.).ceil() as usize;
        for _ in 0..3 {
            let mut q = start;
            let mut out = Vec::with_capacity(n);
            let mut rate = 0.0_f64;
            for k in 1..=n {
                let t = k as f64 / n as f64;
                let a = t * t * t * (10. + t * (-15. + 6. * t));
                for i in 0..2 {
                    let mut target = origin[i].lerp_slerp(&end[i], a);
                    target.translation.z += arc[i] * (std::f64::consts::PI * a).sin();
                    let next = self.chains[i].solve(q[i], &target)?;
                    for j in 0..N {
                        rate = rate.max((next[j] - q[i][j]).abs() * 100.);
                    }
                    q[i] = next;
                }
                out.push(q);
            }
            if rate <= 1.95 {
                return Ok(out);
            }
            n = (n as f64 * rate / 1.8).ceil() as usize;
            if n > 1550 {
                break;
            }
        }
        Err("joint rate limit")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn frame(x: f64) -> Frame {
        Frame {
            p: [x, 0., 0.],
            q: [1., 0., 0., 0.],
        }
    }
    fn planar() -> Chain {
        Chain {
            axes: z_axes(),
            base: frame(0.),
            joints: std::array::from_fn(|_| frame(0.05)),
            hand: frame(0.08),
            tool: frame(0.04),
            limits: [[-2.9, 2.9]; 7],
        }
    }
    #[test]
    fn jacobian_predicts_link_motion() {
        let c = planar();
        let q = [0.3; 7];
        let (pose, j) = c.frame(&q);
        for i in 0..7 {
            let mut v = q;
            v[i] += 1e-6;
            let delta = (c.frame(&v).0.translation.vector - pose.translation.vector) / 1e-6;
            assert!((delta - j.fixed_view::<3, 1>(0, i)).norm() < 1e-5);
        }
    }
    #[test]
    fn samples_follow_both_tools() {
        let r = Robot {
            chains: [planar(), planar()],
        };
        let q = [[0.3; 7], [-0.3; 7]];
        let target = r.fk(&[[0.35; 7], [-0.35; 7]]);
        let path = r.trajectory(q, target, [0.; 2], 0.2).unwrap();
        let mut last = q;
        for sample in path {
            assert!(
                sample
                    .iter()
                    .flatten()
                    .zip(last.iter().flatten())
                    .all(|(a, b)| (a - b).abs() <= 0.01951)
            );
            last = sample;
        }
        for (final_pose, goal) in r.fk(&last).iter().zip(target) {
            assert!((final_pose.translation.vector - goal.translation.vector).norm() < 0.00007);
        }
    }
    #[test]
    fn unreachable_or_invalid_rejects_whole_path() {
        let r = Robot {
            chains: [planar(), planar()],
        };
        let q = [[0.1; 7]; 2];
        let mut goal = r.fk(&q);
        assert!(r.trajectory(q, goal, [0.; 2], 0.).is_err());
        goal[1].translation.z += 0.1;
        assert!(r.trajectory(q, goal, [0.; 2], 0.2).is_err());
    }

    #[test]
    fn different_joint_count_and_mixed_axes() {
        let make = || SerialChain::<6> {
            base: frame(0.),
            joints: std::array::from_fn(|_| frame(0.07)),
            hand: frame(0.03),
            tool: frame(0.02),
            limits: [[-2., 2.]; 6],
            axes: [
                [0., 0., 1.],
                [0., 1., 0.],
                [0., 1., 0.],
                [1., 0., 0.],
                [0., 1., 0.],
                [1., 0., 0.],
            ],
        };
        let r = PairedChains {
            chains: [make(), make()],
        };
        let q = [[0.1, 0.5, -0.8, 0.5, 0.4, -0.3]; 2];
        let mut end = q;
        end[0][0] += 0.03;
        end[1][1] -= 0.02;
        let target = r.fk(&end);
        let path = r.trajectory(q, target, [0.; 2], 0.2).unwrap();
        for (act, goal) in r.fk(path.last().unwrap()).iter().zip(target) {
            assert!((act.translation.vector - goal.translation.vector).norm() < 0.00007);
        }
    }

    #[test]
    fn samples_with_rotated_target_rotation() {
        let make = || Chain {
            base: frame(0.),
            joints: std::array::from_fn(|_| frame(0.08)),
            hand: frame(0.04),
            tool: frame(0.03),
            limits: [[-2.9, 2.9]; 7],
            axes: [
                [0., 0., 1.],
                [0., 1., 0.],
                [0., 0., 1.],
                [0., 1., 0.],
                [0., 0., 1.],
                [0., 1., 0.],
                [0., 0., 1.],
            ],
        };
        let r = Robot {
            chains: [make(), make()],
        };
        let q = [[0.1, -0.5, 0.1, -1.2, 0.1, 0.8, 0.2]; 2];
        let mut q_goal = q;
        q_goal[1][4] += 0.6;
        q_goal[1][5] += std::f64::consts::FRAC_PI_2;
        q_goal[1][6] -= 0.4;
        let target = r.fk(&q_goal);
        assert!(target[1].rotation.angle_to(&r.fk(&q)[1].rotation) > 1.2);
        let path = r.trajectory(q, target, [0.; 2], 0.5).unwrap();
        let mut last = q;
        for sample in &path {
            assert!(
                sample
                    .iter()
                    .flatten()
                    .zip(last.iter().flatten())
                    .all(|(a, b)| (a - b).abs() <= 0.01951)
            );
            last = *sample;
        }
        for (act, goal) in r.fk(path.last().unwrap()).iter().zip(target) {
            assert!((act.translation.vector - goal.translation.vector).norm() < 0.0001);
            assert!(act.rotation.angle_to(&goal.rotation) < 0.0005);
        }
    }
}
