use crate::error::Result;
use crate::schema::{Interval, SceneSpec};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};

/// Sampled domain-randomization values for one physical rollout environment.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ObjectVariant {
    pub object_id: String,
    pub mass_kg: f64,
    pub friction: f64,
    pub pos_xyz: [f64; 3],
    pub quat_wxyz: [f64; 4],
    pub joint_damping: Option<(String, f64)>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SceneVariant {
    pub seed: u64,
    pub support_friction: f64,
    pub objects: Vec<ObjectVariant>,
}

/// Deterministic sampler generating realistic parameter variations from a validated `SceneSpec`.
pub struct PhysicsSweepSampler;

impl PhysicsSweepSampler {
    pub fn sample(spec: &SceneSpec, seed: u64) -> Result<SceneVariant> {
        spec.validate()?;
        let mut rng = StdRng::seed_from_u64(seed);
        let support_friction = sample_interval(&mut rng, spec.support.friction);
        let mut objects = Vec::with_capacity(spec.objects.len());

        for obj in &spec.objects {
            let mass_kg = sample_interval(&mut rng, obj.physics.mass_kg);
            let friction = sample_interval(&mut rng, obj.physics.friction);
            let jx = if obj.physics.pose_jitter_xy_m > 0.0 {
                rng.random_range(-obj.physics.pose_jitter_xy_m..=obj.physics.pose_jitter_xy_m)
            } else {
                0.0
            };
            let jy = if obj.physics.pose_jitter_xy_m > 0.0 {
                rng.random_range(-obj.physics.pose_jitter_xy_m..=obj.physics.pose_jitter_xy_m)
            } else {
                0.0
            };
            let dyaw = if obj.physics.yaw_jitter_rad > 0.0 {
                rng.random_range(-obj.physics.yaw_jitter_rad..=obj.physics.yaw_jitter_rad)
            } else {
                0.0
            };

            let pos_xyz = [obj.pos_xyz[0] + jx, obj.pos_xyz[1] + jy, obj.pos_xyz[2]];
            let quat_wxyz = compose_yaw_quat(obj.quat_wxyz, dyaw);
            let joint_damping = obj.articulation.as_ref().map(|art| {
                (
                    art.joint_name.clone(),
                    sample_interval(&mut rng, art.damping),
                )
            });

            objects.push(ObjectVariant {
                object_id: obj.id.clone(),
                mass_kg,
                friction,
                pos_xyz,
                quat_wxyz,
                joint_damping,
            });
        }

        Ok(SceneVariant {
            seed,
            support_friction,
            objects,
        })
    }
}

fn sample_interval(rng: &mut StdRng, iv: Interval) -> f64 {
    if (iv.max - iv.min).abs() <= 1e-12 {
        iv.min
    } else {
        rng.random_range(iv.min..=iv.max)
    }
}

fn compose_yaw_quat(q: [f64; 4], dyaw: f64) -> [f64; 4] {
    if dyaw.abs() <= 1e-12 {
        return q;
    }
    let half = 0.5 * dyaw;
    let cw = half.cos();
    let sz = half.sin();
    // Hamilton product q_z(dyaw) * q
    let out = [
        cw * q[0] - sz * q[3],
        cw * q[1] - sz * q[2],
        cw * q[2] + sz * q[1],
        cw * q[3] + sz * q[0],
    ];
    let norm = out.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
    [out[0] / norm, out[1] / norm, out[2] / norm, out[3] / norm]
}
