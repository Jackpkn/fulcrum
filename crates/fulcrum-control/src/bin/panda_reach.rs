//! Sensor-level paired reach. Input is robot calibration, encoder readings and tool goals.
use fulcrum_control::panda_pair::{Chain, Joints, Robot};
use nalgebra::{Quaternion, UnitQuaternion};
use serde::Deserialize;
use std::io;
#[derive(Deserialize)]
struct Request {
    chains: [Chain; 2],
    q: [Joints; 2],
    goals: [[f64; 3]; 2],
    #[serde(default)]
    quats: Option<[[f64; 4]; 2]>,
    arc: [f64; 2],
    speed: f64,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let req: Request = serde_json::from_reader(io::stdin())?;
    let robot = Robot { chains: req.chains };
    let mut targets = robot.fk(&req.q);
    for (i, (pose, xyz)) in targets.iter_mut().zip(req.goals).enumerate() {
        pose.translation.vector.copy_from_slice(&xyz);
        if let Some(qs) = req.quats {
            let [w, x, y, z] = qs[i];
            let q = Quaternion::new(w, x, y, z);
            if !q.coords.iter().all(|v| v.is_finite()) || q.norm() < 1e-8 {
                return Err("invalid target quaternion".into());
            }
            pose.rotation = UnitQuaternion::new_normalize(q);
        }
    }
    let result = robot.trajectory(req.q, targets, req.arc, req.speed);
    serde_json::to_writer(io::stdout(), &result)?;
    Ok(())
}
