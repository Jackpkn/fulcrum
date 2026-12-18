//! Sensor-level paired reach. Input is robot calibration, encoder readings and tool goals.
use fulcrum_control::panda_pair::{Chain, Joints, Robot};
use serde::Deserialize;
use std::io;
#[derive(Deserialize)]
struct Request {
    chains: [Chain; 2],
    q: [Joints; 2],
    goals: [[f64; 3]; 2],
    arc: [f64; 2],
    speed: f64,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let req: Request = serde_json::from_reader(io::stdin())?;
    let robot = Robot { chains: req.chains };
    let mut targets = robot.fk(&req.q);
    for (pose, xyz) in targets.iter_mut().zip(req.goals) {
        pose.translation.vector.copy_from_slice(&xyz);
    }
    let result = robot.trajectory(req.q, targets, req.arc, req.speed);
    serde_json::to_writer(io::stdout(), &result)?;
    Ok(())
}
