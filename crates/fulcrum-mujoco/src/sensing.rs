//! How the simulated cameras are read: with their errors, and late if the sensor says so.

use crate::backend::MujocoBackend;
use crate::depth_sensor::Capture;
use fulcrum_control::RobotBackend;
use fulcrum_simd::{CapsuleSetSoA, DepthCameraSpec};

type Frame = (Vec<f32>, DepthCameraSpec);

/// Anything nearer to the hand camera is the hand itself (m).
const FINGERS_M: f32 = 0.125;

impl MujocoBackend {
    /// What camera number `index` reports now. Pixels nearer than `blind_m` are empty.
    fn sense(&self, cam: &str, (w, h): (i32, i32), index: usize, blind_m: f32) -> Option<Frame> {
        let mut alpha = if self.sensor.clear_loss > 0.0 {
            vec![1.0; (w * h) as usize]
        } else {
            Vec::new()
        };
        let (mut depth, mut spec) = self.raycast(cam, w, h, &mut alpha)?;
        for d in depth.iter_mut().filter(|d| **d < blind_m) {
            *d = 0.0;
        }
        let now = self.state().timestamp_ns;
        self.sensor
            .corrupt(&mut depth, &alpha, &mut spec, index, now);
        Some((depth, spec))
    }

    pub(crate) fn sense_wrist(&self) -> Option<Frame> {
        let index = self.list_fixed_cameras().len();
        self.sense("wrist_cam", (64, 48), index, FINGERS_M)
    }

    /// Pictures of all fixed cameras and the arm's shape at this moment.
    fn capture(&self) -> Capture {
        let st = self.state();
        let mut robot = CapsuleSetSoA::default();
        self.forward_kinematics_capsules(&st.q, &mut robot);
        let frames = self
            .list_fixed_cameras()
            .iter()
            .enumerate()
            .filter_map(|(i, c)| self.sense(c, (96, 72), i, 0.0))
            .collect();
        Capture {
            taken_ns: st.timestamp_ns,
            frames,
            robot,
            wrist: None,
        }
    }

    fn delay_ns(&self) -> u64 {
        (self.sensor.delay_s.max(0.0) * 1e9) as u64
    }

    /// The newest pictures the controller can have. Without a delay the scene is seen as it is now, and the
    /// hand camera is read only when it is needed.
    pub(crate) fn newest_capture(&self) -> Capture {
        let delay = self.delay_ns();
        let arrived = self.stream.delivered(self.state().timestamp_ns, delay);
        match arrived.filter(|_| delay > 0) {
            Some(c) => c.clone(),
            None => self.capture(),
        }
    }

    /// Late cameras keep taking pictures while the robot moves.
    pub(crate) fn stream_cameras(&mut self) {
        let (delay, now) = (self.delay_ns(), self.state().timestamp_ns);
        if delay > 0 && self.stream.due(now, self.sensor.rate_hz) {
            let shot = Capture {
                wrist: self.sense_wrist(),
                ..self.capture()
            };
            self.stream.push(shot);
            self.stream.trim(now, delay);
        }
    }
}
