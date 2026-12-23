//! How the simulated cameras are read: with their errors, and late if the sensor says so.

use crate::backend::MujocoBackend;
use crate::depth_sensor::{Capture, colour_picture};
use fulcrum_control::RobotBackend;
use fulcrum_memory::DepthPerceptionConfig;
use fulcrum_memory::eyes::{Picture, Scope, Seen};
use fulcrum_simd::{CapsuleSetSoA, DepthCameraSpec};

type Frame = (Vec<f32>, DepthCameraSpec);

/// Anything nearer to the hand camera is the hand itself (m).
const FINGERS_M: f32 = 0.125;

impl MujocoBackend {
    /// What camera number `index` reports now. Pixels nearer than `blind_m` are empty.
    fn sense(
        &self,
        cam: &str,
        (w, h): (i32, i32),
        index: usize,
        blind_m: f32,
        colour: bool,
    ) -> Option<(Frame, Vec<u8>)> {
        let mut rgba = if colour || self.sensor.clear_loss > 0.0 {
            vec![1.0; 4 * (w * h) as usize]
        } else {
            Vec::new()
        };
        let (mut depth, mut spec) = self.raycast(cam, w, h, &mut rgba)?;
        for d in depth.iter_mut().filter(|d| **d < blind_m) {
            *d = 0.0;
        }
        let now = self.state().timestamp_ns;
        let alpha: Vec<f32> = rgba.chunks_exact(4).map(|c| c[3]).collect();
        self.sensor
            .corrupt(&mut depth, &alpha, &mut spec, index, now);
        let picture = if colour {
            colour_picture(&rgba, self.sensor.seed ^ now ^ ((index as u64 + 1) << 32))
        } else {
            Vec::new()
        };
        Some(((depth, spec), picture))
    }

    pub(crate) fn sense_wrist(&self) -> Option<Frame> {
        let index = self.list_fixed_cameras().len();
        self.sense("wrist_cam", (64, 48), index, FINGERS_M, false)
            .map(|s| s.0)
    }

    /// Pictures of all fixed cameras and the arm's shape at this moment.
    fn capture(&self) -> Capture {
        let st = self.state();
        let mut robot = CapsuleSetSoA::default();
        self.forward_kinematics_capsules(&st.q, &mut robot);
        let image = self.camera;
        let (frames, mut colours): (Vec<Frame>, Vec<Vec<u8>>) = self
            .list_fixed_cameras()
            .iter()
            .enumerate()
            .filter_map(|(i, c)| self.sense(c, (image.width, image.height), i, 0.0, image.colour))
            .unzip();
        if !image.colour {
            colours.clear();
        }
        Capture {
            taken_ns: st.timestamp_ns,
            frames,
            robot,
            wrist: None,
            colours,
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

    /// What the learned eyes see in the fixed cameras' pictures; `None` without eyes or colour.
    /// The same pictures are looked at only once.
    pub(crate) fn look(
        &self,
        frames: &[Frame],
        colours: &[Vec<u8>],
        robot: &CapsuleSetSoA,
        table_z: f32,
        cfg: &DepthPerceptionConfig,
        taken_ns: u64,
    ) -> Option<Vec<Seen>> {
        let eyes = self.eyes.as_ref().filter(|_| !colours.is_empty())?;
        let mut last = self.last_look.lock().expect("no looker panics");
        if last.0 != taken_ns {
            let pictures: Vec<Picture> = frames
                .iter()
                .zip(colours)
                .map(|((depth, cam), rgb)| Picture {
                    depth,
                    rgb,
                    cam: *cam,
                })
                .collect();
            let scope = Scope {
                min: cfg.ws_min,
                max: cfg.ws_max,
                table_z,
                robot,
                robot_pad_m: cfg.robot_pad_m,
            };
            let seen = eyes
                .look(&pictures, &scope)
                .expect("camera size was checked when it was set");
            *last = (taken_ns, seen);
        }
        Some(last.1.clone())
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
