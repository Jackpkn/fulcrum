//! Multi-robot MuJoCo MJCF workcell builder:
//!   - `RobotPreset::FrankaPanda`: Real official 7-DoF Franka Emika Panda Menagerie robot
//!     with all 67 STL/OBJ meshes, real inertias, wrist flange, wide hand housing, and fingers.
//!   - `RobotPreset::Ur6Dof`: True 6-DoF industrial arm (zero null-space DoF) proving DOF-generic control.
//!   - `RobotPreset::Capsule7Dof`: Lightweight self-contained 7-DoF arm (zero mesh dependency).

use crate::scene_extras::{SceneExtras, build_extras_xml};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RobotPreset {
    FrankaPanda,
    Ur6Dof,
    Capsule7Dof,
}

/// Primitive used for an object's collision + visual geometry. `half_extents` is always the
/// object's axis-aligned bounding box; each shape reads its dimensions from it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ObjectShape {
    #[default]
    Box,
    /// Radius `half_extents[0]` (orange, apple, ball).
    Sphere,
    /// Upright: radius `half_extents[0]`, half height `half_extents[2]` (can, mug, plate, puck).
    Cylinder,
    /// Lying along local x: radius `half_extents[2]`, total half length `half_extents[0]`
    /// (banana-like elongated produce, marker, bottle on its side).
    Capsule,
}

impl ObjectShape {
    /// MuJoCo `type` and `size` attribute values for a body-centered geom.
    fn geom(self, he: [f64; 3]) -> (&'static str, String, &'static str) {
        match self {
            Self::Box => ("box", format!("{:.4} {:.4} {:.4}", he[0], he[1], he[2]), ""),
            Self::Sphere => ("sphere", format!("{:.4}", he[0]), ""),
            Self::Cylinder => ("cylinder", format!("{:.4} {:.4}", he[0], he[2]), ""),
            Self::Capsule => (
                "capsule",
                format!("{:.4} {:.4}", he[2], (he[0] - he[2]).max(0.001)),
                r#" euler="0 1.5708 0""#,
            ),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SceneObjectSpec {
    pub name: String,
    pub pos: [f64; 3],
    pub half_extents: [f64; 3],
    pub mass_kg: f64,
    pub rgba: [f32; 4],
    pub shape: ObjectShape,
    /// Center of mass relative to the geometric center, body frame (m). Invisible to every camera:
    /// a half-full crate, a hammer, a loaded tray.
    pub com_offset: [f64; 3],
}

impl SceneObjectSpec {
    /// Explicit `<inertial>` for an unevenly loaded object; empty when the load is uniform.
    fn inertial_xml(&self) -> String {
        let c = self.com_offset;
        if c == [0.0; 3] {
            return String::new();
        }
        let [x2, y2, z2] = self.half_extents.map(|h| h * h);
        let k = self.mass_kg / 3.0;
        format!(
            r#"
      <inertial mass="{:.4}" pos="{:.4} {:.4} {:.4}" diaginertia="{:.4e} {:.4e} {:.4e}"/>"#,
            self.mass_kg,
            c[0],
            c[1],
            c[2],
            k * (y2 + z2),
            k * (x2 + z2),
            k * (x2 + y2),
        )
    }
}

pub fn default_home_q(preset: RobotPreset) -> Vec<f64> {
    match preset {
        RobotPreset::FrankaPanda => vec![0.0, -0.35, 0.0, -2.15, 0.0, 1.80, 0.7854],
        RobotPreset::Ur6Dof => vec![0.0, -1.15, 1.95, 0.77, 0.0, 0.0],
        RobotPreset::Capsule7Dof => vec![0.0, 0.25, 0.0, -1.85, 0.0, 1.04, 0.0],
    }
}

pub fn panda_mesh_dir() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let cand = manifest_dir
        .parent()?
        .parent()?
        .join("assets")
        .join("franka_emika_panda")
        .join("assets");
    if cand.is_dir() { Some(cand) } else { None }
}

fn build_objects_xml(objects: &[SceneObjectSpec], yaws_rad: &[f64]) -> String {
    let mut obj_xml = String::new();
    for (i, o) in objects.iter().enumerate() {
        let yaw = yaws_rad.get(i).copied().unwrap_or(0.0);
        let qw = (0.5 * yaw).cos();
        let qz = (0.5 * yaw).sin();
        let (geom_type, size, orient) = o.shape.geom(o.half_extents);
        obj_xml.push_str(&format!(
            r#"    <body name="obj_{name}" pos="{x:.4} {y:.4} {z:.4}" quat="{qw:.5} 0 0 {qz:.5}">
      <freejoint name="free_{name}"/>{inertial}
      <geom name="geom_{name}" type="{geom_type}" size="{size}"{orient} mass="{m:.4}"
            friction="1.1 0.02 0.002" condim="4" rgba="{r:.2} {g:.2} {b:.2} {a:.2}"/>
    </body>
"#,
            name = o.name,
            inertial = o.inertial_xml(),
            x = o.pos[0],
            y = o.pos[1],
            z = o.pos[2],
            m = o.mass_kg,
            r = o.rgba[0],
            g = o.rgba[1],
            b = o.rgba[2],
            a = o.rgba[3],
        ));
    }
    obj_xml
}

/// MJCF pieces added to the Panda workcell. Every piece is plain XML for its section.
#[derive(Clone, Debug, Default)]
pub struct SceneParts {
    pub bodies: String,
    pub constraints: String,
    pub actuators: String,
}

impl SceneParts {
    pub fn add_objects(&mut self, objects: &[SceneObjectSpec], yaws_rad: &[f64]) {
        self.bodies.push_str(&build_objects_xml(objects, yaws_rad));
    }

    pub(crate) fn panda_xml(&self, dt_s: f64) -> Result<String, String> {
        let dir = panda_mesh_dir().ok_or("the Panda meshes are missing")?;
        let xml = build_franka_panda_xml(&dir.to_string_lossy(), &self.bodies, dt_s);
        Ok(xml
            .replacen(
                "  </equality>",
                &format!("{}  </equality>", self.constraints),
                1,
            )
            .replacen(
                "  </actuator>",
                &format!("{}  </actuator>", self.actuators),
                1,
            ))
    }
}

pub fn build_workcell_xml(objects: &[SceneObjectSpec], dt_s: f64) -> String {
    build_workcell_xml_full(
        RobotPreset::FrankaPanda,
        objects,
        &[],
        &SceneExtras::default(),
        dt_s,
    )
}

pub fn build_workcell_xml_for(
    preset: RobotPreset,
    objects: &[SceneObjectSpec],
    dt_s: f64,
) -> String {
    build_workcell_xml_full(preset, objects, &[], &SceneExtras::default(), dt_s)
}

pub fn build_workcell_xml_full(
    preset: RobotPreset,
    objects: &[SceneObjectSpec],
    yaws_rad: &[f64],
    extras: &SceneExtras,
    dt_s: f64,
) -> String {
    let mut props_xml = build_objects_xml(objects, yaws_rad);
    props_xml.push_str(&build_extras_xml(extras));
    match preset {
        RobotPreset::FrankaPanda => {
            if let Some(dir) = panda_mesh_dir() {
                build_franka_panda_xml(&dir.to_string_lossy(), &props_xml, dt_s)
            } else {
                build_capsule_7dof_xml(&props_xml, dt_s)
            }
        }
        RobotPreset::Ur6Dof => build_ur_6dof_xml(&props_xml, dt_s),
        RobotPreset::Capsule7Dof => build_capsule_7dof_xml(&props_xml, dt_s),
    }
}

fn build_franka_panda_xml(meshdir: &str, obj_xml: &str, dt_s: f64) -> String {
    format!(
        r#"<mujoco model="fulcrum_franka_panda">
  <compiler angle="radian" meshdir="{meshdir}" autolimits="true"/>
  <option timestep="{dt_s:.6}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10"/>

  <default>
    <default class="panda">
      <material specular="0.45" shininess="0.3"/>
      <joint armature="0.06" damping="0.8" axis="0 0 1" range="-2.8973 2.8973"/>
      <default class="panda/visual">
        <geom type="mesh" contype="0" conaffinity="0" group="2"/>
      </default>
      <default class="panda/collision">
        <geom type="mesh" contype="0" conaffinity="0" group="3"/>
      </default>
      <default class="finger">
        <joint axis="0 1 0" type="slide" range="0 0.04" armature="0.01" damping="1.8"/>
      </default>
    </default>
    <geom solref="0.005 1.0" solimp="0.95 0.99 0.001"/>
  </default>

  <asset>
    <material class="panda" name="white" rgba="0.96 0.96 0.97 1"/>
    <material class="panda" name="off_white" rgba="0.88 0.90 0.92 1"/>
    <material class="panda" name="black" rgba="0.22 0.23 0.25 1"/>
    <material class="panda" name="green" rgba="0.1 0.85 0.2 1"/>
    <material class="panda" name="light_blue" rgba="0.04 0.54 0.78 1"/>

    <mesh name="link0_c" file="link0.stl"/>
    <mesh name="link1_c" file="link1.stl"/>
    <mesh name="link2_c" file="link2.stl"/>
    <mesh name="link3_c" file="link3.stl"/>
    <mesh name="link4_c" file="link4.stl"/>
    <mesh name="link5_c0" file="link5_collision_0.obj"/>
    <mesh name="link5_c1" file="link5_collision_1.obj"/>
    <mesh name="link5_c2" file="link5_collision_2.obj"/>
    <mesh name="link6_c" file="link6.stl"/>
    <mesh name="link7_c" file="link7.stl"/>
    <mesh name="hand_c" file="hand.stl"/>

    <mesh file="link0_0.obj"/><mesh file="link0_1.obj"/><mesh file="link0_2.obj"/>
    <mesh file="link0_3.obj"/><mesh file="link0_4.obj"/><mesh file="link0_5.obj"/>
    <mesh file="link0_7.obj"/><mesh file="link0_8.obj"/><mesh file="link0_9.obj"/>
    <mesh file="link0_10.obj"/><mesh file="link0_11.obj"/>
    <mesh file="link1.obj"/><mesh file="link2.obj"/>
    <mesh file="link3_0.obj"/><mesh file="link3_1.obj"/><mesh file="link3_2.obj"/><mesh file="link3_3.obj"/>
    <mesh file="link4_0.obj"/><mesh file="link4_1.obj"/><mesh file="link4_2.obj"/><mesh file="link4_3.obj"/>
    <mesh file="link5_0.obj"/><mesh file="link5_1.obj"/><mesh file="link5_2.obj"/>
    <mesh file="link6_0.obj"/><mesh file="link6_1.obj"/><mesh file="link6_2.obj"/><mesh file="link6_3.obj"/>
    <mesh file="link6_4.obj"/><mesh file="link6_5.obj"/><mesh file="link6_6.obj"/><mesh file="link6_7.obj"/>
    <mesh file="link6_8.obj"/><mesh file="link6_9.obj"/><mesh file="link6_10.obj"/><mesh file="link6_11.obj"/>
    <mesh file="link6_12.obj"/><mesh file="link6_13.obj"/><mesh file="link6_14.obj"/><mesh file="link6_15.obj"/>
    <mesh file="link6_16.obj"/>
    <mesh file="link7_0.obj"/><mesh file="link7_1.obj"/><mesh file="link7_2.obj"/><mesh file="link7_3.obj"/>
    <mesh file="link7_4.obj"/><mesh file="link7_5.obj"/><mesh file="link7_6.obj"/><mesh file="link7_7.obj"/>
    <mesh file="hand_0.obj"/><mesh file="hand_1.obj"/><mesh file="hand_2.obj"/><mesh file="hand_3.obj"/>
    <mesh file="hand_4.obj"/>
    <mesh file="finger_0.obj"/><mesh file="finger_1.obj"/>
  </asset>

  <worldbody>
    <light pos="0.50 0.0 1.8" dir="0 0 -1" directional="true"/>
    <camera name="overhead_cam" pos="0.72 0.00 1.24" mode="fixed" fovy="46" xyaxes="0 1 0 -0.985 0 0.172"/>
    <camera name="front_cam" pos="1.05 0.00 0.68" mode="fixed" fovy="46" xyaxes="0 1 0 -0.68 0 0.733"/>
    <geom name="table" type="plane" size="2.0 2.0 0.05" pos="0 0 0" friction="0.9 0.01 0.001" rgba="0.86 0.88 0.90 1"/>

    <body name="link0" pos="0 0 0" childclass="panda">
      <inertial mass="0.629769" pos="-0.041018 -0.00014 0.049974"
                fullinertia="0.00315 0.00388 0.004285 8.2904e-7 0.00015 8.2299e-6"/>
      <geom mesh="link0_0" material="off_white" class="panda/visual"/>
      <geom mesh="link0_1" material="black" class="panda/visual"/>
      <geom mesh="link0_2" material="off_white" class="panda/visual"/>
      <geom mesh="link0_3" material="black" class="panda/visual"/>
      <geom mesh="link0_4" material="off_white" class="panda/visual"/>
      <geom mesh="link0_5" material="black" class="panda/visual"/>
      <geom mesh="link0_7" material="white" class="panda/visual"/>
      <geom mesh="link0_8" material="white" class="panda/visual"/>
      <geom mesh="link0_9" material="black" class="panda/visual"/>
      <geom mesh="link0_10" material="off_white" class="panda/visual"/>
      <geom mesh="link0_11" material="white" class="panda/visual"/>
      <geom name="link0_col" mesh="link0_c" class="panda/collision"/>
      <body name="link1" pos="0 0 0.333">
        <inertial mass="4.970684" pos="0.003875 0.002081 -0.04762"
                  fullinertia="0.70337 0.70661 0.009117 -0.000139 0.006772 0.019169"/>
        <joint name="joint1"/>
        <geom material="white" mesh="link1" class="panda/visual"/>
        <geom name="link1_col" mesh="link1_c" class="panda/collision"/>
        <body name="link2" quat="1 -1 0 0">
          <inertial mass="0.646926" pos="-0.003141 -0.02872 0.003495"
                    fullinertia="0.007962 0.02811 0.025995 -0.003925 0.010254 0.000704"/>
          <joint name="joint2" range="-1.7628 1.7628"/>
          <geom material="white" mesh="link2" class="panda/visual"/>
          <geom name="link2_col" mesh="link2_c" class="panda/collision"/>
          <body name="link3" pos="0 -0.316 0" quat="1 1 0 0">
            <joint name="joint3"/>
            <inertial mass="3.228604" pos="0.027518 0.039252 -0.066502"
                      fullinertia="0.037242 0.036155 0.01083 -0.004761 -0.011396 -0.012805"/>
            <geom mesh="link3_0" material="white" class="panda/visual"/>
            <geom mesh="link3_1" material="white" class="panda/visual"/>
            <geom mesh="link3_2" material="white" class="panda/visual"/>
            <geom mesh="link3_3" material="black" class="panda/visual"/>
            <geom name="link3_col" mesh="link3_c" class="panda/collision"/>
            <body name="link4" pos="0.0825 0 0" quat="1 1 0 0">
              <inertial mass="3.587895" pos="-0.05317 0.104419 0.027454"
                        fullinertia="0.025853 0.019552 0.028323 0.007796 -0.001332 0.008641"/>
              <joint name="joint4" range="-3.0718 -0.0698"/>
              <geom mesh="link4_0" material="white" class="panda/visual"/>
              <geom mesh="link4_1" material="white" class="panda/visual"/>
              <geom mesh="link4_2" material="black" class="panda/visual"/>
              <geom mesh="link4_3" material="white" class="panda/visual"/>
              <geom name="link4_col" mesh="link4_c" class="panda/collision"/>
              <body name="link5" pos="-0.0825 0.384 0" quat="1 -1 0 0">
                <inertial mass="1.225946" pos="-0.011953 0.041065 -0.038437"
                          fullinertia="0.035549 0.029474 0.008627 -0.002117 -0.004037 0.000229"/>
                <joint name="joint5"/>
                <geom mesh="link5_0" material="black" class="panda/visual"/>
                <geom mesh="link5_1" material="white" class="panda/visual"/>
                <geom mesh="link5_2" material="white" class="panda/visual"/>
                <geom name="link5_upper" mesh="link5_c0" class="panda/collision"/>
                <geom name="link5_mid" mesh="link5_c1" class="panda/collision"/>
                <geom name="link5_lower" mesh="link5_c2" class="panda/collision"/>
                <body name="link6" quat="1 1 0 0">
                  <inertial mass="1.666555" pos="0.060149 -0.014117 -0.010517"
                            fullinertia="0.001964 0.004354 0.005433 0.000109 -0.001158 0.000341"/>
                  <joint name="joint6" range="-0.0175 3.7525"/>
                  <geom mesh="link6_0" material="off_white" class="panda/visual"/>
                  <geom mesh="link6_1" material="white" class="panda/visual"/>
                  <geom mesh="link6_2" material="black" class="panda/visual"/>
                  <geom mesh="link6_3" material="white" class="panda/visual"/>
                  <geom mesh="link6_4" material="white" class="panda/visual"/>
                  <geom mesh="link6_5" material="white" class="panda/visual"/>
                  <geom mesh="link6_6" material="white" class="panda/visual"/>
                  <geom mesh="link6_7" material="light_blue" class="panda/visual"/>
                  <geom mesh="link6_8" material="light_blue" class="panda/visual"/>
                  <geom mesh="link6_9" material="black" class="panda/visual"/>
                  <geom mesh="link6_10" material="black" class="panda/visual"/>
                  <geom mesh="link6_11" material="white" class="panda/visual"/>
                  <geom mesh="link6_12" material="green" class="panda/visual"/>
                  <geom mesh="link6_13" material="white" class="panda/visual"/>
                  <geom mesh="link6_14" material="black" class="panda/visual"/>
                  <geom mesh="link6_15" material="black" class="panda/visual"/>
                  <geom mesh="link6_16" material="white" class="panda/visual"/>
                  <geom name="wrist_link6" mesh="link6_c" class="panda/collision"/>
                  <body name="link7" pos="0.088 0 0" quat="1 1 0 0">
                    <inertial mass="0.735522" pos="0.010517 -0.004252 0.061597"
                              fullinertia="0.012516 0.010027 0.004815 -0.000428 -0.001196 -0.000741"/>
                    <joint name="joint7"/>
                    <geom mesh="link7_0" material="white" class="panda/visual"/>
                    <geom mesh="link7_1" material="black" class="panda/visual"/>
                    <geom mesh="link7_2" material="black" class="panda/visual"/>
                    <geom mesh="link7_3" material="black" class="panda/visual"/>
                    <geom mesh="link7_4" material="black" class="panda/visual"/>
                    <geom mesh="link7_5" material="black" class="panda/visual"/>
                    <geom mesh="link7_6" material="black" class="panda/visual"/>
                    <geom mesh="link7_7" material="white" class="panda/visual"/>
                    <geom name="wrist_upper_link7" mesh="link7_c" class="panda/collision"/>
                    <body name="hand" pos="0 0 0.107" quat="0.9238795 0 0 -0.3826834">
                      <inertial mass="0.73" pos="-0.01 0 0.03" diaginertia="0.001 0.0025 0.0017"/>
                      <geom mesh="hand_0" material="off_white" class="panda/visual"/>
                      <geom mesh="hand_1" material="black" class="panda/visual"/>
                      <geom mesh="hand_2" material="black" class="panda/visual"/>
                      <geom mesh="hand_3" material="white" class="panda/visual"/>
                      <geom mesh="hand_4" material="off_white" class="panda/visual"/>
                      <geom name="hand_palm_housing" mesh="hand_c" class="panda/collision"/>
                      <site name="ee_tip" pos="0 0 0.103" size="0.006" rgba="0.1 0.8 1.0 0.45"/>
                      <camera name="wrist_cam" pos="0.052 0 0.028" mode="fixed" fovy="62" xyaxes="0 1 0 0.985 0 0.17"/>
                      <body name="left_finger" pos="0 0 0.0584">
                        <inertial mass="0.03" pos="0 0.005 0.03" diaginertia="2.4e-6 2.4e-6 1.0e-6"/>
                        <joint name="finger_joint1" class="finger"/>
                        <geom mesh="finger_0" material="off_white" class="panda/visual"/>
                        <geom mesh="finger_1" material="black" class="panda/visual"/>
                        <geom name="left_finger_pad" type="box" size="0.011 0.005 0.022" pos="0 0.005 0.042"
                              condim="4" friction="2.2 0.04 0.005" rgba="0.20 0.22 0.25 1" group="1"/>
                      </body>
                      <body name="right_finger" pos="0 0 0.0584" quat="0 0 0 1">
                        <inertial mass="0.03" pos="0 0.005 0.03" diaginertia="2.4e-6 2.4e-6 1.0e-6"/>
                        <joint name="finger_joint2" class="finger"/>
                        <geom mesh="finger_0" material="off_white" class="panda/visual"/>
                        <geom mesh="finger_1" material="black" class="panda/visual"/>
                        <geom name="right_finger_pad" type="box" size="0.011 0.005 0.022" pos="0 0.005 0.042"
                              condim="4" friction="2.2 0.04 0.005" rgba="0.20 0.22 0.25 1" group="1"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

{obj_xml}  </worldbody>

  <tendon>
    <fixed name="split">
      <joint joint="finger_joint1" coef="0.5"/>
      <joint joint="finger_joint2" coef="0.5"/>
    </fixed>
  </tendon>
  <equality>
    <joint joint1="finger_joint1" joint2="finger_joint2" polycoef="0 1 0 0 0"/>
  </equality>
  <actuator>
    <motor name="tau1" joint="joint1" ctrlrange="-87 87"/>
    <motor name="tau2" joint="joint2" ctrlrange="-87 87"/>
    <motor name="tau3" joint="joint3" ctrlrange="-87 87"/>
    <motor name="tau4" joint="joint4" ctrlrange="-87 87"/>
    <motor name="tau5" joint="joint5" ctrlrange="-12 12"/>
    <motor name="tau6" joint="joint6" ctrlrange="-12 12"/>
    <motor name="tau7" joint="joint7" ctrlrange="-12 12"/>
    <position name="grip_act" tendon="split" kp="650" kv="28" ctrlrange="0.0 0.04" forcerange="-80 80"/>
  </actuator>
</mujoco>"#
    )
}

fn build_ur_6dof_xml(obj_xml: &str, dt_s: f64) -> String {
    format!(
        r#"<mujoco model="fulcrum_6dof_industrial">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{dt_s:.6}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <default>
    <joint damping="1.0" armature="0.06"/>
    <geom solref="0.005 1.0" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <light pos="0.5 0.0 1.8" dir="0 0 -1"/>
    <camera name="overhead_cam" pos="0.72 0.00 1.24" mode="fixed" fovy="46" xyaxes="0 1 0 -0.985 0 0.172"/>
    <camera name="front_cam" pos="1.05 0.00 0.68" mode="fixed" fovy="46" xyaxes="0 1 0 -0.68 0 0.733"/>
    <geom name="table" type="plane" size="2.0 2.0 0.05" pos="0 0 0" friction="0.9 0.01 0.001" rgba="0.88 0.89 0.91 1"/>

    <body name="base_link" pos="0 0 0">
      <geom name="base_col" type="cylinder" size="0.065 0.08" pos="0 0 0.08" mass="3.0" contype="0" conaffinity="0" rgba="0.22 0.24 0.28 1"/>
      <body name="shoulder_link" pos="0 0 0.163">
        <joint name="shoulder_pan" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
        <geom name="shoulder_col" type="capsule" fromto="0 0 -0.05 0 0 0.06" size="0.052" mass="2.2" contype="0" conaffinity="0"/>
        <body name="upper_arm_link" pos="0 0 0">
          <joint name="shoulder_lift" type="hinge" axis="0 1 0" range="-2.85 -0.10"/>
          <geom name="upper_arm_col" type="capsule" fromto="0 0 0 0.425 0 0" size="0.045" mass="2.5" contype="0" conaffinity="0"/>
          <body name="forearm_link" pos="0.425 0 0">
            <joint name="elbow_joint" type="hinge" axis="0 1 0" range="0.15 2.95"/>
            <geom name="forearm_col" type="capsule" fromto="0 0 0 0.392 0 0" size="0.038" mass="1.8" contype="0" conaffinity="0"/>
            <body name="wrist_1_link" pos="0.392 0 0">
              <joint name="wrist_1" type="hinge" axis="0 1 0" range="-3.14 3.14"/>
              <geom name="wrist_1_col" type="cylinder" size="0.034 0.040" pos="0.04 0 0" quat="0.7071 0 0.7071 0" mass="0.8" contype="0" conaffinity="0"/>
              <body name="wrist_2_link" pos="0.085 0 0">
                <joint name="wrist_2" type="hinge" axis="1 0 0" range="-3.14 3.14"/>
                <geom name="wrist_2_col" type="cylinder" size="0.032 0.035" pos="0 0 0.035" mass="0.6" contype="0" conaffinity="0"/>
                <body name="wrist_3_hand" pos="0 0 0.085">
                  <joint name="wrist_3" type="hinge" axis="0 0 1" range="-3.14 3.14"/>
                  <geom name="ur_palm_housing" type="box" size="0.022 0.062 0.020" pos="0 0 0.0" mass="0.5" contype="0" conaffinity="0" rgba="0.18 0.20 0.24 1"/>
                  <site name="ee_tip" pos="0 0 0.082" size="0.008"/>
                  <body name="left_finger_body" pos="0 0 0.022">
                    <joint name="finger_left" type="slide" axis="0 1 0" range="0.0 0.04" damping="2.0"/>
                    <geom name="left_pad" type="box" size="0.012 0.005 0.036" pos="0 0.005 0.038" mass="0.04"
                          friction="1.8 0.03 0.003" condim="4" rgba="0.15 0.15 0.18 1"/>
                  </body>
                  <body name="right_finger_body" pos="0 0 0.022">
                    <joint name="finger_right" type="slide" axis="0 -1 0" range="0.0 0.04" damping="2.0"/>
                    <geom name="right_pad" type="box" size="0.012 0.005 0.036" pos="0 -0.005 0.038" mass="0.04"
                          friction="1.8 0.03 0.003" condim="4" rgba="0.15 0.15 0.18 1"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

{obj_xml}  </worldbody>

  <tendon>
    <fixed name="grip_split">
      <joint joint="finger_left" coef="0.5"/>
      <joint joint="finger_right" coef="0.5"/>
    </fixed>
  </tendon>
  <equality>
    <joint joint1="finger_left" joint2="finger_right" polycoef="0 1 0 0 0"/>
  </equality>
  <actuator>
    <motor name="m1" joint="shoulder_pan" ctrlrange="-150 150"/>
    <motor name="m2" joint="shoulder_lift" ctrlrange="-150 150"/>
    <motor name="m3" joint="elbow_joint" ctrlrange="-150 150"/>
    <motor name="m4" joint="wrist_1" ctrlrange="-28 28"/>
    <motor name="m5" joint="wrist_2" ctrlrange="-28 28"/>
    <motor name="m6" joint="wrist_3" ctrlrange="-28 28"/>
    <position name="grip_act" tendon="grip_split" kp="650" kv="28" ctrlrange="0.0 0.04" forcerange="-80 80"/>
  </actuator>
</mujoco>"#
    )
}

fn build_capsule_7dof_xml(obj_xml: &str, dt_s: f64) -> String {
    format!(
        r#"<mujoco model="fulcrum_workcell">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{dt_s:.6}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <default>
    <joint damping="1.2" armature="0.08"/>
    <geom solref="0.005 1.0" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <light pos="0.5 0.0 1.8" dir="0 0 -1"/>
    <camera name="overhead_cam" pos="0.72 0.00 1.24" mode="fixed" fovy="46" xyaxes="0 1 0 -0.985 0 0.172"/>
    <camera name="front_cam" pos="1.05 0.00 0.68" mode="fixed" fovy="46" xyaxes="0 1 0 -0.68 0 0.733"/>
    <geom name="table" type="plane" size="2.0 2.0 0.05" pos="0 0 0" friction="0.9 0.01 0.001" rgba="0.88 0.89 0.91 1"/>

    <body name="link0" pos="0 0 0">
      <geom name="link0_col" type="cylinder" size="0.065 0.08" pos="0 0 0.08" mass="3.0" contype="0" conaffinity="0" rgba="0.22 0.24 0.28 1"/>
      <body name="link1" pos="0 0 0.333">
        <joint name="j1" type="hinge" axis="0 0 1" range="-2.89 2.89"/>
        <geom name="link1_col" type="capsule" fromto="0 0 -0.15 0 0 0.02" size="0.052" mass="2.2" contype="0" conaffinity="0"/>
        <body name="link2" pos="0 0 0">
          <joint name="j2" type="hinge" axis="0 1 0" range="-1.76 1.76"/>
          <geom name="link2_col" type="capsule" fromto="0 0 0 0 0 0.316" size="0.050" mass="2.0" contype="0" conaffinity="0"/>
          <body name="link3" pos="0 0 0.316">
            <joint name="j3" type="hinge" axis="0 0 1" range="-2.89 2.89"/>
            <geom name="link3_col" type="capsule" fromto="0 0 -0.04 0.0825 0 0.02" size="0.046" mass="1.6" contype="0" conaffinity="0"/>
            <body name="link4" pos="0.0825 0 0">
              <joint name="j4" type="hinge" axis="0 -1 0" range="-3.07 -0.07"/>
              <geom name="link4_col" type="capsule" fromto="0 0 0 -0.0825 0 0.384" size="0.044" mass="1.5" contype="0" conaffinity="0"/>
              <body name="link5" pos="-0.0825 0 0.384">
                <joint name="j5" type="hinge" axis="0 0 1" range="-2.89 2.89"/>
                <geom name="link5_col" type="capsule" fromto="0 0 -0.12 0 0 0.03" size="0.040" mass="1.1" contype="0" conaffinity="0"/>
                <body name="link6" pos="0 0 0">
                  <joint name="j6" type="hinge" axis="0 1 0" range="-0.02 3.75"/>
                  <geom name="wrist_link6" type="capsule" fromto="0 0 0 0.088 0 0" size="0.036" mass="0.8" contype="0" conaffinity="0"/>
                  <body name="link7" pos="0.088 0 0">
                    <joint name="j7" type="hinge" axis="0 0 1" range="-2.89 2.89"/>
                    <geom name="wrist_upper_link7" type="cylinder" size="0.034 0.035" pos="0 0 0.04" mass="0.5" contype="0" conaffinity="0"/>
                    <body name="hand" pos="0 0 0.095">
                      <geom name="hand_palm_housing" type="box" size="0.022 0.062 0.020" pos="0 0 0.0" mass="0.55" contype="0" conaffinity="0" rgba="0.18 0.20 0.24 1"/>
                      <site name="ee_tip" pos="0 0 0.082" size="0.008"/>
                      <body name="left_finger_body" pos="0 0 0.022">
                        <joint name="finger_left" type="slide" axis="0 1 0" range="0.0 0.04" damping="2.0"/>
                        <geom name="left_pad" type="box" size="0.012 0.006 0.040" pos="0 0.006 0.038" mass="0.04"
                              friction="1.6 0.03 0.003" condim="4" rgba="0.15 0.15 0.18 1"/>
                      </body>
                      <body name="right_finger_body" pos="0 0 0.022">
                        <joint name="finger_right" type="slide" axis="0 -1 0" range="0.0 0.04" damping="2.0"/>
                        <geom name="right_pad" type="box" size="0.012 0.006 0.040" pos="0 -0.006 0.038" mass="0.04"
                              friction="1.6 0.03 0.003" condim="4" rgba="0.15 0.15 0.18 1"/>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

{obj_xml}  </worldbody>

  <tendon>
    <fixed name="grip_split">
      <joint joint="finger_left" coef="0.5"/>
      <joint joint="finger_right" coef="0.5"/>
    </fixed>
  </tendon>
  <equality>
    <joint joint1="finger_left" joint2="finger_right" polycoef="0 1 0 0 0"/>
  </equality>
  <actuator>
    <motor name="a1" joint="j1" ctrlrange="-87 87"/>
    <motor name="a2" joint="j2" ctrlrange="-87 87"/>
    <motor name="a3" joint="j3" ctrlrange="-87 87"/>
    <motor name="a4" joint="j4" ctrlrange="-87 87"/>
    <motor name="a5" joint="j5" ctrlrange="-12 12"/>
    <motor name="a6" joint="j6" ctrlrange="-12 12"/>
    <motor name="a7" joint="j7" ctrlrange="-12 12"/>
    <position name="grip_act" tendon="grip_split" kp="650" kv="28" ctrlrange="0.0 0.04" forcerange="-80 80"/>
  </actuator>
</mujoco>"#
    )
}
