//! Programmatic MJCF scene builder for a 7-DoF torque-controlled arm + parallel friction gripper.
//! Self-contained rigid-body contact physics (zero external mesh asset fragility).

#[derive(Clone, Debug)]
pub struct SceneObjectSpec {
    pub name: String,
    pub pos: [f64; 3],
    pub half_extents: [f64; 3],
    pub mass_kg: f64,
    pub rgba: [f32; 4],
}

pub fn build_workcell_xml(objects: &[SceneObjectSpec], dt_s: f64) -> String {
    let mut obj_xml = String::new();
    for o in objects {
        obj_xml.push_str(&format!(
            r#"    <body name="obj_{name}" pos="{x:.4} {y:.4} {z:.4}">
      <freejoint name="free_{name}"/>
      <geom name="geom_{name}" type="box" size="{hx:.4} {hy:.4} {hz:.4}" mass="{m:.4}"
            friction="1.1 0.02 0.002" condim="4" rgba="{r:.2} {g:.2} {b:.2} {a:.2}"/>
    </body>
"#,
            name = o.name,
            x = o.pos[0],
            y = o.pos[1],
            z = o.pos[2],
            hx = o.half_extents[0],
            hy = o.half_extents[1],
            hz = o.half_extents[2],
            m = o.mass_kg,
            r = o.rgba[0],
            g = o.rgba[1],
            b = o.rgba[2],
            a = o.rgba[3],
        ));
    }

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
    <geom name="table" type="plane" size="2.0 2.0 0.05" pos="0 0 0" friction="0.9 0.01 0.001" rgba="0.88 0.89 0.91 1"/>

    <body name="link0" pos="0 0 0">
      <geom type="cylinder" size="0.065 0.08" pos="0 0 0.08" mass="3.0" contype="0" conaffinity="0" rgba="0.22 0.24 0.28 1"/>
      <body name="link1" pos="0 0 0.333">
        <joint name="j1" type="hinge" axis="0 0 1" range="-2.89 2.89"/>
        <geom type="capsule" fromto="0 0 -0.15 0 0 0.02" size="0.052" mass="2.2" contype="0" conaffinity="0"/>
        <body name="link2" pos="0 0 0">
          <joint name="j2" type="hinge" axis="0 1 0" range="-1.76 1.76"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.316" size="0.050" mass="2.0" contype="0" conaffinity="0"/>
          <body name="link3" pos="0 0 0.316">
            <joint name="j3" type="hinge" axis="0 0 1" range="-2.89 2.89"/>
            <geom type="capsule" fromto="0 0 -0.04 0.0825 0 0.02" size="0.046" mass="1.6" contype="0" conaffinity="0"/>
            <body name="link4" pos="0.0825 0 0">
              <joint name="j4" type="hinge" axis="0 -1 0" range="-3.07 -0.07"/>
              <geom type="capsule" fromto="0 0 0 -0.0825 0 0.384" size="0.044" mass="1.5" contype="0" conaffinity="0"/>
              <body name="link5" pos="-0.0825 0 0.384">
                <joint name="j5" type="hinge" axis="0 0 1" range="-2.89 2.89"/>
                <geom type="capsule" fromto="0 0 -0.12 0 0 0.03" size="0.040" mass="1.1" contype="0" conaffinity="0"/>
                <body name="link6" pos="0 0 0">
                  <joint name="j6" type="hinge" axis="0 1 0" range="-0.02 3.75"/>
                  <geom type="capsule" fromto="0 0 0 0.088 0 0" size="0.036" mass="0.8" contype="0" conaffinity="0"/>
                  <body name="link7" pos="0.088 0 0">
                    <joint name="j7" type="hinge" axis="0 0 1" range="-2.89 2.89"/>
                    <geom type="cylinder" size="0.034 0.035" pos="0 0 0.04" mass="0.5" contype="0" conaffinity="0"/>
                    <body name="hand" pos="0 0 0.095">
                      <geom type="box" size="0.022 0.062 0.020" pos="0 0 0.0" mass="0.55" contype="0" conaffinity="0" rgba="0.18 0.20 0.24 1"/>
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
