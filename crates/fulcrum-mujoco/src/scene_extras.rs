//! Modular real-physics MuJoCo scene props for general manipulation benchmarks:
//!   - Articulated sliding drawer with configurable unknown yaw and rail friction (`DrawerSpec`)
//!   - Hollow pouring pitcher + free physical liquid spheres + hollow catching bowl (`PourSpec`)

#[derive(Clone, Copy, Debug)]
pub struct DrawerSpec {
    pub pos: [f64; 2],
    pub yaw_deg: f64,
    pub rail_friction: f64,
    pub max_slide: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct PourSpec {
    pub pitcher_pos: [f64; 2],
    pub bowl_pos: [f64; 2],
    pub n_beads: usize,
}

/// A fixed depth camera at `pos` looking at `target` (world frame, m).
#[derive(Clone, Copy, Debug)]
pub struct CameraSpec {
    pub name: &'static str,
    pub pos: [f64; 3],
    pub target: [f64; 3],
}

impl CameraSpec {
    fn xml(&self) -> String {
        let back = nalgebra::Vector3::from(self.pos) - nalgebra::Vector3::from(self.target);
        let z = back.normalize();
        let x = nalgebra::Vector3::z().cross(&z).normalize();
        let y = z.cross(&x);
        let [a, b, c] = self.pos;
        format!(
            "    <camera name=\"{}\" pos=\"{a:.4} {b:.4} {c:.4}\" mode=\"fixed\" fovy=\"46\" xyaxes=\"{:.5} {:.5} {:.5} {:.5} {:.5} {:.5}\"/>\n",
            self.name, x.x, x.y, x.z, y.x, y.y, y.z
        )
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SceneExtras {
    pub camera: Option<CameraSpec>,
    pub drawer: Option<DrawerSpec>,
    pub pour: Option<PourSpec>,
}

fn hollow_staves_xml(
    prefix: &str,
    radius_mid: f64,
    wall_half_thick: f64,
    wall_height: f64,
    z_base: f64,
    n_staves: usize,
    rgba: [f32; 4],
) -> String {
    let chord_half = radius_mid * (std::f64::consts::PI / n_staves as f64).tan() * 1.12;
    let hz = 0.5 * wall_height;
    let cz = z_base + hz;
    let mut out = String::new();
    for i in 0..n_staves {
        let theta = 2.0 * std::f64::consts::PI * (i as f64) / (n_staves as f64);
        let px = radius_mid * theta.cos();
        let py = radius_mid * theta.sin();
        let qw = (0.5 * theta).cos();
        let qz = (0.5 * theta).sin();
        out.push_str(&format!(
            r#"      <geom name="{prefix}_w{i}" type="box" pos="{px:.5} {py:.5} {cz:.5}" quat="{qw:.5} 0 0 {qz:.5}"
            size="{wall_half_thick:.5} {chord_half:.5} {hz:.5}" mass="0.008" friction="0.9 0.03 0.004" condim="4"
            rgba="{r:.2} {g:.2} {b:.2} {a:.2}"/>
"#,
            r = rgba[0],
            g = rgba[1],
            b = rgba[2],
            a = rgba[3],
        ));
    }
    out
}

pub fn build_extras_xml(extras: &SceneExtras) -> String {
    let mut xml = extras.camera.map_or(String::new(), |c| c.xml());

    if let Some(d) = extras.drawer {
        let yaw = d.yaw_deg.to_radians();
        let qw = (0.5 * yaw).cos();
        let qz = (0.5 * yaw).sin();
        xml.push_str(&format!(
            r#"    <body name="drawer_cabinet" pos="{x:.4} {y:.4} 0.0" quat="{qw:.5} 0 0 {qz:.5}">
      <geom name="cab_back" type="box" pos="0 0.070 0.044" size="0.072 0.005 0.044" rgba="0.48 0.33 0.20 1"/>
      <geom name="cab_left" type="box" pos="-0.068 0.005 0.044" size="0.005 0.064 0.044" rgba="0.48 0.33 0.20 1"/>
      <geom name="cab_right" type="box" pos="0.068 0.005 0.044" size="0.005 0.064 0.044" rgba="0.48 0.33 0.20 1"/>
      <body name="drawer_carriage" pos="0 0 0">
        <joint name="drawer_slide" type="slide" axis="0 -1 0" range="0.0 {max_slide:.4}"
               damping="2.2" frictionloss="{fric:.3}" armature="0.02"/>
        <inertial pos="0 0 0.026" mass="0.32" diaginertia="0.0008 0.0008 0.0012"/>
        <geom name="drw_bot" type="box" pos="0 0.004 0.006" size="0.058 0.056 0.005" rgba="0.72 0.56 0.36 1"/>
        <geom name="drw_front" type="box" pos="0 -0.050 0.028" size="0.060 0.005 0.024" rgba="0.65 0.48 0.28 1"/>
        <geom name="drw_left" type="box" pos="-0.056 0.004 0.026" size="0.004 0.054 0.022" rgba="0.68 0.52 0.32 1"/>
        <geom name="drw_right" type="box" pos="0.056 0.004 0.026" size="0.004 0.054 0.022" rgba="0.68 0.52 0.32 1"/>
        <body name="obj_drawer_handle" pos="0 -0.072 0.036">
          <geom name="handle_bar" type="box" size="0.026 0.011 0.014" mass="0.03"
                friction="1.6 0.03 0.004" condim="4" rgba="0.18 0.20 0.24 1"/>
        </body>
      </body>
    </body>
"#,
            x = d.pos[0],
            y = d.pos[1],
            max_slide = d.max_slide,
            fric = d.rail_friction,
        ));
    }

    if let Some(p) = extras.pour {
        let pitcher_walls = hollow_staves_xml(
            "pitcher",
            0.022,
            0.003,
            0.062,
            0.006,
            12,
            [0.14, 0.44, 0.92, 1.0],
        );
        let bowl_walls = hollow_staves_xml(
            "bowl",
            0.064,
            0.004,
            0.044,
            0.006,
            14,
            [0.95, 0.80, 0.14, 1.0],
        );
        xml.push_str(&format!(
            r#"    <body name="obj_blue_pitcher" pos="{px:.4} {py:.4} 0.0005">
      <freejoint name="free_blue_pitcher"/>
      <geom name="pitcher_base" type="cylinder" pos="0 0 0.0035" size="0.024 0.0035" mass="0.06"
            friction="1.1 0.03 0.003" condim="4" rgba="0.12 0.38 0.86 1"/>
{pitcher_walls}    </body>
    <body name="obj_yellow_bowl" pos="{bx:.4} {by:.4} 0.0005">
      <geom name="bowl_base" type="cylinder" pos="0 0 0.0035" size="0.068 0.0035"
            friction="0.8 0.02 0.002" condim="4" rgba="0.95 0.80 0.14 1"/>
{bowl_walls}    </body>
"#,
            px = p.pitcher_pos[0],
            py = p.pitcher_pos[1],
            bx = p.bowl_pos[0],
            by = p.bowl_pos[1],
        ));
        let offsets = [
            (-0.007, -0.007),
            (0.007, -0.007),
            (-0.007, 0.007),
            (0.007, 0.007),
        ];
        for k in 0..p.n_beads {
            let layer = k / 4;
            let (ox, oy) = offsets[k % 4];
            let bz = 0.015 + (layer as f64) * 0.015;
            xml.push_str(&format!(
                r#"    <body name="liquid_{k}" pos="{x:.5} {y:.5} {bz:.5}">
      <freejoint name="free_liquid_{k}"/>
      <geom name="liquid_{k}_geom" type="sphere" size="0.0065" mass="0.014"
            friction="0.28 0.01 0.002" condim="3" solref="0.015 1.5" rgba="0.22 0.65 0.96 1"/>
    </body>
"#,
                x = p.pitcher_pos[0] + ox,
                y = p.pitcher_pos[1] + oy,
            ));
        }
    }

    xml
}
