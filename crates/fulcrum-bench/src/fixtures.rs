//! Reusable things that are more than one primitive. Clamped fixtures are mocap bodies: the robot cannot
//! push them, a person can move them.

use crate::goal::Area;
use crate::scene::{Item, Scene, body};
use std::fmt::Write;

const WALL_M: f64 = 0.004;
const TOUCH: &str = r#"friction="0.6 0.01 0.001" condim="4""#;

fn open_body(scene: &mut Scene, name: &str, pos: [f64; 3], yaw_rad: f64) {
    let (s, c) = (0.5 * yaw_rad).sin_cos();
    let [x, y, z] = pos;
    let b = body(name);
    writeln!(
        scene.parts.bodies,
        r#"<body name="{b}" mocap="true" pos="{x} {y} {z}" quat="{c} 0 0 {s}">"#
    )
    .expect("string");
}

fn close_body(scene: &mut Scene) {
    scene.parts.bodies.push_str("</body>\n");
}

fn block(scene: &mut Scene, pos: [f64; 3], half: [f64; 3], rgb: &str) {
    let ([x, y, z], [a, b, c]) = (pos, half);
    writeln!(
        scene.parts.bodies,
        r#"<geom type="box" pos="{x} {y} {z}" size="{a} {b} {c}" {TOUCH} rgba="{rgb} 1"/>"#
    )
    .expect("string");
}

/// Four walls around a rectangular hole of half size `hole`, from the ground to `height`.
fn ring(scene: &mut Scene, hole: [f64; 2], wall: f64, height: f64, rgb: &str) {
    let (h, w) = (0.5 * height, 0.5 * wall);
    for s in [-1.0, 1.0] {
        let long = [hole[0] + wall, w, h];
        block(scene, [0.0, s * (hole[1] + w), h], long, rgb);
        block(scene, [s * (hole[0] + w), 0.0, h], [w, hole[1], h], rgb);
    }
}

/// A rounded spring tongue at height `z` that sticks `reach` past `gap` from both sides along x.
/// A thing pushed between them must press them apart and is then held.
fn tongues(scene: &mut Scene, name: &str, gap: f64, reach: f64, z: f64, half_y: f64, n_per_m: f64) {
    for (side, s) in [("a", 1.0), ("b", -1.0)] {
        let x = s * (gap + TONGUE_R - reach);
        writeln!(
            scene.parts.bodies,
            r#"<body name="{name}_tongue_{side}" pos="{x} 0 {z}"><joint name="{name}_tongue_{side}" type="slide" axis="{s} 0 0" range="0 0.006" stiffness="{n_per_m}" damping="2" armature="0.002"/>
<geom type="capsule" fromto="0 {n} 0 0 {half_y} 0" size="{TONGUE_R}" mass="0.004" friction="0.4 0.01 0.001" rgba="0.85 0.7 0.2 1"/></body>"#,
            n = -half_y
        )
        .expect("string");
    }
}
const TONGUE_R: f64 = 0.004;

/// A painted black square: only a picture shows it, nothing can touch it.
pub fn mark_on_table(scene: &mut Scene, [x, y]: [f64; 2]) {
    writeln!(
        scene.parts.bodies,
        r#"<geom type="box" pos="{x} {y} 0.0002" size="0.03 0.03 0.0002" contype="0" conaffinity="0" rgba="0.02 0.02 0.02 1"/>"#
    )
    .expect("string");
}

/// Things lying on others in a box count as inside up to this far above its walls.
const PILE_M: f64 = 0.06;

/// An open container clamped to the table. Returns the space inside it.
pub fn open_box(
    scene: &mut Scene,
    name: &str,
    xy: [f64; 2],
    inner: [f64; 2],
    height: f64,
    rgb: &str,
) -> Area {
    open_body(scene, name, [xy[0], xy[1], 0.0], 0.0);
    block(scene, [0.0, 0.0, 0.002], [inner[0], inner[1], 0.002], rgb);
    ring(scene, inner, WALL_M, height, rgb);
    close_body(scene);
    scene.keep_clear(xy, [inner[0] + WALL_M, inner[1] + WALL_M]);
    Area {
        frame: Some(body(name)),
        lo: [-inner[0], -inner[1], 0.0],
        hi: [inner[0], inner[1], height + PILE_M],
    }
}

pub const PRONG_HALF: f64 = 0.007;
pub const PRONG_LEN: f64 = 0.022;
pub const PLUG_HALF: [f64; 3] = [0.014, 0.022, 0.022];
pub const SOCKET_H: f64 = 0.030;
pub const STAND_H: f64 = 0.024;
const SOCKET_WALL: f64 = 0.016;

/// A plug: a handle with one square prong below it. Its origin is where handle and prong meet.
pub fn plug(scene: &mut Scene, name: &str, xy: [f64; 2], z: f64) {
    let [a, b, c] = PLUG_HALF;
    let (h, thing) = (0.5 * PRONG_LEN, body(name));
    writeln!(
        scene.parts.bodies,
        r#"<body name="{thing}" pos="{x} {y} {z}"><freejoint name="free_{name}"/>
<geom type="box" pos="0 0 {c}" size="{a} {b} {c}" mass="0.05" {TOUCH} rgba="0.15 0.55 0.9 1"/>
<geom type="box" pos="0 0 {p}" size="{PRONG_HALF} {PRONG_HALF} {h}" mass="0.02" {TOUCH} rgba="0.8 0.8 0.82 1"/></body>"#,
        x = xy[0],
        y = xy[1],
        p = -h
    )
    .expect("string");
    scene.loose_parts.push(thing);
    scene.keep_clear(xy, [0.03, 0.03]);
}

/// A narrow stand that keeps a plug upright and loose. It is hidden under the plug, so a hand can grip it.
pub fn plug_stand(scene: &mut Scene, name: &str, xy: [f64; 2]) {
    open_body(scene, name, [xy[0], xy[1], 0.0], 0.0);
    ring(
        scene,
        [PRONG_HALF + 0.0025; 2],
        0.004,
        STAND_H,
        "0.45 0.45 0.5",
    );
    close_body(scene);
}

/// A socket with `clearance` around the prong, whose springs must be pushed apart.
/// Returns the plug origins that count as fully in.
pub fn socket(scene: &mut Scene, name: &str, xy: [f64; 2], clearance: f64) -> Area {
    let hole = PRONG_HALF + clearance;
    open_body(scene, name, [xy[0], xy[1], 0.0], 0.0);
    ring(scene, [hole; 2], SOCKET_WALL, SOCKET_H, "0.93 0.93 0.9");
    tongues(scene, name, hole, clearance + 0.0012, 0.016, 0.005, 2500.0);
    close_body(scene);
    scene.keep_clear(xy, [hole + SOCKET_WALL; 2]);
    Area {
        frame: Some(body(name)),
        lo: [-hole, -hole, SOCKET_H - 0.002],
        hi: [hole, hole, SOCKET_H + 0.002],
    }
}

pub const CABLE_R: f64 = 0.004;

/// A bendable cable lying along y. Returns the body names of its links.
pub fn cable(
    scene: &mut Scene,
    name: &str,
    start: [f64; 2],
    links: usize,
    link_m: f64,
) -> Vec<String> {
    let names: Vec<String> = (0..links)
        .map(|i| {
            if i == 0 {
                body(name)
            } else {
                format!("{name}_{i}")
            }
        })
        .collect();
    let half = 0.5 * link_m;
    for (i, n) in names.iter().enumerate() {
        let (pos, joint) = if i == 0 {
            let at = format!("{} {} {}", start[0], start[1], CABLE_R + 0.001);
            (at, format!(r#"<freejoint name="free_{name}"/>"#))
        } else {
            let j = format!(
                r#"<joint name="{n}" type="ball" pos="0 {} 0" stiffness="0.002" damping="0.0006"/>"#,
                -half
            );
            (format!("0 {link_m} 0"), j)
        };
        writeln!(
            scene.parts.bodies,
            r#"<body name="{n}" pos="{pos}">{joint}<geom type="capsule" fromto="0 {a} 0 0 {half} 0" size="{CABLE_R}" mass="0.004" friction="0.8 0.01 0.001" condim="4" rgba="0.1 0.1 0.12 1"/>"#,
            a = -half
        )
        .expect("string");
    }
    scene.parts.bodies.push_str(&"</body>".repeat(links));
    scene.loose_parts.extend(names.clone());
    let reach = 0.5 * links as f64 * link_m;
    scene.keep_clear([start[0], start[1] + reach], [0.02, reach + 0.02]);
    names
}

/// A cable clip that opens upwards; the channel runs along y. Returns where a seated link's middle lies.
pub fn clip(scene: &mut Scene, name: &str, xy: [f64; 2]) -> Area {
    let gap = CABLE_R + 0.001;
    let half_y = 0.008;
    open_body(scene, name, [xy[0], xy[1], 0.0], 0.0);
    for s in [-1.0, 1.0] {
        block(
            scene,
            [s * (gap + 0.011), 0.0, 0.009],
            [0.004, half_y, 0.009],
            "0.9 0.45 0.1",
        );
    }
    tongues(scene, name, gap, 0.0025, 0.0125, half_y, 800.0);
    close_body(scene);
    scene.keep_clear(xy, [0.03, 0.02]);
    Area {
        frame: Some(body(name)),
        lo: [-gap, -0.03, 0.0],
        hi: [gap, 0.03, CABLE_R + 0.003],
    }
}

pub const THREAD_TURNS: f64 = 1.5;
const PITCH_M: f64 = 0.004;

/// A heavy bottle whose cap already sits on its thread. Returns the joint that measures the turns (rad).
pub fn bottle(scene: &mut Scene, name: &str, xy: [f64; 2]) -> String {
    let [x, y] = xy;
    let (spin, drop, b) = (format!("{name}_spin"), format!("{name}_drop"), body(name));
    let (full, fall) = (THREAD_TURNS * std::f64::consts::TAU, THREAD_TURNS * PITCH_M);
    writeln!(
        scene.parts.bodies,
        r#"<body name="{b}" pos="{x} {y} 0.0605"><freejoint name="free_{name}"/>
<geom type="cylinder" size="0.032 0.05" pos="0 0 -0.01" mass="0.7" {TOUCH} rgba="0.2 0.6 0.35 1"/>
<geom type="cylinder" size="0.012 0.012" pos="0 0 0.052" mass="0.02" {TOUCH} rgba="0.2 0.6 0.35 1"/>
<body name="{name}_cap" pos="0 0 0.07"><inertial pos="0 0 0" mass="0.02" diaginertia="4e-6 4e-6 4e-6"/>
<joint name="{drop}" type="slide" axis="0 0 -1" range="0 {fall}" armature="0.01" damping="1"/>
<joint name="{spin}" type="hinge" axis="0 0 -1" range="0 {full}" armature="0.0002" damping="0.002" frictionloss="0.05"/>
<geom type="cylinder" size="0.017 0.010" pos="0 0 0.004" friction="0.9 0.02 0.001" condim="4" contype="1" rgba="0.95 0.95 0.95 1"/>
<geom type="box" size="0.0175 0.002 0.010" pos="0 0 0.004" rgba="0.8 0.2 0.2 1" contype="0" conaffinity="0" group="2"/></body></body>"#
    )
    .expect("string");
    writeln!(
        scene.parts.constraints,
        r#"<joint joint1="{drop}" joint2="{spin}" polycoef="0 {} 0 0 0" solref="0.004 1"/>"#,
        PITCH_M / std::f64::consts::TAU
    )
    .expect("string");
    scene.loose_parts.push(b);
    scene.keep_clear(xy, [0.04, 0.04]);
    spin
}

pub const BELT_TOP: f64 = 0.006;

/// A belt running towards -y. Its motor `name` takes a speed in m/s.
pub fn belt(scene: &mut Scene, name: &str, x: f64, half_width: f64, speed: f64) {
    writeln!(
        scene.parts.bodies,
        r#"<body name="{name}" pos="{x} 1.0 {z}"><joint name="{name}" type="slide" axis="0 -1 0" damping="1"/>
<geom type="box" size="{half_width} 1.6 0.002" mass="5" friction="0.9 0.01 0.001" rgba="0.25 0.27 0.3 1"/></body>"#,
        z = BELT_TOP - 0.002
    )
    .expect("string");
    writeln!(
        scene.parts.actuators,
        r#"<velocity name="{name}" joint="{name}" kv="3000"/>"#
    )
    .expect("string");
    scene.motors.push((name.into(), speed));
    scene.keep_clear([x, 0.0], [half_width + 0.01, 1.5]);
}

/// Sizes of the towel grid: points along x and along y.
pub const TOWEL_GRID: [usize; 2] = [9, 13];
const TOWEL_STEP: f64 = 0.026;

/// A flat towel. Returns the bodies of its corners: near-right, near-left, far-right, far-left
/// (near and far along x, right and left along y).
pub fn towel(scene: &mut Scene, name: &str, xy: [f64; 2], yaw_rad: f64) -> [String; 4] {
    let ([nx, ny], [x, y]) = (TOWEL_GRID, xy);
    writeln!(
        scene.parts.bodies,
        r#"<flexcomp name="{name}" type="grid" count="{nx} {ny} 1" spacing="{TOWEL_STEP} {TOWEL_STEP} {TOWEL_STEP}" pos="{x} {y} 0.005" euler="0 0 {yaw_rad}" dim="2" radius="0.003" mass="0.09" rgba="0.95 0.4 0.2 1">
<contact selfcollide="auto" friction="1.0 0.005 0.001"/><edge equality="true" damping="0.02"/></flexcomp>"#
    )
    .expect("string");
    scene.keep_clear(xy, [0.2, 0.2]);
    [0, ny - 1, (nx - 1) * ny, nx * ny - 1].map(|i| format!("{name}_{i}"))
}

/// Loose things of household size that a hand can hold.
pub fn household(kind: usize) -> Item {
    use fulcrum_mujoco::ObjectShape::{Box, Capsule, Cylinder, Sphere};
    const ITEMS: [Item; 8] = [
        Item::new(Box, [0.022, 0.022, 0.022], 0.09, [0.90, 0.24, 0.20]),
        Item::new(Cylinder, [0.022, 0.022, 0.035], 0.15, [0.20, 0.50, 0.90]),
        Item::new(Sphere, [0.026, 0.026, 0.026], 0.10, [0.95, 0.55, 0.10]),
        Item::new(Box, [0.040, 0.016, 0.018], 0.11, [0.95, 0.80, 0.20]),
        Item::new(Capsule, [0.050, 0.014, 0.014], 0.07, [0.30, 0.75, 0.40]),
        Item::new(Box, [0.030, 0.022, 0.010], 0.06, [0.70, 0.35, 0.80]),
        Item::new(Cylinder, [0.028, 0.028, 0.014], 0.08, [0.55, 0.40, 0.30]),
        Item::new(Box, [0.018, 0.018, 0.040], 0.12, [0.35, 0.80, 0.85]),
    ];
    ITEMS[kind % ITEMS.len()]
}

/// What a person calls the things of `household`.
pub fn household_name(kind: usize) -> &'static str {
    const NAMES: [&str; 8] = [
        "red cube",
        "blue can",
        "orange ball",
        "yellow bar",
        "green rod",
        "flat purple block",
        "flat brown disc",
        "tall light-blue block",
    ];
    NAMES[kind % NAMES.len()]
}
