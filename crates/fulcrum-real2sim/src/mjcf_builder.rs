use crate::error::Result;
use crate::physics_band::SceneVariant;
use crate::schema::{GeomShape, GripperProbeSpec, JointKind, ObjectSpec, SceneSpec};
use std::fmt::Write;

/// Abstract compiler converting a validated scene blueprint into simulator-native description.
pub trait SceneCompiler {
    fn compile(&self, spec: &SceneSpec, variant: Option<&SceneVariant>) -> Result<String>;
}

/// Deterministic MuJoCo 3.17 MJCF compiler (zero hidden defaults).
pub struct MujocoXmlCompiler;

impl SceneCompiler for MujocoXmlCompiler {
    fn compile(&self, spec: &SceneSpec, variant: Option<&SceneVariant>) -> Result<String> {
        spec.validate()?;

        let mut xml = String::with_capacity(4096);
        let _ = writeln!(xml, "<mujoco model=\"{}\">", spec.scene_name);
        let _ = writeln!(
            xml,
            "  <option timestep=\"{:.6}\" gravity=\"0 0 {:.6}\" integrator=\"implicitfast\"/>",
            spec.timestep_s, spec.gravity_z
        );
        let _ = writeln!(xml, "  <asset>");
        let _ = writeln!(
            xml,
            "    <texture type=\"2d\" name=\"grid_tex\" builtin=\"checker\" width=\"256\" height=\"256\" rgb1=\"0.20 0.22 0.25\" rgb2=\"0.26 0.28 0.32\"/>"
        );
        let _ = writeln!(
            xml,
            "    <material name=\"floor_mat\" texture=\"grid_tex\" texrepeat=\"6 6\" reflectance=\"0.08\"/>"
        );

        for obj in &spec.objects {
            emit_mesh_asset(&mut xml, &obj.id, &obj.shape);
            if let Some(art) = &obj.articulation {
                emit_mesh_asset(&mut xml, &format!("{}_child", obj.id), &art.child_shape);
            }
        }
        let _ = writeln!(xml, "  </asset>");

        let _ = writeln!(xml, "  <worldbody>");
        let _ = writeln!(
            xml,
            "    <light name=\"key_light\" pos=\"0.4 -0.3 2.0\" dir=\"0 0 -1\" diffuse=\"0.9 0.9 0.9\"/>"
        );
        let _ = writeln!(
            xml,
            "    <geom name=\"floor\" type=\"plane\" size=\"3 3 0.05\" material=\"floor_mat\" friction=\"0.7 0.005 0.0001\"/>"
        );

        for cam in &spec.cameras {
            let _ = writeln!(
                xml,
                "    <camera name=\"{}\" pos=\"{:.5} {:.5} {:.5}\" xyaxes=\"{:.5} {:.5} {:.5} {:.5} {:.5} {:.5}\" fovy=\"{:.3}\"/>",
                cam.name,
                cam.pos_xyz[0],
                cam.pos_xyz[1],
                cam.pos_xyz[2],
                cam.xyaxes[0],
                cam.xyaxes[1],
                cam.xyaxes[2],
                cam.xyaxes[3],
                cam.xyaxes[4],
                cam.xyaxes[5],
                cam.fovy_deg
            );
        }

        let sup_fric = variant
            .map(|v| v.support_friction)
            .unwrap_or_else(|| midpoint(spec.support.friction.min, spec.support.friction.max));
        let sup = &spec.support;
        let _ = writeln!(
            xml,
            "    <body name=\"{}\" pos=\"{:.5} {:.5} {:.5}\">",
            sup.name, sup.center_xyz[0], sup.center_xyz[1], sup.center_xyz[2]
        );
        let _ = writeln!(
            xml,
            "      <geom name=\"{}_geom\" type=\"box\" size=\"{:.5} {:.5} {:.5}\" rgba=\"{:.3} {:.3} {:.3} {:.3}\" friction=\"{:.4} 0.005 0.0001\"/>",
            sup.name,
            sup.half_extents[0],
            sup.half_extents[1],
            sup.half_extents[2],
            sup.rgba[0],
            sup.rgba[1],
            sup.rgba[2],
            sup.rgba[3],
            sup_fric
        );
        let _ = writeln!(xml, "    </body>");

        let mut motors: Vec<(String, String, f64)> = Vec::new();
        let mut excludes: Vec<(String, String)> = Vec::new();
        for obj in &spec.objects {
            let ov = variant.and_then(|v| v.objects.iter().find(|o| o.object_id == obj.id));
            emit_object_body(&mut xml, obj, ov, &mut motors, &mut excludes);
        }

        if let Some(probe) = &spec.gripper_probe {
            emit_probe(&mut xml, probe, &mut motors);
        }

        let _ = writeln!(xml, "  </worldbody>");
        if !excludes.is_empty() {
            let _ = writeln!(xml, "  <contact>");
            for (b1, b2) in excludes {
                let _ = writeln!(xml, "    <exclude body1=\"{b1}\" body2=\"{b2}\"/>");
            }
            let _ = writeln!(xml, "  </contact>");
        }
        if !motors.is_empty() {
            let _ = writeln!(xml, "  <actuator>");
            for (act_name, joint_name, max_effort) in motors {
                let _ = writeln!(
                    xml,
                    "    <motor name=\"{act_name}\" joint=\"{joint_name}\" ctrlrange=\"{:.4} {:.4}\" ctrllimited=\"true\"/>",
                    -max_effort, max_effort
                );
            }
            let _ = writeln!(xml, "  </actuator>");
        }
        let _ = writeln!(xml, "</mujoco>");
        Ok(xml)
    }
}

fn emit_mesh_asset(xml: &mut String, name_prefix: &str, shape: &GeomShape) {
    if let GeomShape::Mesh { asset_path, scale } = shape {
        let _ = writeln!(
            xml,
            "    <mesh name=\"{name_prefix}_mesh\" file=\"{asset_path}\" scale=\"{:.5} {:.5} {:.5}\"/>",
            scale[0], scale[1], scale[2]
        );
    }
}

fn emit_object_body(
    xml: &mut String,
    obj: &ObjectSpec,
    ov: Option<&crate::physics_band::ObjectVariant>,
    motors: &mut Vec<(String, String, f64)>,
    excludes: &mut Vec<(String, String)>,
) {
    let pos = ov.map(|v| v.pos_xyz).unwrap_or(obj.pos_xyz);
    let quat = ov.map(|v| v.quat_wxyz).unwrap_or(obj.quat_wxyz);
    let mass = ov
        .map(|v| v.mass_kg)
        .unwrap_or_else(|| midpoint(obj.physics.mass_kg.min, obj.physics.mass_kg.max));
    let fric = ov
        .map(|v| v.friction)
        .unwrap_or_else(|| midpoint(obj.physics.friction.min, obj.physics.friction.max));

    let _ = writeln!(
        xml,
        "    <body name=\"{}\" pos=\"{:.5} {:.5} {:.5}\" quat=\"{:.6} {:.6} {:.6} {:.6}\">",
        obj.id, pos[0], pos[1], pos[2], quat[0], quat[1], quat[2], quat[3]
    );
    if obj.movable {
        let _ = writeln!(xml, "      <freejoint name=\"{}_free\"/>", obj.id);
    }
    emit_geom(
        xml,
        &format!("{}_geom", obj.id),
        &obj.id,
        &obj.shape,
        mass,
        fric,
        obj.rgba,
        [0.0, 0.0, 0.0],
    );

    if let Some(art) = &obj.articulation {
        let j_kind = match art.kind {
            JointKind::Hinge => "hinge",
            JointKind::Slide => "slide",
        };
        let damping = ov
            .and_then(|v| v.joint_damping.as_ref().map(|(_, d)| *d))
            .unwrap_or_else(|| midpoint(art.damping.min, art.damping.max));

        let _ = writeln!(
            xml,
            "      <body name=\"{}_child\" pos=\"{:.5} {:.5} {:.5}\">",
            obj.id, art.child_offset_local[0], art.child_offset_local[1], art.child_offset_local[2]
        );
        let _ = writeln!(
            xml,
            "        <joint name=\"{}\" type=\"{j_kind}\" pos=\"{:.5} {:.5} {:.5}\" axis=\"{:.5} {:.5} {:.5}\" range=\"{:.5} {:.5}\" limited=\"true\" damping=\"{:.5}\"/>",
            art.joint_name,
            art.anchor_local[0],
            art.anchor_local[1],
            art.anchor_local[2],
            art.axis[0],
            art.axis[1],
            art.axis[2],
            art.range.min,
            art.range.max,
            damping
        );
        emit_geom(
            xml,
            &format!("{}_child_geom", obj.id),
            &format!("{}_child", obj.id),
            &art.child_shape,
            art.child_mass_kg,
            fric,
            art.child_rgba,
            [0.0, 0.0, 0.0],
        );
        let _ = writeln!(xml, "      </body>");
        excludes.push((obj.id.clone(), format!("{}_child", obj.id)));
        if art.motorized {
            motors.push((
                format!("{}_motor", art.joint_name),
                art.joint_name.clone(),
                art.max_effort,
            ));
        }
    }

    let _ = writeln!(xml, "    </body>");
}

#[allow(clippy::too_many_arguments)]
fn emit_geom(
    xml: &mut String,
    geom_name: &str,
    mesh_prefix: &str,
    shape: &GeomShape,
    mass_kg: f64,
    friction: f64,
    rgba: [f64; 4],
    pos: [f64; 3],
) {
    let shape_attrs = match shape {
        GeomShape::Box { half_extents } => format!(
            "type=\"box\" size=\"{:.5} {:.5} {:.5}\"",
            half_extents[0], half_extents[1], half_extents[2]
        ),
        GeomShape::Cylinder {
            radius,
            half_height,
        } => {
            format!("type=\"cylinder\" size=\"{radius:.5} {half_height:.5}\"")
        }
        GeomShape::Sphere { radius } => format!("type=\"sphere\" size=\"{radius:.5}\""),
        GeomShape::Capsule {
            radius,
            half_height,
        } => {
            format!("type=\"capsule\" size=\"{radius:.5} {half_height:.5}\"")
        }
        GeomShape::Mesh { .. } => format!("type=\"mesh\" mesh=\"{mesh_prefix}_mesh\""),
    };
    let _ = writeln!(
        xml,
        "      <geom name=\"{geom_name}\" {shape_attrs} pos=\"{:.5} {:.5} {:.5}\" mass=\"{mass_kg:.5}\" rgba=\"{:.3} {:.3} {:.3} {:.3}\" friction=\"{friction:.4} 0.005 0.0001\"/>",
        pos[0], pos[1], pos[2], rgba[0], rgba[1], rgba[2], rgba[3]
    );
}

fn emit_probe(xml: &mut String, probe: &GripperProbeSpec, motors: &mut Vec<(String, String, f64)>) {
    let _ = writeln!(
        xml,
        "    <body name=\"r2s_probe\" pos=\"{:.5} {:.5} {:.5}\">",
        probe.start_xyz[0], probe.start_xyz[1], probe.start_xyz[2]
    );
    let axes = [("x", "1 0 0", 0), ("y", "0 1 0", 1), ("z", "0 0 1", 2)];
    for (suffix, axis_str, idx) in axes {
        let lo = probe.workspace_min[idx] - probe.start_xyz[idx];
        let hi = probe.workspace_max[idx] - probe.start_xyz[idx];
        let jname = format!("r2s_probe_{suffix}");
        let _ = writeln!(
            xml,
            "      <joint name=\"{jname}\" type=\"slide\" axis=\"{axis_str}\" range=\"{lo:.5} {hi:.5}\" limited=\"true\" damping=\"4.0\"/>"
        );
        motors.push((format!("r2s_probe_{suffix}_act"), jname, probe.max_force_n));
    }
    let _ = writeln!(
        xml,
        "      <geom name=\"r2s_probe_geom\" type=\"sphere\" size=\"0.022\" mass=\"0.35\" rgba=\"0.20 0.72 0.92 0.95\" friction=\"0.85 0.005 0.0001\"/>"
    );
    let _ = writeln!(xml, "    </body>");
}

fn midpoint(lo: f64, hi: f64) -> f64 {
    0.5 * (lo + hi)
}
