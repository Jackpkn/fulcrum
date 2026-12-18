use crate::error::Result;
use crate::mesh_gen::{emit_bottle_mesh_asset, emit_hollow_cylinder_mesh_asset};
use crate::physics_band::SceneVariant;
use crate::schema::{
    GeomShape, GripperProbeSpec, JointKind, MaterialKind, ObjectSpec, OpticalMaterial, SceneSpec,
};
use std::f64::consts::PI;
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

        let mut xml = String::with_capacity(16384);
        let _ = writeln!(xml, "<mujoco model=\"{}\">", spec.scene_name);
        let _ = writeln!(
            xml,
            "  <option timestep=\"{:.6}\" gravity=\"0 0 {:.6}\" integrator=\"implicitfast\"/>",
            spec.timestep_s, spec.gravity_z
        );
        let _ = writeln!(xml, "  <visual>");
        let _ = writeln!(xml, "    <global offwidth=\"1280\" offheight=\"960\"/>");
        let _ = writeln!(
            xml,
            "    <headlight active=\"1\" ambient=\"0.26 0.26 0.28\" diffuse=\"0.40 0.40 0.40\" specular=\"0.30 0.30 0.30\"/>"
        );
        let _ = writeln!(xml, "  </visual>");
        let _ = writeln!(xml, "  <asset>");
        let _ = writeln!(
            xml,
            "    <texture type=\"skybox\" builtin=\"gradient\" rgb1=\"0.86 0.89 0.93\" rgb2=\"0.66 0.71 0.78\" width=\"512\" height=\"512\"/>"
        );
        let _ = writeln!(
            xml,
            "    <texture type=\"2d\" name=\"grid_tex\" builtin=\"checker\" width=\"256\" height=\"256\" rgb1=\"0.78 0.80 0.83\" rgb2=\"0.72 0.74 0.77\"/>"
        );
        let _ = writeln!(
            xml,
            "    <material name=\"floor_mat\" texture=\"grid_tex\" texrepeat=\"6 6\" reflectance=\"0.05\"/>"
        );

        for obj in &spec.objects {
            emit_mesh_asset(&mut xml, &obj.id, &obj.shape);
            if let Some(mat) = &obj.material {
                emit_material_asset(&mut xml, &obj.id, obj.rgba, mat);
            }
            if let Some(art) = &obj.articulation {
                emit_mesh_asset(&mut xml, &format!("{}_child", obj.id), &art.child_shape);
            }
        }
        let _ = writeln!(xml, "  </asset>");

        let _ = writeln!(xml, "  <worldbody>");
        let _ = writeln!(
            xml,
            "    <light name=\"key_light\" pos=\"0.1 -0.6 2.2\" dir=\"0.15 0.25 -1\" diffuse=\"0.82 0.82 0.80\" specular=\"0.45 0.45 0.45\"/>"
        );
        let _ = writeln!(
            xml,
            "    <light name=\"fill_light\" pos=\"0.2 0.8 1.9\" dir=\"0.05 -0.35 -1\" diffuse=\"0.38 0.38 0.40\" specular=\"0.20 0.20 0.20\" castshadow=\"false\"/>"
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
    match shape {
        GeomShape::Mesh { asset_path, scale } => {
            let _ = writeln!(
                xml,
                "    <mesh name=\"{name_prefix}_mesh\" file=\"{asset_path}\" scale=\"{:.5} {:.5} {:.5}\"/>",
                scale[0], scale[1], scale[2]
            );
        }
        GeomShape::Bottle {
            body_radius,
            body_half_height,
            neck_radius,
            neck_half_height,
        } => {
            let mesh_xml = emit_bottle_mesh_asset(
                &format!("{name_prefix}_bottle_vis_mesh"),
                *body_radius,
                *body_half_height,
                *neck_radius,
                *neck_half_height,
            );
            xml.push_str(&mesh_xml);
        }
        GeomShape::HollowCylinder {
            radius,
            half_height,
            wall_thickness,
            ..
        } => {
            let mesh_xml = emit_hollow_cylinder_mesh_asset(
                &format!("{name_prefix}_hollow_vis_mesh"),
                *radius,
                *half_height,
                *wall_thickness,
            );
            xml.push_str(&mesh_xml);
        }
        _ => {}
    }
}

fn emit_material_asset(xml: &mut String, obj_id: &str, rgba: [f64; 4], mat: &OpticalMaterial) {
    let reflectance = match mat.kind {
        MaterialKind::Glass => 0.24,
        MaterialKind::Metal => 0.20,
        MaterialKind::ClearPlastic => 0.14,
        MaterialKind::Ceramic => 0.08,
        MaterialKind::Opaque | MaterialKind::Wood => 0.02,
    };
    let _ = writeln!(
        xml,
        "    <material name=\"{obj_id}_mat\" rgba=\"{:.3} {:.3} {:.3} {:.3}\" specular=\"{:.3}\" shininess=\"{:.3}\" reflectance=\"{reflectance:.3}\"/>",
        rgba[0], rgba[1], rgba[2], rgba[3], mat.specular, mat.shininess
    );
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
    let mat_name = obj.material.as_ref().map(|_| format!("{}_mat", obj.id));
    let mat_kind = obj.material.as_ref().map(|m| m.kind);
    emit_shape_geoms(
        xml,
        &obj.id,
        &obj.id,
        &obj.category,
        &obj.shape,
        mass,
        fric,
        obj.rgba,
        mat_name.as_deref(),
        mat_kind,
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
        let child_prefix = format!("{}_child", obj.id);
        emit_shape_geoms(
            xml,
            &child_prefix,
            &child_prefix,
            &obj.category,
            &art.child_shape,
            art.child_mass_kg,
            fric,
            art.child_rgba,
            None,
            None,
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
fn emit_shape_geoms(
    xml: &mut String,
    base_name: &str,
    mesh_prefix: &str,
    category: &str,
    shape: &GeomShape,
    mass_kg: f64,
    friction: f64,
    rgba: [f64; 4],
    mat_name: Option<&str>,
    mat_kind: Option<MaterialKind>,
) {
    let invisible_rgba = [0.0, 0.0, 0.0, 0.0];
    match shape {
        GeomShape::HollowBox {
            half_extents,
            wall_thickness,
        } => {
            let [hx, hy, hz] = *half_extents;
            let t = *wall_thickness;
            let half_t = 0.5 * t;
            let wall_hh = hz - half_t;
            let wall_z = half_t;
            let y_span = (hy - t).max(0.001);
            let floor_mass = 0.30 * mass_kg;
            let wall_mass = 0.175 * mass_kg;
            let is_wire = mat_kind == Some(MaterialKind::Metal)
                || category.to_lowercase().contains("wire")
                || category.to_lowercase().contains("basket");
            let phys_group = if is_wire { Some(3) } else { None };
            let phys_mat = if is_wire { None } else { mat_name };
            let phys_rgba = if is_wire { invisible_rgba } else { rgba };

            emit_single_geom(
                xml,
                &format!("{base_name}_floor_geom"),
                &format!("type=\"box\" size=\"{hx:.5} {hy:.5} {half_t:.5}\""),
                floor_mass,
                friction,
                phys_rgba,
                phys_mat,
                [0.0, 0.0, -hz + half_t],
                None,
                phys_group,
                true,
            );
            let walls = [
                (
                    "wall_px",
                    [hx - half_t, 0.0, wall_z],
                    [half_t, y_span, wall_hh],
                ),
                (
                    "wall_nx",
                    [-hx + half_t, 0.0, wall_z],
                    [half_t, y_span, wall_hh],
                ),
                ("wall_py", [0.0, hy - half_t, wall_z], [hx, half_t, wall_hh]),
                (
                    "wall_ny",
                    [0.0, -hy + half_t, wall_z],
                    [hx, half_t, wall_hh],
                ),
            ];
            for (tag, pos, sz) in walls {
                emit_single_geom(
                    xml,
                    &format!("{base_name}_{tag}_geom"),
                    &format!(
                        "type=\"box\" size=\"{:.5} {:.5} {:.5}\"",
                        sz[0], sz[1], sz[2]
                    ),
                    wall_mass,
                    friction,
                    phys_rgba,
                    phys_mat,
                    pos,
                    None,
                    phys_group,
                    true,
                );
            }
            if is_wire {
                emit_wire_basket_visuals(xml, base_name, [hx, hy, hz]);
            }
        }
        GeomShape::HollowCylinder {
            radius,
            half_height,
            wall_thickness,
            segments,
        } => {
            let t = *wall_thickness;
            let half_t = 0.5 * t;
            let floor_mass = 0.30 * mass_kg;
            emit_single_geom(
                xml,
                &format!("{base_name}_floor_geom"),
                &format!("type=\"cylinder\" size=\"{radius:.5} {half_t:.5}\""),
                floor_mass,
                friction,
                invisible_rgba,
                None,
                [0.0, 0.0, -half_height + half_t],
                None,
                Some(3),
                true,
            );

            let n = *segments;
            let r_mid = radius - half_t;
            let half_w = radius * (PI / (n as f64)).tan();
            let wall_hh = half_height - half_t;
            let stave_mass = (0.70 * mass_kg) / (n as f64);
            for k in 0..n {
                let theta = 2.0 * PI * (k as f64) / (n as f64);
                let pos = [r_mid * theta.cos(), r_mid * theta.sin(), half_t];
                let quat = [(0.5 * theta).cos(), 0.0, 0.0, (0.5 * theta).sin()];
                emit_single_geom(
                    xml,
                    &format!("{base_name}_stave_{k}_geom"),
                    &format!("type=\"box\" size=\"{half_t:.5} {half_w:.5} {wall_hh:.5}\""),
                    stave_mass,
                    friction,
                    invisible_rgba,
                    None,
                    pos,
                    Some(quat),
                    Some(3),
                    true,
                );
            }

            emit_single_geom(
                xml,
                &format!("{base_name}_vis_geom"),
                &format!("type=\"mesh\" mesh=\"{mesh_prefix}_hollow_vis_mesh\""),
                0.0001,
                friction,
                rgba,
                mat_name,
                [0.0, 0.0, 0.0],
                None,
                Some(1),
                false,
            );
        }
        GeomShape::Bottle {
            body_radius,
            body_half_height,
            neck_radius,
            neck_half_height,
        } => {
            emit_single_geom(
                xml,
                &format!("{base_name}_body_geom"),
                &format!("type=\"cylinder\" size=\"{body_radius:.5} {body_half_height:.5}\""),
                0.85 * mass_kg,
                friction,
                invisible_rgba,
                None,
                [0.0, 0.0, -neck_half_height],
                None,
                Some(3),
                true,
            );
            emit_single_geom(
                xml,
                &format!("{base_name}_neck_geom"),
                &format!("type=\"cylinder\" size=\"{neck_radius:.5} {neck_half_height:.5}\""),
                0.15 * mass_kg,
                friction,
                invisible_rgba,
                None,
                [0.0, 0.0, *body_half_height],
                None,
                Some(3),
                true,
            );

            emit_single_geom(
                xml,
                &format!("{base_name}_vis_mesh_geom"),
                &format!("type=\"mesh\" mesh=\"{mesh_prefix}_bottle_vis_mesh\""),
                0.0001,
                friction,
                rgba,
                mat_name,
                [0.0, 0.0, 0.0],
                None,
                Some(1),
                false,
            );
            let accent = bottle_accent_rgba(base_name, category, rgba);
            let label_r = body_radius + 0.0008;
            let label_hh = body_half_height * 0.34;
            let label_z = -neck_half_height - body_half_height * 0.08;
            emit_single_geom(
                xml,
                &format!("{base_name}_label_vis_geom"),
                &format!("type=\"cylinder\" size=\"{label_r:.5} {label_hh:.5}\""),
                0.0001,
                friction,
                accent,
                None,
                [0.0, 0.0, label_z],
                None,
                Some(1),
                false,
            );
            let cap_r = (neck_radius * 1.12).min(*body_radius);
            let cap_hh = (neck_half_height * 0.28).clamp(0.005, 0.011);
            let cap_z = *body_half_height + neck_half_height - cap_hh;
            emit_single_geom(
                xml,
                &format!("{base_name}_cap_vis_geom"),
                &format!("type=\"cylinder\" size=\"{cap_r:.5} {cap_hh:.5}\""),
                0.0001,
                friction,
                accent,
                None,
                [0.0, 0.0, cap_z],
                None,
                Some(1),
                false,
            );
        }
        _ => {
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
                GeomShape::HollowBox { .. }
                | GeomShape::HollowCylinder { .. }
                | GeomShape::Bottle { .. } => unreachable!(),
            };
            emit_single_geom(
                xml,
                &format!("{base_name}_geom"),
                &shape_attrs,
                mass_kg,
                friction,
                rgba,
                mat_name,
                [0.0, 0.0, 0.0],
                None,
                None,
                true,
            );
            if let GeomShape::Cylinder {
                radius,
                half_height,
            } = shape
            {
                if mat_kind == Some(MaterialKind::Metal) {
                    let rim_r = radius * 0.99;
                    let rim_hh = 0.0025;
                    let silver = [0.84, 0.86, 0.89, 1.0];
                    for (tag, z_sign) in [("top_rim", 1.0), ("bot_rim", -1.0)] {
                        emit_single_geom(
                            xml,
                            &format!("{base_name}_{tag}_vis_geom"),
                            &format!("type=\"cylinder\" size=\"{rim_r:.5} {rim_hh:.5}\""),
                            0.0001,
                            friction,
                            silver,
                            None,
                            [0.0, 0.0, z_sign * (*half_height - rim_hh * 0.5)],
                            None,
                            Some(1),
                            false,
                        );
                    }
                }
            }
        }
    }
}

fn emit_wire_basket_visuals(xml: &mut String, base_name: &str, half_extents: [f64; 3]) {
    let [hx, hy, hz] = half_extents;
    let r = 0.0022;
    let silver = [0.76, 0.78, 0.82, 1.0];
    let corners = [
        ("c00", [hx - r, hy - r, 0.0]),
        ("c01", [hx - r, -hy + r, 0.0]),
        ("c10", [-hx + r, hy - r, 0.0]),
        ("c11", [-hx + r, -hy + r, 0.0]),
    ];
    for (tag, pos) in corners {
        emit_single_geom(
            xml,
            &format!("{base_name}_vis_{tag}"),
            &format!("type=\"box\" size=\"{r:.5} {r:.5} {hz:.5}\""),
            0.0001,
            0.5,
            silver,
            None,
            pos,
            None,
            Some(1),
            false,
        );
    }
    for (lvl_tag, z) in [("top", hz - r), ("mid", 0.0), ("bot", -hz + r)] {
        for (edge, pos, sz) in [
            ("px", [hx - r, 0.0, z], [r, hy, r]),
            ("nx", [-hx + r, 0.0, z], [r, hy, r]),
            ("py", [0.0, hy - r, z], [hx, r, r]),
            ("ny", [0.0, -hy + r, z], [hx, r, r]),
        ] {
            emit_single_geom(
                xml,
                &format!("{base_name}_vis_{lvl_tag}_{edge}"),
                &format!(
                    "type=\"box\" size=\"{:.5} {:.5} {:.5}\"",
                    sz[0], sz[1], sz[2]
                ),
                0.0001,
                0.5,
                silver,
                None,
                pos,
                None,
                Some(1),
                false,
            );
        }
    }
    for (idx, frac) in [-0.5, 0.0, 0.5].iter().enumerate() {
        emit_single_geom(
            xml,
            &format!("{base_name}_vis_floor_x_{idx}"),
            &format!("type=\"box\" size=\"{hx:.5} {r:.5} {r:.5}\""),
            0.0001,
            0.5,
            silver,
            None,
            [0.0, *frac * hy, -hz + r],
            None,
            Some(1),
            false,
        );
        emit_single_geom(
            xml,
            &format!("{base_name}_vis_floor_y_{idx}"),
            &format!("type=\"box\" size=\"{r:.5} {hy:.5} {r:.5}\""),
            0.0001,
            0.5,
            silver,
            None,
            [*frac * hx, 0.0, -hz + r],
            None,
            Some(1),
            false,
        );
    }
}

fn bottle_accent_rgba(id: &str, category: &str, body_rgba: [f64; 4]) -> [f64; 4] {
    let key = format!("{id} {category}").to_lowercase();
    if key.contains("pepsi") {
        [0.06, 0.24, 0.72, 0.96]
    } else if key.contains("coke") || key.contains("cola") {
        [0.78, 0.10, 0.12, 0.96]
    } else if body_rgba[0] > body_rgba[1] + 0.08 && body_rgba[0] > body_rgba[2] + 0.08 {
        [0.78, 0.12, 0.14, 0.96]
    } else if body_rgba[1] > body_rgba[0] && body_rgba[1] >= body_rgba[2] {
        [0.16, 0.64, 0.24, 0.96]
    } else if body_rgba[2] > body_rgba[0] {
        [0.10, 0.36, 0.82, 0.96]
    } else {
        [0.18, 0.58, 0.30, 0.96]
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_single_geom(
    xml: &mut String,
    geom_name: &str,
    shape_attrs: &str,
    mass_kg: f64,
    friction: f64,
    rgba: [f64; 4],
    mat_name: Option<&str>,
    pos: [f64; 3],
    quat: Option<[f64; 4]>,
    group: Option<i32>,
    collidable: bool,
) {
    let appearance = if let Some(mat) = mat_name {
        format!("material=\"{mat}\"")
    } else {
        format!(
            "rgba=\"{:.3} {:.3} {:.3} {:.3}\"",
            rgba[0], rgba[1], rgba[2], rgba[3]
        )
    };
    let quat_attr = if let Some(q) = quat {
        format!(" quat=\"{:.6} {:.6} {:.6} {:.6}\"", q[0], q[1], q[2], q[3])
    } else {
        String::new()
    };
    let group_attr = group.map(|g| format!(" group=\"{g}\"")).unwrap_or_default();
    let col_attr = if collidable {
        String::new()
    } else {
        " contype=\"0\" conaffinity=\"0\"".to_string()
    };
    let _ = writeln!(
        xml,
        "      <geom name=\"{geom_name}\" {shape_attrs} pos=\"{:.5} {:.5} {:.5}\"{quat_attr}{group_attr}{col_attr} mass=\"{mass_kg:.5}\" {appearance} friction=\"{friction:.4} 0.005 0.0001\"/>",
        pos[0], pos[1], pos[2]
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
