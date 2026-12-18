use std::f64::consts::PI;
use std::fmt::Write;

/// Builds a smooth closed revolution mesh (counter-clockwise outward winding) from `(z, r)` rings.
/// End rings with `r == 0.0` form clean pole fans; positive-radius adjacent rings form quad strips.
fn build_lathe_mesh(name: &str, profile: &[(f64, f64)], segments: usize) -> String {
    let n = segments.max(12);
    let mut vertices = Vec::<[f64; 3]>::new();
    let mut faces = Vec::<[usize; 3]>::new();

    #[derive(Clone, Copy)]
    enum Ring {
        Pole(usize),
        Circle(usize),
    }

    let mut rings = Vec::with_capacity(profile.len());
    for &(z, r) in profile {
        if r <= 1e-6 {
            let idx = vertices.len();
            vertices.push([0.0, 0.0, z]);
            rings.push(Ring::Pole(idx));
        } else {
            let start = vertices.len();
            for k in 0..n {
                let theta = 2.0 * PI * (k as f64) / (n as f64);
                vertices.push([r * theta.cos(), r * theta.sin(), z]);
            }
            rings.push(Ring::Circle(start));
        }
    }

    for pair in rings.windows(2) {
        match (pair[0], pair[1]) {
            (Ring::Pole(p), Ring::Circle(c)) => {
                for k in 0..n {
                    let k1 = (k + 1) % n;
                    faces.push([p, c + k1, c + k]);
                }
            }
            (Ring::Circle(c), Ring::Pole(p)) => {
                for k in 0..n {
                    let k1 = (k + 1) % n;
                    faces.push([c + k, c + k1, p]);
                }
            }
            (Ring::Circle(c0), Ring::Circle(c1)) => {
                for k in 0..n {
                    let k1 = (k + 1) % n;
                    faces.push([c0 + k, c0 + k1, c1 + k1]);
                    faces.push([c0 + k, c1 + k1, c1 + k]);
                }
            }
            (Ring::Pole(_), Ring::Pole(_)) => {}
        }
    }

    let mut xml = String::with_capacity(vertices.len() * 24 + faces.len() * 14);
    let _ = write!(xml, "    <mesh name=\"{name}\" vertex=\"");
    for (i, v) in vertices.iter().enumerate() {
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{:.4} {:.4} {:.4}", v[0], v[1], v[2]);
    }
    xml.push_str("\" face=\"");
    for (i, f) in faces.iter().enumerate() {
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{} {} {}", f[0], f[1], f[2]);
    }
    xml.push_str("\"/>\n");
    xml
}

/// Generates a curved bottle `<mesh>` asset spanning `[-neck_hh - body_hh, body_hh + neck_hh]`.
pub fn emit_bottle_mesh_asset(
    name: &str,
    body_radius: f64,
    body_half_height: f64,
    neck_radius: f64,
    neck_half_height: f64,
) -> String {
    let z_bot = -(body_half_height + neck_half_height);
    let z_top = body_half_height + neck_half_height * 0.72;
    let z_sh_start = -neck_half_height + body_half_height * 0.45;
    let z_sh_end = -neck_half_height + body_half_height + neck_half_height * 0.25;
    let chamfer = (body_half_height * 0.08).min(0.005);

    let mut profile = Vec::with_capacity(14);
    profile.push((z_bot, 0.0));
    profile.push((z_bot, body_radius * 0.84));
    profile.push((z_bot + chamfer, body_radius));
    profile.push((z_sh_start, body_radius));

    let steps = 5;
    for i in 1..=steps {
        let t = (i as f64) / (steps as f64);
        let smooth = 0.5 * (1.0 - (PI * t).cos());
        let z = z_sh_start + (z_sh_end - z_sh_start) * t;
        let r = body_radius + (neck_radius - body_radius) * smooth;
        profile.push((z, r));
    }

    profile.push((z_top, neck_radius));
    profile.push((z_top, 0.0));
    build_lathe_mesh(name, &profile, 28)
}

/// Generates a double-walled open hollow cylindrical vessel `<mesh>` (outer wall, rounded lip, inner cavity).
pub fn emit_hollow_cylinder_mesh_asset(
    name: &str,
    radius: f64,
    half_height: f64,
    wall_thickness: f64,
) -> String {
    let r_out = radius;
    let r_in = (radius - wall_thickness).max(0.002);
    let z_bot = -half_height;
    let z_top = half_height;
    let z_in_bot = -half_height + wall_thickness;
    let bevel = (wall_thickness * 0.35).min(0.004);
    let r_mid = 0.5 * (r_out + r_in);

    let profile = [
        (z_bot, 0.0),
        (z_bot, r_out * 0.90),
        (z_bot + bevel, r_out),
        (z_top - bevel, r_out),
        (z_top, r_mid + (r_out - r_mid) * 0.5),
        (z_top, r_mid - (r_mid - r_in) * 0.5),
        (z_top - bevel, r_in),
        (z_in_bot + bevel, r_in),
        (z_in_bot, r_in * 0.90),
        (z_in_bot, 0.0),
    ];
    build_lathe_mesh(name, &profile, 32)
}
