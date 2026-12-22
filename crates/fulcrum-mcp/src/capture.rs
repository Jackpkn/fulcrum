//! Native Rust `capture_view` renderer with exact Set-of-Mark cluster overlays (zero Python).

use crate::png::{RgbCanvas, encode_base64, encode_rgb_png};
use crate::shm_client::LazyShmSession;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::Path;

pub fn capture_view_native(session: &mut LazyShmSession, args: &Value) -> Result<Value, String> {
    let cam = args
        .get("camera")
        .and_then(|v| v.as_str())
        .unwrap_or("overhead_cam");
    let width = args
        .get("width")
        .and_then(|v| v.as_u64())
        .unwrap_or(480)
        .clamp(160, 640) as usize;
    let height = args
        .get("height")
        .and_then(|v| v.as_u64())
        .unwrap_or(360)
        .clamp(120, 480) as usize;
    let xml_str =
        std::env::var("FULCRUM_SCENE_XML").unwrap_or_else(|_| "/tmp/fulcrum_scene.xml".to_string());
    let xml_path = Path::new(&xml_str);
    if !xml_path.is_file() {
        return Err(format!(
            "Scene XML missing at {}. Start `fulcrum_daemon` with `--export-xml {}` first.",
            xml_path.display(),
            xml_path.display()
        ));
    }

    let (mut frame, objects, clusters) =
        session.render_camera_view(xml_path, cam, width, height)?;

    let mut key_to_label: HashMap<(u64, u32), &str> = HashMap::new();
    for o in &objects {
        key_to_label.insert((o.key.class_hash, o.key.instance_id), o.label_str());
    }

    let mut projected = Vec::with_capacity(clusters.len());
    let mut canvas = RgbCanvas {
        width: frame.width as i32,
        height: frame.height as i32,
        buf: &mut frame.rgb,
    };

    for cl in &clusters {
        let tag = if cl.tagged_key.class_hash != 0 {
            key_to_label
                .get(&(cl.tagged_key.class_hash, cl.tagged_key.instance_id))
                .cloned()
        } else {
            None
        };
        let badge = match &tag {
            Some(lbl) => format!("[{}:{lbl}]", cl.cluster_id),
            None => format!("[{}]", cl.cluster_id),
        };
        let uv = project_world_point(
            &frame.cam_pos,
            &frame.cam_mat,
            frame.fovy_deg,
            frame.width,
            frame.height,
            &cl.centroid,
        );

        if let Some((u, v)) = uv {
            let accent = if tag.is_some() {
                [18, 138, 68]
            } else {
                [20, 24, 30]
            };
            canvas.draw_disc(u, v, 4, [255, 255, 255]);
            canvas.draw_disc(u, v, 2, accent);
            let by = (v - 22).max(12);
            for y in (by + 8)..=(v - 4) {
                canvas.set_px(u - 1, y, [255, 255, 255]);
                canvas.set_px(u + 1, y, [255, 255, 255]);
                canvas.set_px(u, y, accent);
            }
            let box_w = (badge.len() as i32) * 6 + 8;
            let bx0 = (u - box_w / 2).clamp(2, canvas.width - box_w - 2);
            canvas.fill_rect(bx0, by - 7, bx0 + box_w, by + 7, [255, 255, 255]);
            canvas.stroke_rect(bx0, by - 7, bx0 + box_w, by + 7, accent);
            canvas.draw_text(bx0 + 4, by - 3, &badge, accent);
        }

        projected.push(json!({
            "cluster_id": cl.cluster_id,
            "tagged_label": tag,
            "pixel_uv": uv.map(|(u, v)| json!([u, v])).unwrap_or(Value::Null),
            "centroid": round3(&cl.centroid),
            "half_extents": round3(&cl.half_extents),
            "quat_world": cl.quat_world,
        }));
    }

    let png_bytes = encode_rgb_png(frame.width as u32, frame.height as u32, &frame.rgb);
    let b64 = encode_base64(&png_bytes);
    let meta = json!({
        "camera": cam,
        "width": frame.width,
        "height": frame.height,
        "clusters": projected,
    });

    Ok(json!({
        "content": [
            { "type": "image", "data": b64, "mimeType": "image/png" },
            { "type": "text", "text": meta.to_string() }
        ]
    }))
}

fn project_world_point(
    cam_pos: &[f64; 3],
    cam_mat: &[f64; 9],
    fovy_deg: f64,
    width: usize,
    height: usize,
    pt: &[f32; 3],
) -> Option<(i32, i32)> {
    let dx = pt[0] as f64 - cam_pos[0];
    let dy = pt[1] as f64 - cam_pos[1];
    let dz = pt[2] as f64 - cam_pos[2];
    // Row-major cam_mat: cam_mat.T * (pt - cam_pos)
    let pcx = cam_mat[0] * dx + cam_mat[3] * dy + cam_mat[6] * dz;
    let pcy = cam_mat[1] * dx + cam_mat[4] * dy + cam_mat[7] * dz;
    let pcz = cam_mat[2] * dx + cam_mat[5] * dy + cam_mat[8] * dz;
    let depth = -pcz;
    if depth <= 0.04 {
        return None;
    }
    let fovy = fovy_deg.to_radians();
    let fy = 0.5 * (height as f64) / (0.5 * fovy).tan();
    let u = (0.5 * (width as f64) + fy * (pcx / depth)).round() as i32;
    let v = (0.5 * (height as f64) - fy * (pcy / depth)).round() as i32;
    if (4..(width as i32 - 4)).contains(&u) && (4..(height as i32 - 4)).contains(&v) {
        Some((u, v))
    } else {
        None
    }
}

fn round3(v: &[f32; 3]) -> [f64; 3] {
    [
        ((v[0] as f64) * 10000.0).round() / 10000.0,
        ((v[1] as f64) * 10000.0).round() / 10000.0,
        ((v[2] as f64) * 10000.0).round() / 10000.0,
    ]
}
