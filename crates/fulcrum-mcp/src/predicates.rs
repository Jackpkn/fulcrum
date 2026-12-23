//! Pure-geometry 3D containment predicates (`INSIDE`, `ON`, `ON_TABLE`, `HELD`), gripper
//! state summaries, and volumetric object readouts computed directly from SHM snapshots.

use serde_json::{Value, json};

pub fn enrich_world_state(mut world: Value) -> Value {
    let table_z = world.get("table_z").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let objs = world
        .get("objects")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    let gripper = compute_gripper_summary(&world, &objs);
    let containment = compute_containment(&objs);
    let blockers = compute_blockers(&objs);
    let readouts: Vec<Value> = objs
        .iter()
        .enumerate()
        .map(|(i, o)| enrich_readout(o, i, table_z))
        .collect();

    if let Some(map) = world.as_object_mut() {
        map.insert("gripper_state".to_string(), gripper);
        map.insert("containment".to_string(), Value::Array(containment));
        map.insert("workspace_blockers".to_string(), Value::Array(blockers));
        map.insert("readouts".to_string(), Value::Array(readouts));
    }
    world
}

/// Pure-geometry `CLEAR` / `BLOCKED` status for each non-held tabletop object: flags items that
/// have another rigid body resting on top of them or standing taller immediately alongside.
fn compute_blockers(objs: &[Value]) -> Vec<Value> {
    let mut out = Vec::with_capacity(objs.len());
    for (i, obj) in objs.iter().enumerate() {
        let lbl = obj
            .get("label")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("obj_{i}"));
        if obj.get("visibility").and_then(|v| v.as_str()) == Some("HeldByGripper") {
            continue;
        }
        let (Some(p), Some(he)) = (
            extract_vec3(obj, "pos_world"),
            extract_vec3(obj, "half_extents"),
        ) else {
            continue;
        };
        let obj_top = p[2] + he[2];
        let mut blocked_by = Vec::new();
        for (j, other) in objs.iter().enumerate() {
            if i == j || other.get("visibility").and_then(|v| v.as_str()) == Some("HeldByGripper") {
                continue;
            }
            let (Some(op), Some(ohe)) = (
                extract_vec3(other, "pos_world"),
                extract_vec3(other, "half_extents"),
            ) else {
                continue;
            };
            let olbl = other
                .get("label")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| format!("obj_{j}"));
            let other_bot = op[2] - ohe[2];
            let other_top = op[2] + ohe[2];
            let dx = (p[0] - op[0]).abs();
            let dy = (p[1] - op[1]).abs();
            let stacked_above =
                dx <= he[0] + 0.015 && dy <= he[1] + 0.015 && (other_bot - obj_top).abs() <= 0.035;
            let side_wall = dx <= he[0] + ohe[0] + 0.038
                && dy <= he[1] + ohe[1] + 0.038
                && other_top > obj_top + 0.025
                && !obj
                    .get("is_container")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
            if stacked_above || side_wall {
                blocked_by.push(olbl);
            }
        }
        let clear = blocked_by.is_empty();
        out.push(json!({
            "subject": lbl,
            "status": if clear { "CLEAR" } else { "BLOCKED" },
            "blocked_by": blocked_by,
        }));
    }
    out
}

fn extract_vec3(obj: &Value, key: &str) -> Option<[f64; 3]> {
    let arr = obj.get(key)?.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    Some([arr[0].as_f64()?, arr[1].as_f64()?, arr[2].as_f64()?])
}

fn compute_gripper_summary(world: &Value, objs: &[Value]) -> Value {
    let jaw_m = world
        .get("telemetry")
        .and_then(|t| t.get("jaw_width_m"))
        .and_then(|v| v.as_f64());
    let held: Option<&str> = objs
        .iter()
        .find(|o| o.get("visibility").and_then(|v| v.as_str()) == Some("HeldByGripper"))
        .and_then(|o| o.get("label").and_then(|v| v.as_str()));

    if let Some(lbl) = held {
        let jaw_txt = jaw_m
            .map(|j| format!(", jaw={:.1}mm", j * 1000.0))
            .unwrap_or_default();
        return json!({
            "holding": true,
            "held_label": lbl,
            "text": format!("HOLDING {lbl}{jaw_txt}"),
        });
    }
    let jaw_txt = jaw_m
        .map(|j| format!(" ({:.1}mm)", j * 1000.0))
        .unwrap_or_default();
    json!({
        "holding": false,
        "held_label": Value::Null,
        "text": format!("EMPTY / OPEN{jaw_txt}"),
    })
}

fn compute_containment(objs: &[Value]) -> Vec<Value> {
    let mut relations = Vec::new();
    for (i, obj) in objs.iter().enumerate() {
        let lbl = obj
            .get("label")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("obj_{i}"));
        if obj.get("visibility").and_then(|v| v.as_str()) == Some("HeldByGripper") {
            relations.push(json!({
                "subject": lbl,
                "relation": "HELD",
                "target": "gripper",
                "text": format!("{lbl} is HELD by gripper"),
            }));
            continue;
        }
        let Some(p) = extract_vec3(obj, "pos_world") else {
            continue;
        };
        let Some(he) = extract_vec3(obj, "half_extents") else {
            continue;
        };
        let obj_bot = p[2] - he[2];
        let mut placed: Option<Value> = None;

        for (j, other) in objs.iter().enumerate() {
            if i == j {
                continue;
            }
            let Some(op) = extract_vec3(other, "pos_world") else {
                continue;
            };
            let Some(ohe) = extract_vec3(other, "half_extents") else {
                continue;
            };
            let olbl = other
                .get("label")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| format!("obj_{j}"));
            let dx = (p[0] - op[0]).abs();
            let dy = (p[1] - op[1]).abs();
            if dx <= ohe[0] + 0.015 && dy <= ohe[1] + 0.015 {
                let other_top = op[2] + ohe[2];
                let other_bot = op[2] - ohe[2];
                let is_cont = other
                    .get("is_container")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if is_cont
                    && ohe[2] >= 0.020
                    && obj_bot >= other_bot - 0.015
                    && p[2] <= other_top + 0.045
                {
                    placed = Some(json!({
                        "subject": lbl,
                        "relation": "INSIDE",
                        "target": olbl,
                        "text": format!("{lbl} at ({:.3}, {:.3}) is INSIDE {olbl}", p[0], p[1]),
                    }));
                    break;
                }
                if (obj_bot - other_top).abs() <= 0.038 && p[2] > op[2] + 0.008 {
                    placed = Some(json!({
                        "subject": lbl,
                        "relation": "ON",
                        "target": olbl,
                        "text": format!("{lbl} at ({:.3}, {:.3}) is ON {olbl}", p[0], p[1]),
                    }));
                    break;
                }
            }
        }
        if let Some(rel) = placed {
            relations.push(rel);
        } else {
            relations.push(json!({
                "subject": lbl,
                "relation": "ON_TABLE",
                "target": "table",
                "text": format!("{lbl} at ({:.3}, {:.3}) is ON_TABLE", p[0], p[1]),
            }));
        }
    }
    relations
}

fn enrich_readout(obj: &Value, idx: usize, table_z: f64) -> Value {
    let lbl = obj
        .get("label")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .unwrap_or_else(|| format!("obj_{idx}"));
    let pos = extract_vec3(obj, "pos_world").unwrap_or([0.0; 3]);
    let he = extract_vec3(obj, "half_extents").unwrap_or([0.0; 3]);
    let top_z = ((pos[2] + he[2]) * 10000.0).round() / 10000.0;
    let bot_z = (pos[2] - he[2]).max(table_z);
    let bot_z = (bot_z * 10000.0).round() / 10000.0;
    let major = he[0].max(he[1]);
    let minor = he[0].min(he[1]);
    json!({
        "label": lbl,
        "track_id": obj.get("track_id").and_then(|v| v.as_u64()).unwrap_or(0),
        "top_z": top_z,
        "bottom_z": bot_z,
        "height_mm": (he[2] * 2000.0 * 10.0).round() / 10.0,
        "extent_major_mm": (major * 2000.0 * 10.0).round() / 10.0,
        "extent_minor_mm": (minor * 2000.0 * 10.0).round() / 10.0,
        "is_container": obj.get("is_container").and_then(|v| v.as_bool()).unwrap_or(false),
    })
}
