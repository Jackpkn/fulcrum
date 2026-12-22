//! Safe Rust wrapper around the C11 MuJoCo offscreen RGB viewer (`mj_viewer.c`).

use fulcrum_types::{ObjectSlot, RobotTelemetry, UnlabeledCluster};
use std::collections::HashMap;
use std::ffi::CString;
use std::os::raw::c_char;
use std::path::{Path, PathBuf};

#[repr(C)]
struct FulcrumMjViewer {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ViewerObjDesc {
    kind: i32,
    qpos_adr: i32,
    slide_min: f64,
    slide_max: f64,
    local_center: [f64; 3],
    rest_centroid: [f64; 3],
    world_axis: [f64; 3],
    sorted_extents: [f64; 3],
    label: [c_char; 32],
}

impl Default for ViewerObjDesc {
    fn default() -> Self {
        Self {
            kind: 0,
            qpos_adr: -1,
            slide_min: 0.0,
            slide_max: 0.0,
            local_center: [0.0; 3],
            rest_centroid: [0.0; 3],
            world_axis: [0.0; 3],
            sorted_extents: [0.0; 3],
            label: [0; 32],
        }
    }
}

impl ViewerObjDesc {
    fn label_str(&self) -> String {
        let bytes: Vec<u8> = self
            .label
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

unsafe extern "C" {
    fn fulcrum_mj_viewer_load(xml_path: *const c_char) -> *mut FulcrumMjViewer;
    fn fulcrum_mj_viewer_free(v: *mut FulcrumMjViewer);
    fn fulcrum_mj_viewer_obj_count(v: *const FulcrumMjViewer) -> i32;
    fn fulcrum_mj_viewer_get_obj(
        v: *const FulcrumMjViewer,
        idx: i32,
        out: *mut ViewerObjDesc,
    ) -> i32;
    fn fulcrum_mj_viewer_begin_sync(
        v: *mut FulcrumMjViewer,
        q: *const f32,
        q_len: i32,
        jaw_width_m: f64,
    );
    fn fulcrum_mj_viewer_set_qpos1(v: *mut FulcrumMjViewer, qpos_adr: i32, val: f64);
    fn fulcrum_mj_viewer_set_free(
        v: *mut FulcrumMjViewer,
        qpos_adr: i32,
        pos: *const f64,
        quat: *const f64,
    );
    fn fulcrum_mj_viewer_forward(v: *mut FulcrumMjViewer);
    fn fulcrum_mj_viewer_render_rgb(
        v: *mut FulcrumMjViewer,
        cam_name: *const c_char,
        width: i32,
        height: i32,
        out_rgb: *mut u8,
        out_cam_pos: *mut f64,
        out_cam_mat: *mut f64,
        out_fovy_deg: *mut f64,
    ) -> i32;
}

pub struct RenderedCameraFrame {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    pub cam_pos: [f64; 3],
    pub cam_mat: [f64; 9],
    pub fovy_deg: f64,
}

pub struct SceneViewer {
    xml_path: PathBuf,
    ptr: *mut FulcrumMjViewer,
    free_objs: Vec<(ViewerObjDesc, [f64; 3])>,
    slide_objs: Vec<ViewerObjDesc>,
    static_centroids: Vec<[f64; 3]>,
}

// `FulcrumMjViewer` owns an isolated mjModel/mjData and is used synchronously under session mutex.
unsafe impl Send for SceneViewer {}

impl Drop for SceneViewer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { fulcrum_mj_viewer_free(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

impl SceneViewer {
    pub fn open(xml_path: impl AsRef<Path>) -> Result<Self, String> {
        let p = xml_path.as_ref().to_path_buf();
        let c_xml = CString::new(p.to_string_lossy().as_bytes())
            .map_err(|_| "Invalid XML path containing NUL byte".to_string())?;
        let ptr = unsafe { fulcrum_mj_viewer_load(c_xml.as_ptr()) };
        if ptr.is_null() {
            return Err(format!("Failed to load MuJoCo XML at {}", p.display()));
        }

        let n = unsafe { fulcrum_mj_viewer_obj_count(ptr) };
        let mut free_objs = Vec::new();
        let mut slide_objs = Vec::new();
        let mut static_centroids = Vec::new();
        for i in 0..n {
            let mut od = ViewerObjDesc::default();
            if unsafe { fulcrum_mj_viewer_get_obj(ptr, i, &mut od) } != 0 {
                continue;
            }
            match od.kind {
                0 => free_objs.push((od, od.rest_centroid)),
                1 => slide_objs.push(od),
                _ => static_centroids.push(od.rest_centroid),
            }
        }

        Ok(Self {
            xml_path: p,
            ptr,
            free_objs,
            slide_objs,
            static_centroids,
        })
    }

    pub fn xml_path(&self) -> &Path {
        &self.xml_path
    }

    pub fn sync_and_render(
        &mut self,
        camera: &str,
        width: usize,
        height: usize,
        telemetry: &RobotTelemetry,
        objects: &[ObjectSlot],
        clusters: &[UnlabeledCluster],
    ) -> Result<RenderedCameraFrame, String> {
        let q_len = (telemetry.dof as usize).min(telemetry.q.len());
        unsafe {
            fulcrum_mj_viewer_begin_sync(
                self.ptr,
                telemetry.q.as_ptr(),
                q_len as i32,
                telemetry.jaw_width_m as f64,
            );
        }

        let tagged: HashMap<&str, &ObjectSlot> =
            objects.iter().map(|o| (o.label_str(), o)).collect();
        let mut used = vec![false; clusters.len()];

        // Reserve static body clusters first (e.g. fixed catching bowl).
        for sc in &self.static_centroids {
            for (idx, cl) in clusters.iter().enumerate() {
                if !used[idx] && dist3_f32(&cl.centroid, sc) < 0.045 {
                    used[idx] = true;
                    break;
                }
            }
        }

        // Sync articulated sliding joints.
        for sl in &self.slide_objs {
            let lbl = sl.label_str();
            let centroid = if let Some(obj) = tagged.get(lbl.as_str()) {
                Some([
                    obj.pos_world[0] as f64,
                    obj.pos_world[1] as f64,
                    obj.pos_world[2] as f64,
                ])
            } else {
                let mut best_idx = None;
                let mut best_cost = 0.08;
                for (idx, cl) in clusters.iter().enumerate() {
                    if used[idx] {
                        continue;
                    }
                    let c = [
                        cl.centroid[0] as f64,
                        cl.centroid[1] as f64,
                        cl.centroid[2] as f64,
                    ];
                    let diff = [
                        c[0] - sl.rest_centroid[0],
                        c[1] - sl.rest_centroid[1],
                        c[2] - sl.rest_centroid[2],
                    ];
                    let proj = dot3(&diff, &sl.world_axis).clamp(sl.slide_min, sl.slide_max);
                    let perp = norm3(&[
                        diff[0] - proj * sl.world_axis[0],
                        diff[1] - proj * sl.world_axis[1],
                        diff[2] - proj * sl.world_axis[2],
                    ]);
                    let he_s = sort3_f32(&cl.half_extents);
                    let ext_err = norm3(&[
                        he_s[0] - sl.sorted_extents[0],
                        he_s[1] - sl.sorted_extents[1],
                        he_s[2] - sl.sorted_extents[2],
                    ]);
                    if perp > 0.045 || ext_err > 0.035 {
                        continue;
                    }
                    let cost = perp + 2.5 * ext_err;
                    if cost < best_cost {
                        best_cost = cost;
                        best_idx = Some(idx);
                    }
                }
                best_idx.map(|i| {
                    used[i] = true;
                    let c = &clusters[i].centroid;
                    [c[0] as f64, c[1] as f64, c[2] as f64]
                })
            };

            if let Some(c) = centroid {
                let diff = [
                    c[0] - sl.rest_centroid[0],
                    c[1] - sl.rest_centroid[1],
                    c[2] - sl.rest_centroid[2],
                ];
                let s = dot3(&diff, &sl.world_axis).clamp(sl.slide_min, sl.slide_max);
                unsafe { fulcrum_mj_viewer_set_qpos1(self.ptr, sl.qpos_adr, s) };
            }
        }

        // Sync free rigid objects: tagged match first, then shape+proximity cluster match.
        let mut unmatched = Vec::new();
        for (i, (od, last_c)) in self.free_objs.iter_mut().enumerate() {
            let lbl = od.label_str();
            if let Some(obj) = tagged.get(lbl.as_str()) {
                let c = [
                    obj.pos_world[0] as f64,
                    obj.pos_world[1] as f64,
                    obj.pos_world[2] as f64,
                ];
                let q = [
                    obj.quat_world[0] as f64,
                    obj.quat_world[1] as f64,
                    obj.quat_world[2] as f64,
                    obj.quat_world[3] as f64,
                ];
                Self::write_free(self.ptr, od, &c, &q);
                *last_c = c;
                for (idx, cl) in clusters.iter().enumerate() {
                    if !used[idx] && dist3_f32(&cl.centroid, &c) < 0.03 {
                        used[idx] = true;
                        break;
                    }
                }
            } else {
                unmatched.push(i);
            }
        }

        for i in unmatched {
            let (od, last_c) = self.free_objs[i];
            let mut best_idx = None;
            let mut best_cost = 0.55;
            for (idx, cl) in clusters.iter().enumerate() {
                if used[idx] {
                    continue;
                }
                let c = [
                    cl.centroid[0] as f64,
                    cl.centroid[1] as f64,
                    cl.centroid[2] as f64,
                ];
                let dist = dist3_f64(&c, &last_c);
                let he_s = sort3_f32(&cl.half_extents);
                let ext_err = norm3(&[
                    he_s[0] - od.sorted_extents[0],
                    he_s[1] - od.sorted_extents[1],
                    he_s[2] - od.sorted_extents[2],
                ]);
                if ext_err > 0.035 {
                    continue;
                }
                let cost = dist + 4.0 * ext_err;
                if cost < best_cost {
                    best_cost = cost;
                    best_idx = Some(idx);
                }
            }
            if let Some(idx) = best_idx {
                used[idx] = true;
                let cl = &clusters[idx];
                let c = [
                    cl.centroid[0] as f64,
                    cl.centroid[1] as f64,
                    cl.centroid[2] as f64,
                ];
                let q = [
                    cl.quat_world[0] as f64,
                    cl.quat_world[1] as f64,
                    cl.quat_world[2] as f64,
                    cl.quat_world[3] as f64,
                ];
                Self::write_free(self.ptr, &od, &c, &q);
                self.free_objs[i].1 = c;
            }
        }

        unsafe { fulcrum_mj_viewer_forward(self.ptr) };

        let c_cam = CString::new(camera.as_bytes())
            .unwrap_or_else(|_| CString::new("overhead_cam").unwrap());
        let mut rgb = vec![0u8; width * height * 3];
        let mut cam_pos = [0.0f64; 3];
        let mut cam_mat = [0.0f64; 9];
        let mut fovy_deg = 45.0f64;
        let rc = unsafe {
            fulcrum_mj_viewer_render_rgb(
                self.ptr,
                c_cam.as_ptr(),
                width as i32,
                height as i32,
                rgb.as_mut_ptr(),
                cam_pos.as_mut_ptr(),
                cam_mat.as_mut_ptr(),
                &mut fovy_deg,
            )
        };
        if rc != 0 {
            return Err(format!(
                "MuJoCo raycast render failed (rc={rc}) for camera {camera}"
            ));
        }

        Ok(RenderedCameraFrame {
            width,
            height,
            rgb,
            cam_pos,
            cam_mat,
            fovy_deg,
        })
    }

    fn write_free(
        ptr: *mut FulcrumMjViewer,
        od: &ViewerObjDesc,
        centroid: &[f64; 3],
        quat: &[f64; 4],
    ) {
        let r = quat_to_mat(quat);
        let lc = &od.local_center;
        let bpos = [
            centroid[0] - (r[0] * lc[0] + r[1] * lc[1] + r[2] * lc[2]),
            centroid[1] - (r[3] * lc[0] + r[4] * lc[1] + r[5] * lc[2]),
            centroid[2] - (r[6] * lc[0] + r[7] * lc[1] + r[8] * lc[2]),
        ];
        unsafe { fulcrum_mj_viewer_set_free(ptr, od.qpos_adr, bpos.as_ptr(), quat.as_ptr()) };
    }
}

fn quat_to_mat(q: &[f64; 4]) -> [f64; 9] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let (w, x, y, z) = if n > 1e-9 {
        (q[0] / n, q[1] / n, q[2] / n, q[3] / n)
    } else {
        (1.0, 0.0, 0.0, 0.0)
    };
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - w * z),
        2.0 * (x * z + w * y),
        2.0 * (x * y + w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
        2.0 * (x * z - w * y),
        2.0 * (y * z + w * x),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: &[f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn dist3_f64(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    norm3(&[a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

fn dist3_f32(a: &[f32; 3], b: &[f64; 3]) -> f64 {
    norm3(&[a[0] as f64 - b[0], a[1] as f64 - b[1], a[2] as f64 - b[2]])
}

fn sort3_f32(v: &[f32; 3]) -> [f64; 3] {
    let mut a = [v[0] as f64, v[1] as f64, v[2] as f64];
    a.sort_by(|x, y| x.total_cmp(y));
    a
}
