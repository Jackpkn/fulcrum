"""Offline check of Fulcrum's RGB-D tabletop perception on REAL captures with ground-truth object poses.

Data: NVIDIA HOPE-Image validation split (RealSense D415 RGB-D, 1920x1080, 50 scenes, 28 toy grocery
objects with manually annotated 6-DoF poses in the camera frame, cm) and its low-res object meshes
(CC BY-NC-SA 4.0, https://github.com/swtyree/hope-dataset). Depth is uint16 millimetres, as read by the
official preview.py (depth_scale = 1000).

Per frame the depth image and intrinsics are passed to the native Rust extractor the harness uses
(`NativeRgbdPerception.extract_clusters`, `fulcrum_rgbd_extract_clusters`). The camera frame is
gravity-aligned first: a RANSAC table plane is fitted to the depth cloud and the camera pose handed to
Rust is set so that the table is z=0 with +z up (the Rust table_z estimate should then be ~0).

GT reference: the object centre is the centre of the mesh's axis-aligned bounding box, transformed by the
annotated pose (not the pose origin). The origin offset is reported so the correction is visible.

    .venv/bin/python -m agent.real_rgbd_eval --data third_party/real_rgbd/hope/image \
        --meshes third_party/real_rgbd/hope/meshes --out videos/real_rgbd
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from agent.platforms.base import NativeRgbdPerception, RgbdFrame, RobotProfile  # noqa: E402

DEPTH_MM_TO_M = 0.001  # official preview.py: depth_scale = 1 / 0.001
WS_MIN = (-0.7, -0.7, -0.02)  # generous box around the table in the table frame (m)
WS_MAX = (0.7, 0.7, 0.5)
STRIDE_PX = 8  # harness default is 2; at 1080p stride 2 or 4 takes minutes or ~8 s per frame (see report)
VOXEL_M = 0.012  # harness default
MATCH_XY_M = 0.04  # cluster centroid within 4 cm (xy) of a GT centre counts as a detection
VIS_MIN = 0.25  # share of mesh vertices that project onto a valid, consistent depth pixel
DEPTH_TOL_M = 0.015  # consistency tolerance for the visibility test
ROUND_TOL = 0.12  # cylinder-like if two of the three mesh dims agree within 12 %
RIM_FIRE_M = 0.001  # rim fit "fired" when it moves the centroid by more than 1 mm
PLOT_FRAMES = ("scene_0000/0000", "scene_0003/0002", "scene_0006/0001", "scene_0008/0000")


# ----------------------------------------------------------------------------- data


def read_ply_vertices(path: Path) -> np.ndarray:
    """Vertex xyz of a PLY file (ascii or binary little-endian), in the file's units."""
    raw = path.read_bytes()
    end = raw.index(b"end_header") + len(b"end_header")
    end = raw.index(b"\n", end) + 1
    header = raw[:end].decode("ascii", "replace").splitlines()
    fmt = next(line.split()[1] for line in header if line.startswith("format"))
    n = int(next(line.split()[2] for line in header if line.startswith("element vertex")))
    props = []
    in_vertex = False
    for line in header:
        if line.startswith("element "):
            in_vertex = line.split()[1] == "vertex"
        elif in_vertex and line.startswith("property"):
            props.append(line.split()[1:])
    names = [p[-1] for p in props]
    if fmt == "ascii":
        lines = raw[end:].decode("ascii").splitlines()[:n]
        rows = np.asarray([r.split() for r in lines], dtype=np.float64)
        return rows[:, [names.index(k) for k in ("x", "y", "z")]]
    dtype_map = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1",
                 "char": "i1", "int8": "i1", "uint": "<u4", "uint32": "<u4", "int": "<i4", "int32": "<i4",
                 "ushort": "<u2", "uint16": "<u2", "short": "<i2", "int16": "<i2"}
    dt = np.dtype([(p[-1], dtype_map[p[0]]) for p in props])
    data = np.frombuffer(raw[end : end + dt.itemsize * n], dtype=dt)
    return np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)


def load_mesh(meshes_dir: Path, cls: str, cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Mesh stats in cm. HOPE meshes are .obj in cm; BOP models are .ply in mm."""
    if cls in cache:
        return cache[cls]
    if (meshes_dir / f"{cls}.ply").is_file():
        v_cm = read_ply_vertices(meshes_dir / f"{cls}.ply") / 10.0
    else:
        verts = []
        for line in (meshes_dir / f"{cls}.obj").read_text(errors="replace").splitlines():
            if line.startswith("v "):
                verts.append([float(v) for v in line.split()[1:4]])
        v_cm = np.asarray(verts, dtype=np.float64)
    lo, hi = v_cm.min(axis=0), v_cm.max(axis=0)
    cache[cls] = {
        "bbox_centre_cm": 0.5 * (lo + hi),
        "dims_m": np.sort(hi - lo) / 100.0,
        "verts_cm": v_cm[:: max(1, len(v_cm) // 800)],
        "round": _is_cylinder(hi - lo),
    }
    return cache[cls]


def _is_cylinder(dims: np.ndarray) -> bool:
    d = np.sort(dims)[::-1]
    return bool(
        abs(d[0] - d[1]) / d[0] <= ROUND_TOL
        or abs(d[1] - d[2]) / d[1] <= ROUND_TOL
        or abs(d[0] - d[2]) / d[0] <= ROUND_TOL
    )


def read_bop_frame(scene_dir: Path, img_id: int, cam: dict[str, Any], gt_list: list[dict[str, Any]]) -> dict[str, Any]:
    """One BOP test image: RGB, depth (uint16 * depth_scale mm) and GT poses (mm -> stored in cm)."""
    stem = f"{img_id:06d}"
    K = np.asarray(cam["cam_K"], dtype=np.float64).reshape(3, 3)
    depth_raw = np.asarray(Image.open(scene_dir / "depth" / f"{stem}.png"), dtype=np.float64)
    rgb = np.asarray(Image.open(scene_dir / "rgb" / f"{stem}.png").convert("RGB"), dtype=np.uint8)
    objects = []
    for g in gt_list:
        pose = np.eye(4)
        pose[:3, :3] = np.asarray(g["cam_R_m2c"], dtype=np.float64).reshape(3, 3)
        pose[:3, 3] = np.asarray(g["cam_t_m2c"], dtype=np.float64) / 10.0  # mm -> cm, as the HOPE poses
        objects.append({"class": f"obj_{int(g['obj_id']):06d}", "pose": pose.tolist()})
    return {
        "name": f"{scene_dir.name}/{stem}",
        "objects": objects,
        "fx": K[0, 0],
        "fy": K[1, 1],
        "cx": K[0, 2],
        "cy": K[1, 2],
        "depth_m": (depth_raw * float(cam.get("depth_scale", 1.0)) * DEPTH_MM_TO_M).astype(np.float32),
        "rgb": rgb,
    }


def read_frame(scene_json: Path) -> dict[str, Any]:
    annot = json.loads(scene_json.read_text())
    stem = scene_json.with_suffix("")
    intr = np.asarray(annot["camera"]["intrinsics"], dtype=np.float64)
    depth_raw = np.asarray(Image.open(f"{stem}_depth.png"), dtype=np.float64)
    rgb = np.asarray(Image.open(f"{stem}_rgb.jpg").convert("RGB"), dtype=np.uint8)
    return {
        "name": f"{scene_json.parent.name}/{scene_json.stem}",
        "objects": annot["objects"],
        "fx": intr[0, 0],
        "fy": intr[1, 1],
        "cx": intr[0, 2],
        "cy": intr[1, 2],
        "depth_m": (depth_raw * DEPTH_MM_TO_M).astype(np.float32),
        "rgb": rgb,
    }


# ----------------------------------------------------------------------- geometry


def backproject(depth_m: np.ndarray, fx: float, fy: float, cx: float, cy: float, stride: int = 8) -> np.ndarray:
    v, u = np.mgrid[0 : depth_m.shape[0] : stride, 0 : depth_m.shape[1] : stride]
    z = depth_m[::stride, ::stride]
    ok = z > 0
    z = z[ok].astype(np.float64)
    x = (u[ok] - cx) * z / fx
    y = (v[ok] - cy) * z / fy
    return np.stack([x, y, z], axis=1)


def fit_table_plane(pts: np.ndarray, rng: np.random.Generator, iters: int = 400, thr: float = 0.02):
    best_n, best_cnt = None, -1
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n = n / norm
        cnt = int((np.abs((pts - a) @ n) < thr).sum())
        if cnt > best_cnt:
            best_cnt, best_n = cnt, (a, n)
    p0, n = best_n
    for thr_pass in (thr, 0.01, 0.01):  # least-squares refit on the inliers, tightening the band
        inl = pts[np.abs((pts - p0) @ n) < thr_pass]
        p0 = inl.mean(axis=0)
        _, _, vt = np.linalg.svd(inl - p0, full_matrices=False)
        n = vt[-1]
    if n @ p0 > 0:  # the camera (origin) must lie on the +z side of the table
        n = -n
    return p0, n, len(inl) / len(pts)


def table_frame(p0: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Rotation R with rows (x, y, n): world = R (p_cam - p0)."""
    x = np.cross(n, [0.0, 1.0, 0.0])
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(n, [1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    y = np.cross(n, x)
    return np.stack([x, y, n], axis=0)


def obj_centre_cam(obj: dict[str, Any], mesh: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return (mesh-bbox-centre in camera frame, pose origin in camera frame), metres."""
    pose = np.asarray(obj["pose"], dtype=np.float64)
    rot, t = pose[:3, :3], pose[:3, 3]
    centre = (rot @ mesh["bbox_centre_cm"] + t) / 100.0
    return centre, t / 100.0


def visible_fraction(obj: dict[str, Any], mesh: dict[str, Any], frame: dict[str, Any]) -> float:
    pose = np.asarray(obj["pose"], dtype=np.float64)
    v = (pose[:3, :3] @ mesh["verts_cm"].T + pose[:3, 3:4]).T / 100.0
    z = v[:, 2]
    u = np.round(frame["fx"] * v[:, 0] / z + frame["cx"]).astype(int)
    w = np.round(frame["fy"] * v[:, 1] / z + frame["cy"]).astype(int)
    h_img, w_img = frame["depth_m"].shape
    inb = (z > 0) & (u >= 0) & (u < w_img) & (w >= 0) & (w < h_img)
    ok = np.zeros(len(z), dtype=bool)
    ui, wi = u[inb], w[inb]
    d_obs = frame["depth_m"][wi, ui]
    ok[inb] = (d_obs > 0) & (np.abs(d_obs - z[inb]) < DEPTH_TOL_M)
    return float(ok.mean())


# ----------------------------------------------------------------- perception call


def run_extractor(rgbd: NativeRgbdPerception, depth_m: np.ndarray, frame: dict[str, Any], p0: np.ndarray, rot: np.ndarray):
    rf = RgbdFrame(
        camera="hope_realsense_d415",
        rgb=frame["rgb"],
        depth_m=depth_m,
        fx=float(frame["fx"]),
        fy=float(frame["fy"]),
        cx=float(frame["cx"]),
        cy=float(frame["cy"]),
        z_sign=1.0,  # OpenCV convention, as the HOPE poses and preview.py use
        cam_pos=tuple(float(v) for v in (-rot @ p0)),
        cam_rot=tuple(float(v) for v in rot.reshape(-1)),
    )
    profile = RobotProfile(
        name="hope_eval",
        dof=0,
        table_z_m=0.0,
        arm_base_xyz=(0.0, 0.0, 0.0),
        gripper_max_width_m=0.1,
        workspace_min_m=WS_MIN,
        workspace_max_m=WS_MAX,
    )
    return rgbd.extract_clusters(rf, profile, stride_px=STRIDE_PX, voxel_size_m=VOXEL_M)


def apply_depth_condition(depth_m: np.ndarray, sigma_mm: float, drop: float, rng: np.random.Generator) -> np.ndarray:
    out = depth_m.copy()
    valid = out > 0
    if sigma_mm > 0:
        out[valid] += rng.normal(0.0, sigma_mm * DEPTH_MM_TO_M, size=int(valid.sum())).astype(np.float32)
    if drop > 0:
        out[rng.random(out.shape) < drop] = 0.0
    return np.clip(out, 0.0, None)


# ---------------------------------------------------------------- matching/metrics


def match_frame(gts: list[dict[str, Any]], clusters: list[dict[str, Any]]) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching of visible GT centres to cluster centroids (xy distance)."""
    pairs = []
    for gi, g in enumerate(gts):
        for ci, c in enumerate(clusters):
            d = float(np.hypot(g["centre_w"][0] - c["centroid"][0], g["centre_w"][1] - c["centroid"][1]))
            if d <= MATCH_XY_M:
                pairs.append((d, gi, ci))
    used_g, used_c, out = set(), set(), []
    for d, gi, ci in sorted(pairs):
        if gi in used_g or ci in used_c:
            continue
        used_g.add(gi)
        used_c.add(ci)
        out.append((gi, ci, d))
    return out


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_cls: dict[str, dict[str, Any]] = {}
    for r in records:
        b = by_cls.setdefault(r["cls"], {"visible": 0, "detected": 0, "xy_err_cm": [], "z_err_cm": [], "ext_ratio": []})
        b["visible"] += 1
        if r["matched"]:
            b["detected"] += 1
            b["xy_err_cm"].append(r["xy_err_m"] * 100)
            b["z_err_cm"].append(r["z_err_m"] * 100)
            b["ext_ratio"].append(r["ext_ratio"])
    rows = {}
    for cls, b in sorted(by_cls.items()):
        xy = np.asarray(b["xy_err_cm"]) if b["xy_err_cm"] else np.array([np.nan])
        rows[cls] = {
            "visible": b["visible"],
            "detected": b["detected"],
            "detection_rate": round(b["detected"] / b["visible"], 3),
            "xy_err_cm_median": round(float(np.nanmedian(xy)), 2),
            "xy_err_cm_p90": round(float(np.nanpercentile(xy, 90)), 2),
            "z_err_cm_median": round(float(np.nanmedian(b["z_err_cm"])) if b["z_err_cm"] else float("nan"), 2),
            "extent_ratio_median": round(float(np.nanmedian(b["ext_ratio"])) if b["ext_ratio"] else float("nan"), 3),
            "round": any(r["round"] for r in records if r["cls"] == cls),
        }
    total_vis = sum(r["visible"] for r in rows.values())
    total_det = sum(r["detected"] for r in rows.values())
    xy_all = [r["xy_err_m"] * 100 for r in records if r["matched"]]
    return {
        "per_class": rows,
        "overall": {
            "visible_objects": total_vis,
            "detected": total_det,
            "detection_rate": round(total_det / max(1, total_vis), 3),
            "xy_err_cm_median": round(float(np.median(xy_all)), 2) if xy_all else None,
            "xy_err_cm_p90": round(float(np.percentile(xy_all, 90)), 2) if xy_all else None,
        },
    }


# ----------------------------------------------------------------------- driver


def evaluate(
    frames: list[dict[str, Any]],
    rgbd: NativeRgbdPerception,
    meshes_dir: Path,
    cache: dict[str, dict[str, Any]],
    sigma_mm: float = 0.0,
    drop: float = 0.0,
    seed: int = 0,
    parent: NativeRgbdPerception | None = None,
    collect_plots: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    rim_ab: list[dict[str, Any]] = []
    plane_stats: list[dict[str, Any]] = []
    plots: dict[str, Any] = {}
    n_clusters: list[int] = []
    times_ms: list[float] = []
    max_pts: list[int] = []
    stack_frames: list[str] = []
    for fr in frames:
        p0, n, inlier = fit_table_plane(backproject(fr["depth_m"], fr["fx"], fr["fy"], fr["cx"], fr["cy"]), rng)
        rot = table_frame(p0, n)
        plane_stats.append({"frame": fr["name"], "inlier_frac": round(inlier, 3), "normal_tilt_deg": round(float(np.degrees(np.arccos(abs(n[2])))), 1)})
        dm = apply_depth_condition(fr["depth_m"], sigma_mm, drop, rng)
        t0 = time.perf_counter()
        table_z, clusters = run_extractor(rgbd, dm, fr, p0, rot)
        times_ms.append(1000.0 * (time.perf_counter() - t0))
        max_pts.append(max((c["point_count"] for c in clusters), default=0))
        n_clusters.append(len(clusters))
        gts = []
        for o in fr["objects"]:
            mesh = load_mesh(meshes_dir, o["class"], cache)
            vis = visible_fraction(o, mesh, fr)
            centre_c, origin_c = obj_centre_cam(o, mesh)
            centre_w = rot @ (centre_c - p0)
            vw = rot @ ((np.asarray(o["pose"])[:3, :3] @ mesh["verts_cm"].T + np.asarray(o["pose"])[:3, 3:4]).T / 100.0 - p0).T
            gts.append({"cls": o["class"], "round": mesh["round"], "vis": vis, "centre_w": centre_w,
                        "origin_offset_cm": float(np.linalg.norm(origin_c - centre_c) * 100), "dims": mesh["dims_m"],
                        "zmin": float(vw[2].min()), "zmax": float(vw[2].max()),
                        "rad": float(np.hypot(vw[0] - centre_w[0], vw[1] - centre_w[1]).max())})
        visible = [g for g in gts if g["vis"] >= VIS_MIN]
        stacked = stacked_flags(visible)
        if any(stacked):
            stack_frames.append(fr["name"])
        matches = match_frame(visible, clusters)
        matched_g = {gi: (ci, d) for gi, ci, d in matches}
        p_clusters = run_extractor(parent, dm, fr, p0, rot)[1] if (parent is not None and matches) else None
        for gi, g in enumerate(visible):
            rec = {"frame": fr["name"], "cls": g["cls"], "round": g["round"], "matched": gi in matched_g, "vis": g["vis"],
                   "stacked": stacked[gi]}
            if gi in matched_g:
                ci, _ = matched_g[gi]
                c = clusters[ci]
                dxy = c["centroid"][:2]
                rec["xy_err_m"] = float(np.hypot(dxy[0] - g["centre_w"][0], dxy[1] - g["centre_w"][1]))
                rec["z_err_m"] = float(abs(c["centroid"][2] - g["centre_w"][2]))
                cdims = np.sort(2.0 * np.asarray(c["half_extents"]))
                rec["ext_ratio"] = float(np.median(cdims / np.maximum(g["dims"], 1e-3)))
                if p_clusters is not None:
                    pc = nearest(p_clusters, c["centroid"])
                    if pc is not None:
                        pe = float(np.hypot(pc["centroid"][0] - g["centre_w"][0], pc["centroid"][1] - g["centre_w"][1]))
                        moved = float(np.hypot(dxy[0] - pc["centroid"][0], dxy[1] - pc["centroid"][1]))
                        rim_ab.append({"cls": g["cls"], "round": g["round"], "fired": moved > RIM_FIRE_M,
                                       "moved_cm": moved * 100, "err_parent_cm": pe * 100, "err_new_cm": rec["xy_err_m"] * 100})
            records.append(rec)
        if collect_plots and fr["name"] in PLOT_FRAMES:
            plots[fr["name"]] = {"fr": fr, "rot": rot, "p0": p0, "clusters": clusters, "gts": gts, "matches": matches, "visible": visible}
    out: dict[str, Any] = {
        "condition": {"depth_noise_sigma_mm": sigma_mm, "depth_dropout": drop},
        "frames": len(frames),
        "clusters_per_frame_median": float(np.median(n_clusters)),
        "extract_ms_per_frame_median": round(float(np.median(times_ms)), 1),
        "extract_ms_per_frame_max": round(float(np.max(times_ms)), 1),
        "largest_cluster_points_median": int(np.median(max_pts)),
        "stacked": {"frames_with_stack": len(stack_frames),
                    "stacked_visible_objects": sum(1 for r in records if r["stacked"]),
                    "detected_stacked": sum(1 for r in records if r["stacked"] and r["matched"]),
                    "detected_unstacked": sum(1 for r in records if not r["stacked"] and r["matched"]),
                    "unstacked_visible": sum(1 for r in records if not r["stacked"])},
        **summarise(records),
        "_records": records,
        "_plane": plane_stats,
        "_plots": plots,
    }
    if parent is not None:
        out["rim_fit_ab"] = rim_fit_summary(rim_ab)
        out["_rim_rows"] = rim_ab
    return out


def stacked_flags(objs: list[dict[str, Any]]) -> list[bool]:
    """GT stack: an object resting on another (overlapping footprint, its bottom at or above the other's top)."""
    flags = [False] * len(objs)
    for i, a in enumerate(objs):
        for j, b in enumerate(objs):
            if i == j or a["zmin"] <= b["zmin"]:
                continue  # a is the upper one
            d_xy = float(np.hypot(a["centre_w"][0] - b["centre_w"][0], a["centre_w"][1] - b["centre_w"][1]))
            if d_xy < 0.8 * max(a["rad"], b["rad"]) and a["zmin"] > b["zmax"] - 0.02 and a["zmin"] > b["zmin"] + 0.05:
                flags[i] = flags[j] = True
    return flags


def nearest(clusters: list[dict[str, Any]], centroid: list[float]) -> dict[str, Any] | None:
    best, bd = None, 0.03
    for c in clusters:
        d = float(np.hypot(c["centroid"][0] - centroid[0], c["centroid"][1] - centroid[1]))
        if d < bd:
            best, bd = c, d
    return best


def rim_fit_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def block(sel: list[dict[str, Any]]) -> dict[str, Any]:
        if not sel:
            return {"n": 0}
        fired = [r for r in sel if r["fired"]]
        return {
            "n": len(sel),
            "fired": len(fired),
            "fired_rate": round(len(fired) / len(sel), 3),
            "xy_err_cm_parent_median": round(float(np.median([r["err_parent_cm"] for r in sel])), 2),
            "xy_err_cm_rim_median": round(float(np.median([r["err_new_cm"] for r in sel])), 2),
            "improved_when_fired": sum(1 for r in fired if r["err_new_cm"] < r["err_parent_cm"]),
            "worse_when_fired": sum(1 for r in fired if r["err_new_cm"] > r["err_parent_cm"]),
        }

    return {"round_cylinders": block([r for r in rows if r["round"]]), "all_classes": block(rows)}


# ------------------------------------------------------------------------ plots


def draw_plot(plot: dict[str, Any], out_path: Path) -> None:
    fr, rot, p0 = plot["fr"], plot["rot"], plot["p0"]
    img = Image.fromarray(fr["rgb"]).convert("RGB")
    draw = ImageDraw.Draw(img)

    def proj_w(p_w: np.ndarray):
        pc = rot.T @ p_w + p0
        return fr["fx"] * pc[0] / pc[2] + fr["cx"], fr["fy"] * pc[1] / pc[2] + fr["cy"]

    matched_g = {gi for gi, _, _ in plot["matches"]}
    for gi, g in enumerate(plot["visible"]):
        u, v = proj_w(g["centre_w"])
        draw.line([(u - 14, v), (u + 14, v)], fill=(0, 255, 0), width=4)
        draw.line([(u, v - 14), (u, v + 14)], fill=(0, 255, 0), width=4)
        draw.text((u + 16, v - 8), f"{g['cls']}{'' if gi in matched_g else ' (missed)'}", fill=(0, 255, 0))
    for ci, c in enumerate(plot["clusters"]):
        u, v = proj_w(np.asarray(c["centroid"]))
        draw.ellipse([u - 8, v - 8, u + 8, v + 8], outline=(255, 40, 40), width=4)
        draw.text((u + 10, v + 6), f"c{c['cluster_id']} n={c['point_count']}", fill=(255, 60, 60))
    for gi, ci, d in plot["matches"]:
        g = plot["visible"][gi]
        c = plot["clusters"][ci]
        ug, vg = proj_w(g["centre_w"])
        uc, vc = proj_w(np.asarray(c["centroid"]))
        draw.line([(ug, vg), (uc, vc)], fill=(255, 255, 0), width=2)
    img = img.resize((960, 540))
    img.save(out_path)


# ------------------------------------------------------------------------- main


def read_bop_scenes(root: Path, every: int, limit: int, offset: int = 0) -> list[dict[str, Any]]:
    """BOP test scenes (root/<scene_id>/{rgb,depth,scene_camera.json,scene_gt.json}), every k-th image
    starting at image index `offset` (held-out frames use offset 4 with every 9)."""
    frames: list[dict[str, Any]] = []
    for scene_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit()):
        cams = json.loads((scene_dir / "scene_camera.json").read_text())
        gts = json.loads((scene_dir / "scene_gt.json").read_text())
        for img_id in sorted(int(k) for k in gts)[offset::every]:
            frames.append(read_bop_frame(scene_dir, img_id, cams[str(img_id)], gts[str(img_id)]))
            if limit and len(frames) >= limit:
                return frames
    return frames


def dataset_metadata(fmt, data):
    if fmt == "bop":
        return {"name": data.parent.name, "format": "BOP", "depth": "scene_camera depth_scale in mm"}
    return {"name": "NVIDIA HOPE-Image validation split", "license": "CC BY-NC-SA 4.0",
            "url": "https://github.com/swtyree/hope-dataset", "camera": "RealSense D415, 1920x1080, depth uint16 mm"}


def finite_metrics(value):
    """An unavailable error for a class without matches is JSON null."""
    if isinstance(value, dict):
        return {key: finite_metrics(v) for key, v in value.items()}
    if isinstance(value, list):
        return [finite_metrics(v) for v in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def main() -> None:
    global STRIDE_PX, PLOT_FRAMES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--format", choices=("hope", "bop"), default="hope")
    ap.add_argument("--data", type=Path, required=True, help="HOPE: image split dir; BOP: test scene root (e.g. test/)")
    ap.add_argument("--meshes", type=Path, required=True, help="HOPE: meshes/ (.obj cm); BOP: models/ (.ply mm)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", default="hope", help="PNG name prefix")
    ap.add_argument("--parent-lib", type=Path, default=None, help="libfulcrum_mujoco built before the rim fit (A/B)")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N frames (0 = all)")
    ap.add_argument("--every", type=int, default=1, help="BOP: keep every k-th image of each scene")
    ap.add_argument("--offset", type=int, default=0, help="BOP: first image index of the every-k selection")
    ap.add_argument("--lib", type=Path, default=None, help="native library to evaluate (default: target/release)")
    ap.add_argument("--stride", type=int, default=STRIDE_PX, help="stride_px passed to the native extractor")
    ap.add_argument("--no-sweep", action="store_true", help="skip the depth noise / dropout sweep")
    args = ap.parse_args()
    STRIDE_PX = args.stride

    t0 = time.time()
    if args.format == "hope":
        scene_jsons = sorted(args.data.glob("scene_*/*.json"))
        frames = [read_frame(p) for p in (scene_jsons[: args.limit] if args.limit else scene_jsons)]
    else:
        frames = read_bop_scenes(args.data, args.every, args.limit, args.offset)
        first_per_scene: dict[str, str] = {}
        for f in frames:
            first_per_scene.setdefault(f["name"].split("/")[0], f["name"])
        PLOT_FRAMES = tuple(list(first_per_scene.values())[:4])
    rgbd = NativeRgbdPerception(args.lib)
    parent = NativeRgbdPerception(args.parent_lib) if args.parent_lib else None
    cache: dict[str, dict[str, Any]] = {}

    base = evaluate(frames, rgbd, args.meshes, cache, parent=parent, collect_plots=True)
    plots = base.pop("_plots")
    base.pop("_records")
    plane = base.pop("_plane")
    base.pop("_rim_rows", None)

    sweep = []
    for sigma in ((3.0, 6.0, 10.0) if not args.no_sweep else ()):
        r = evaluate(frames, rgbd, args.meshes, cache, sigma_mm=sigma, seed=1)
        sweep.append(_strip(r, "noise"))
    for drop in ((0.2, 0.4, 0.6) if not args.no_sweep else ()):
        r = evaluate(frames, rgbd, args.meshes, cache, drop=drop, seed=2)
        sweep.append(_strip(r, "dropout"))

    args.out.mkdir(parents=True, exist_ok=True)
    for name in PLOT_FRAMES:
        if name in plots:
            draw_plot(plots[name], args.out / f"{args.prefix}_{name.replace('/', '_')}.png")

    offsets = [float(np.linalg.norm(np.asarray(o["pose"])[:3, :3] @ cache[o["class"]]["bbox_centre_cm"]))
               for f in frames for o in f["objects"]]
    summary = {
        "dataset": dataset_metadata(args.format, args.data),
        "scope": {"frames": len(frames), "scenes": len({f["name"].split("/")[0] for f in frames}),
                  "match_xy_m": MATCH_XY_M, "visible_min_vertex_frac": VIS_MIN, "stride_px": STRIDE_PX, "voxel_m": VOXEL_M,
                  "workspace_min_m": WS_MIN, "workspace_max_m": WS_MAX},
        "baseline": base,
        "baseline_mesh_origin_offset_cm_median": round(float(np.median(offsets)), 3),
        "table_plane_inlier_frac_median": round(float(np.median([p["inlier_frac"] for p in plane])), 3),
        "table_plane_tilt_deg_median": round(float(np.median([p["normal_tilt_deg"] for p in plane])), 1),
        "conditions": sweep,
        "seconds": round(time.time() - t0, 1),
    }
    summary = finite_metrics(summary)
    (args.out / f"{args.prefix}_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps({k: summary[k] for k in ("scope", "baseline", "conditions")}, indent=1)[:6000])
    print(f"wrote {args.out} in {summary['seconds']} s")


def _strip(r: dict[str, Any], kind: str) -> dict[str, Any]:
    r.pop("_records", None)
    r.pop("_plane", None)
    r.pop("_plots", None)
    r["kind"] = kind
    return r


if __name__ == "__main__":
    main()
