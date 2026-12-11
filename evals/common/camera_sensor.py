"""Calibrated live RGB camera renderer with Set-of-Mark unlabeled cluster projection.

Renders live `overhead_cam` and `wrist_cam` frames from the synced MuJoCo model using
exact pinhole camera intrinsics (`cam_xpos`, `cam_xmat`, `fovy`) and overlays unlabeled
3D cluster badges `[1], [2], [3]...` (or semantic tags once a VLM calls `tag_object`).
Zero ground-truth object names are ever leaked into the rendered frame or metadata.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from evals.common.scene_sync import SceneSyncHandles
from evals.common.shm_client import FulcrumShmClient


def _project_world_point(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    point_world: list[float],
    width: int,
    height: int,
) -> tuple[int, int] | None:
    cam_pos = data.cam_xpos[cam_id]
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3)
    # MuJoCo camera looks along -Z in camera frame, +X right, +Y up.
    p_cam = cam_mat.T @ (np.asarray(point_world, dtype=np.float64) - cam_pos)
    depth = -float(p_cam[2])
    if depth <= 0.04:
        return None
    fovy = math.radians(float(model.cam_fovy[cam_id]))
    fy = 0.5 * height / math.tan(0.5 * fovy)
    fx = fy
    u = int(round(0.5 * width + fx * (float(p_cam[0]) / depth)))
    v = int(round(0.5 * height - fy * (float(p_cam[1]) / depth)))
    if 4 <= u < width - 4 and 4 <= v < height - 4:
        return (u, v)
    return None


def capture_camera_png_b64(
    client: FulcrumShmClient,
    xml_path: str | Path = "/tmp/fulcrum_scene.xml",
    camera: str = "overhead_cam",
    width: int = 640,
    height: int = 480,
) -> tuple[str, dict[str, Any]]:
    """Render live RGB camera with Set-of-Mark unlabeled cluster badges `[1], [2], ...`."""
    xml_file = Path(xml_path)
    if not xml_file.is_file():
        raise FileNotFoundError(f"Scene XML missing at {xml_file}. Start fulcrum_daemon first.")

    world = client.observe_world()
    model = mujoco.MjModel.from_xml_path(str(xml_file))
    data = mujoco.MjData(model)
    SceneSyncHandles.from_model(model).apply(model, data, world)

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if cam_id < 0:
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam")
    if cam_id < 0:
        raise RuntimeError(f"Camera {camera!r} not found in {xml_file}")

    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.update_scene(data, camera=cam_id)
        rgb = renderer.render()
    finally:
        renderer.close()

    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)

    # Map tagged keys -> human labels for overlay clarity.
    key_to_label = {
        (o["class_hash"], o["instance_id"]): o["label"] for o in world.get("objects", [])
    }

    projected: list[dict[str, Any]] = []
    for cl in world.get("clusters", []):
        cid = cl["cluster_id"]
        tk = cl["tagged_key"]
        tag = key_to_label.get((tk["class_hash"], tk["instance_id"])) if tk["class_hash"] != "0x0" else None
        badge = f"[{cid}:{tag}]" if tag else f"[{cid}]"
        uv = _project_world_point(model, data, cam_id, cl["centroid"], width, height)
        if uv is not None:
            u, v = uv
            # Draw small crosshair dot on centroid + offset high-contrast pill badge above it
            # so the badge NEVER hides the object's true color/shape from the VLM!
            accent = (18, 138, 68) if tag else (20, 24, 30)
            draw.ellipse([u - 4, v - 4, u + 4, v + 4], outline=(255, 255, 255), width=2)
            draw.ellipse([u - 2, v - 2, u + 2, v + 2], fill=accent)
            by = max(14, v - 24)
            draw.line([u, v - 4, u, by + 9], fill=(255, 255, 255), width=2)
            draw.line([u, v - 4, u, by + 9], fill=accent, width=1)
            box_w = 7 * len(badge) + 10
            bx0 = max(2, min(width - box_w - 2, u - box_w // 2))
            draw.rectangle([bx0, by - 9, bx0 + box_w, by + 9], fill=(255, 255, 255), outline=accent, width=2)
            draw.text((bx0 + 5, by - 5), badge, fill=accent)
        projected.append(
            {
                "cluster_id": cid,
                "tagged_label": tag,
                "pixel_uv": list(uv) if uv is not None else None,
                "centroid": cl["centroid"],
                "half_extents": cl["half_extents"],
                "quat_world": cl["quat_world"],
            }
        )

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, {"camera": camera, "width": width, "height": height, "clusters": projected}


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Fulcrum Set-of-Mark camera frame as JSON.")
    parser.add_argument("--shm-path", default="/tmp/fulcrum_bus.shm")
    parser.add_argument("--xml-path", default="/tmp/fulcrum_scene.xml")
    parser.add_argument("--camera", default="overhead_cam")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    with FulcrumShmClient(args.shm_path) as client:
        b64, meta = capture_camera_png_b64(
            client,
            xml_path=args.xml_path,
            camera=args.camera,
            width=args.width,
            height=args.height,
        )
    print(json.dumps({"image_b64": b64, "meta": meta}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
