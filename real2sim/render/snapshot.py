"""Renders initial and gravity-settled MuJoCo physics previews from compiled `SceneSpec` XML."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from real2sim.models import SceneSpec
from real2sim.native_bridge import NativeSceneCompiler


@dataclass(frozen=True)
class RenderReport:
    initial_png: Path
    settled_png: Path
    comparison_png: Path
    settled_positions: dict[str, tuple[float, float, float]]
    max_displacement_m: float
    total_contacts_after_settle: int


class MujocoSnapshotRenderer:
    """Loads compiled Rust MJCF into MuJoCo, steps gravity settling, and renders comparison views."""

    def __init__(self, compiler: NativeSceneCompiler | None = None) -> None:
        self._compiler = compiler or NativeSceneCompiler()

    def render_and_settle(
        self,
        spec: SceneSpec,
        out_dir: Path,
        *,
        seed: int | None = None,
        settle_steps: int = 250,
        width: int = 640,
        height: int = 480,
        input_image_path: Path | None = None,
    ) -> RenderReport:
        if settle_steps < 1:
            raise ValueError("settle_steps must be >= 1")
        out_dir.mkdir(parents=True, exist_ok=True)

        base_xml = self._compiler.compile_xml(spec, seed=seed)
        xml_with_cam = _inject_preview_camera(base_xml, spec)
        model = mujoco.MjModel.from_xml_string(xml_with_cam)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        init_pos = _read_object_positions(model, data, spec)
        renderer = mujoco.Renderer(model, height=height, width=width)
        try:
            renderer.update_scene(data, camera="r2s_preview")
            rgb_init = renderer.render().copy()

            for _ in range(settle_steps):
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)

            renderer.update_scene(data, camera="r2s_preview")
            rgb_settled = renderer.render().copy()
        finally:
            renderer.close()

        settled_pos = _read_object_positions(model, data, spec)
        max_disp = max(
            (
                float(np.linalg.norm(np.array(settled_pos[k]) - np.array(init_pos[k])))
                for k in settled_pos
            ),
            default=0.0,
        )

        initial_png = out_dir / "sim_initial.png"
        settled_png = out_dir / "sim_settled.png"
        comparison_png = out_dir / "comparison_strip.png"

        Image.fromarray(rgb_init).save(initial_png)
        Image.fromarray(rgb_settled).save(settled_png)
        _save_comparison_strip(
            comparison_png,
            input_image_path=input_image_path,
            rgb_init=rgb_init,
            rgb_settled=rgb_settled,
            settle_steps=settle_steps,
            dt=float(model.opt.timestep),
        )

        return RenderReport(
            initial_png=initial_png,
            settled_png=settled_png,
            comparison_png=comparison_png,
            settled_positions=settled_pos,
            max_displacement_m=max_disp,
            total_contacts_after_settle=int(data.ncon),
        )


def _inject_preview_camera(xml: str, spec: SceneSpec) -> str:
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    if world is None:
        raise ValueError("Compiled MJCF missing <worldbody>")
    if root.find(".//camera[@name='r2s_preview']") is None:
        cx, cy, cz = spec.support.center_xyz
        hx, hy, hz = spec.support.half_extents
        # Front-edge elevated view facing +X so +Y sits on screen-left and -Y on screen-right.
        cam_pos = np.array([cx - max(0.72, hx * 1.95), cy, cz + hz + 0.42], dtype=np.float64)
        look_at = np.array([cx + 0.04, cy, cz + hz + 0.07], dtype=np.float64)
        xyaxes = _look_at_xyaxes(cam_pos, look_at)
        cam_el = ET.Element(
            "camera",
            {
                "name": "r2s_preview",
                "pos": f"{cam_pos[0]:.5f} {cam_pos[1]:.5f} {cam_pos[2]:.5f}",
                "xyaxes": " ".join(f"{v:.5f}" for v in xyaxes),
                "fovy": "46",
            },
        )
        world.insert(0, cam_el)
    return ET.tostring(root, encoding="unicode")


def _look_at_xyaxes(cam_pos: np.ndarray, target: np.ndarray) -> tuple[float, ...]:
    forward = target - cam_pos
    forward = forward / max(1e-9, float(np.linalg.norm(forward)))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    right = right / float(np.linalg.norm(right))
    up = np.cross(right, forward)
    return (
        float(right[0]),
        float(right[1]),
        float(right[2]),
        float(up[0]),
        float(up[1]),
        float(up[2]),
    )


def _read_object_positions(
    model: mujoco.MjModel, data: mujoco.MjData, spec: SceneSpec
) -> dict[str, tuple[float, float, float]]:
    out: dict[str, tuple[float, float, float]] = {}
    for obj in spec.objects:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj.id)
        if bid >= 0:
            p = data.xpos[bid]
            out[obj.id] = (float(p[0]), float(p[1]), float(p[2]))
    return out


def _save_comparison_strip(
    out_path: Path,
    *,
    input_image_path: Path | None,
    rgb_init: np.ndarray,
    rgb_settled: np.ndarray,
    settle_steps: int,
    dt: float,
) -> None:
    panels: list[tuple[str, Image.Image]] = []
    target_h, target_w = rgb_init.shape[0], rgb_init.shape[1]
    if input_image_path and input_image_path.is_file():
        src_img = Image.open(input_image_path).convert("RGB").resize((target_w, target_h))
        panels.append(("1. Input Photo", src_img))
    panels.append(("2. Sim Initial (t=0s)", Image.fromarray(rgb_init)))
    panels.append((f"3. Sim After Gravity ({settle_steps * dt:.2f}s)", Image.fromarray(rgb_settled)))

    strip = Image.new("RGB", (target_w * len(panels), target_h + 34), color=(18, 22, 28))
    draw = ImageDraw.Draw(strip)
    for idx, (label, img) in enumerate(panels):
        x0 = idx * target_w
        draw.text((x0 + 12, 8), label, fill=(235, 240, 248))
        strip.paste(img, (x0, 34))
    strip.save(out_path)
