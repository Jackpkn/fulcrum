"""Environment-side robustness perturbations for LIBERO (benchmark option `--perturb kind:level`).

Applied by `LiberoAdapter.reset()` right after `set_init_state` and before the settling steps and
the first observation. The harness never reads the spec: it only sees the perturbed scene.

Ranges follow LIBERO-Plus (arXiv 2510.13626, Appendix A.3-A.5):
  camera  C1 distance 1.01-2.00x along the optical axis, C2 spherical azimuth/elevation 15-75 deg,
          C3 orientation 2-10 deg (yaw/pitch/roll)
  lighting L1 diffuse colour, L2 direction, L3 specular intensity, L4 shadows (on/off)
  robot_init random joint-position offsets 0.1-0.5 (rad)
  layout  O1/O2 object pose changes (LIBERO-Plus gives no numbers; we use 2/5/10 cm xy offsets)
The small/medium/large levels below are our own picks inside those ranges (LIBERO-Plus publishes no level table).

Camera calibration: the perturbation edits the MuJoCo camera itself (model.cam_pos / cam_quat). The
harness reads `cam_xpos`, `cam_xmat` and `cam_fovy` from the live sim every frame, so it sees the moved
camera exactly as a freshly calibrated real camera would. No calibration constant is cached anywhere.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

KINDS = ("camera", "lighting", "layout", "robot_init")
LEVELS = ("small", "medium", "large")

CAMERA_LEVELS: dict[str, dict[str, float]] = {
    "small": {"distance": 1.05, "azimuth_deg": 0.0, "elevation_deg": 0.0, "yaw_deg": 2.0, "pitch_deg": 2.0, "roll_deg": 0.0},
    "medium": {"distance": 1.5, "azimuth_deg": 15.0, "elevation_deg": 0.0, "yaw_deg": 6.0, "pitch_deg": 6.0, "roll_deg": 0.0},
    "large": {"distance": 2.0, "azimuth_deg": 30.0, "elevation_deg": 15.0, "yaw_deg": 10.0, "pitch_deg": 10.0, "roll_deg": 10.0},
}
LIGHT_LEVELS: dict[str, dict[str, Any]] = {
    "small": {"diffuse_scale": 0.6, "tint": (1.0, 1.0, 1.0), "specular_scale": 1.0, "dir_tilt_deg": 0.0, "shadows": True},
    "medium": {"diffuse_scale": 0.5, "tint": (1.0, 0.85, 0.6), "specular_scale": 0.5, "dir_tilt_deg": 25.0, "shadows": True},
    "large": {"diffuse_scale": 0.25, "tint": (0.6, 0.75, 1.0), "specular_scale": 0.0, "dir_tilt_deg": 60.0, "shadows": False},
}
LAYOUT_MAX_OFFSET_M: dict[str, float] = {"small": 0.02, "medium": 0.05, "large": 0.10}
ROBOT_INIT_AMPLITUDE_RAD: dict[str, float] = {"small": 0.10, "medium": 0.30, "large": 0.50}
JOINT_MARGIN_RAD = 0.05
SPHERE_CLEARANCE_M = 0.01
LAYOUT_TRIES_PER_OBJECT = 200
CAMERA_NAME = "agentview"
PIVOT_BODY = "table"
ROBOT_BASE_BODY = "robot0_base"


@dataclass(frozen=True)
class EnvPerturbation:
    kind: str
    level: str

    @property
    def label(self) -> str:
        return f"{self.kind}:{self.level}"


def parse_perturbation(spec: str | None) -> EnvPerturbation | None:
    """Parse `kind:level` (e.g. `camera:medium`); `None` or empty means no perturbation."""
    if spec is None or not str(spec).strip():
        return None
    kind, sep, level = str(spec).strip().partition(":")
    if not sep or kind not in KINDS or level not in LEVELS:
        raise ValueError(f"--perturb must be one of {KINDS} x {LEVELS} as kind:level, got {spec!r}")
    return EnvPerturbation(kind=kind, level=level)


# ---------------------------------------------------------------- pure geometry helpers
def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in np.asarray(q, dtype=np.float64) / np.linalg.norm(q))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def mat_to_quat(r: np.ndarray) -> np.ndarray:
    m = np.asarray(r, dtype=np.float64)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    if q[0] < 0:
        q = -q
    return q / np.linalg.norm(q)


def _axis_rot(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle_rad) * k + (1 - math.cos(angle_rad)) * (k @ k)


def look_at(pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """MuJoCo camera frame (x right, y up, camera looks along -z) pointing from `pos` at `target`."""
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right = right / np.linalg.norm(right)
    up = np.cross(right, fwd)
    return np.column_stack([right, up, -fwd])


def camera_pose(
    pos0: np.ndarray, quat0: np.ndarray, pivot: np.ndarray, spec: dict[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Move the camera along its optical axis / on a sphere around `pivot`, then rotate it in place.

    With all-zero distance/azimuth/elevation the original pose is returned exactly.
    """
    pos0 = np.asarray(pos0, dtype=np.float64)
    pivot = np.asarray(pivot, dtype=np.float64)
    r0 = quat_to_mat(quat0)
    v = (pos0 - pivot) * float(spec["distance"])
    z = np.array([0.0, 0.0, 1.0])
    v = _axis_rot(z, math.radians(spec["azimuth_deg"])) @ v
    elev_axis = np.cross(v, z)
    if np.linalg.norm(elev_axis) > 1e-9 and spec["elevation_deg"] != 0.0:
        v = _axis_rot(elev_axis, math.radians(spec["elevation_deg"])) @ v
    pos = pivot + v
    # Keep the original view offset relative to the pivot look-at, then add the in-place rotation.
    offset = look_at(pos0, pivot).T @ r0
    rot = look_at(pos, pivot) @ offset
    rot = rot @ _axis_rot([0, 1, 0], math.radians(spec["yaw_deg"]))
    rot = rot @ _axis_rot([1, 0, 0], math.radians(spec["pitch_deg"]))
    rot = rot @ _axis_rot([0, 0, 1], math.radians(spec["roll_deg"]))
    return pos, mat_to_quat(rot)


def disjoint_offsets(
    bodies: list[dict[str, Any]], rng: np.random.Generator, max_offset_m: float
) -> dict[str, tuple[float, float]]:
    """Choose xy offsets for movable bodies so no sphere of a moved body overlaps another body.

    Each body is `{"name": str, "movable": bool, "spheres": (k, 4) array of x, y, z, radius}`.
    Movable bodies are placed one at a time; a body that finds no clear offset in
    `LAYOUT_TRIES_PER_OBJECT` draws stays where it is.
    """
    placed: dict[str, np.ndarray] = {b["name"]: np.asarray(b["spheres"], dtype=np.float64) for b in bodies}
    result: dict[str, tuple[float, float]] = {}
    for b in bodies:
        if not b["movable"]:
            continue
        name = b["name"]
        base = np.asarray(b["spheres"], dtype=np.float64)
        chosen = (0.0, 0.0)
        for _ in range(LAYOUT_TRIES_PER_OBJECT):
            rad = max_offset_m * math.sqrt(float(rng.uniform()))
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            off = np.array([rad * math.cos(ang), rad * math.sin(ang), 0.0])
            cand = base.copy()
            cand[:, :3] += off
            if all(_spheres_clear(cand, placed[o]) for o in placed if o != name):
                chosen = (float(off[0]), float(off[1]))
                placed[name] = cand
                break
        else:
            placed[name] = base
        result[name] = chosen
    return result


def _spheres_clear(a: np.ndarray, b: np.ndarray) -> bool:
    if a.size == 0 or b.size == 0:
        return True
    d = np.linalg.norm(a[:, None, :3] - b[None, :, :3], axis=-1)
    gap = d - (a[:, None, 3] + b[None, :, 3])
    return bool(np.all(gap > SPHERE_CLEARANCE_M))


def _tilt_about_x(vec: np.ndarray, tilt_deg: float) -> np.ndarray:
    out = _axis_rot([1.0, 0.0, 0.0], math.radians(tilt_deg)) @ np.asarray(vec, dtype=np.float64)
    return out / np.linalg.norm(out)


# ---------------------------------------------------------------- MuJoCo application
def capture_render_base(sim: Any) -> dict[str, Any]:
    """Snapshot the camera and light arrays so every reset starts from the unperturbed scene."""
    m = sim.model
    cid = m.camera_name2id(CAMERA_NAME)
    return {
        "cam_pos": np.array(m.cam_pos[cid], copy=True),
        "cam_quat": np.array(m.cam_quat[cid], copy=True),
        "light_dir": np.array(m.light_dir, copy=True),
        "light_diffuse": np.array(m.light_diffuse, copy=True),
        "light_specular": np.array(m.light_specular, copy=True),
        "light_castshadow": np.array(m.light_castshadow, copy=True) if hasattr(m, "light_castshadow") else None,
    }


def _restore_render_base(sim: Any, base: dict[str, Any]) -> None:
    m = sim.model
    cid = m.camera_name2id(CAMERA_NAME)
    m.cam_pos[cid] = base["cam_pos"]
    m.cam_quat[cid] = base["cam_quat"]
    m.light_dir[:] = base["light_dir"]
    m.light_diffuse[:] = base["light_diffuse"]
    m.light_specular[:] = base["light_specular"]
    if base["light_castshadow"] is not None:
        m.light_castshadow[:] = base["light_castshadow"]


def axis_point_nearest(pos: np.ndarray, quat: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The point on the camera's optical axis (MuJoCo cameras look along -z) closest to `target`."""
    fwd = -quat_to_mat(quat)[:, 2]
    t = max(0.0, float(np.dot(np.asarray(target, dtype=np.float64) - pos, fwd)))
    return np.asarray(pos, dtype=np.float64) + t * fwd


def camera_pivot(sim: Any, base: dict[str, Any]) -> np.ndarray:
    """The scene point the camera orbits: the table if the scene has one, else where the view axis passes the robot.

    Floor scenes (LIBERO-Object, the living-room LIBERO-10 tasks) have no table body.
    """
    m, d = sim.model, sim.data
    try:
        return np.asarray(d.xpos[m.body_name2id(PIVOT_BODY)], dtype=np.float64)
    except ValueError:
        robot = np.asarray(d.xpos[m.body_name2id(ROBOT_BASE_BODY)], dtype=np.float64)
        return axis_point_nearest(base["cam_pos"], base["cam_quat"], robot)


def _apply_camera(sim: Any, base: dict[str, Any], level: str) -> dict[str, Any]:
    m = sim.model
    cid = m.camera_name2id(CAMERA_NAME)
    pivot = camera_pivot(sim, base)
    pos, quat = camera_pose(base["cam_pos"], base["cam_quat"], pivot, CAMERA_LEVELS[level])
    m.cam_pos[cid] = pos
    m.cam_quat[cid] = quat
    return {"camera_pos": [round(float(v), 4) for v in pos]}


def _apply_lighting(sim: Any, base: dict[str, Any], level: str) -> dict[str, Any]:
    m = sim.model
    cfg = LIGHT_LEVELS[level]
    tint = np.asarray(cfg["tint"], dtype=np.float64)
    m.light_diffuse[:] = np.clip(base["light_diffuse"] * cfg["diffuse_scale"] * tint, 0.0, 1.0)
    m.light_specular[:] = base["light_specular"] * cfg["specular_scale"]
    for i in range(m.nlight):
        m.light_dir[i] = _tilt_about_x(base["light_dir"][i], cfg["dir_tilt_deg"])
    if base["light_castshadow"] is not None:
        m.light_castshadow[:] = 1 if cfg["shadows"] else 0
    return {"light_dir_tilt_deg": cfg["dir_tilt_deg"]}


def _object_bodies(sim: Any, object_roots: dict[str, str]) -> list[dict[str, Any]]:
    """Scene object bodies with their collision spheres (world xyz + radius) and free-joint qpos address."""
    m, d = sim.model, sim.data
    bodies: list[dict[str, Any]] = []
    for label, bname in object_roots.items():
        bid = m.body_name2id(bname)
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and 0.0 < m.geom_rbound[g] < 1.0]
        spheres = np.array([[*d.geom_xpos[g], m.geom_rbound[g]] for g in geoms], dtype=np.float64).reshape(-1, 4)
        free = [j for j in range(m.njnt) if m.jnt_bodyid[j] == bid and m.jnt_type[j] == 0]
        bodies.append(
            {
                "name": label,
                "movable": bool(free),
                "spheres": spheres,
                "qadr": int(m.jnt_qposadr[free[0]]) if free else -1,
            }
        )
    return bodies


def _apply_layout(sim: Any, object_roots: dict[str, str], level: str, rng: np.random.Generator) -> dict[str, Any]:
    sim.forward()
    bodies = _object_bodies(sim, object_roots)
    offsets = disjoint_offsets(bodies, rng, LAYOUT_MAX_OFFSET_M[level])
    moved = 0
    for b in bodies:
        if not b["movable"] or b["name"] not in offsets:
            continue
        dx, dy = offsets[b["name"]]
        if dx == 0.0 and dy == 0.0:
            continue
        sim.data.qpos[b["qadr"]] += dx
        sim.data.qpos[b["qadr"] + 1] += dy
        moved += 1
    sim.forward()
    return {"objects_moved": moved, "objects_total": sum(1 for b in bodies if b["movable"])}


def _apply_robot_init(sim: Any, robot_joint_names: list[str], qpos_idx: list[int], level: str, rng: np.random.Generator) -> dict[str, Any]:
    m, d = sim.model, sim.data
    amp = ROBOT_INIT_AMPLITUDE_RAD[level]
    for name, adr in zip(robot_joint_names, qpos_idx):
        jid = m.joint_name2id(name)
        lo, hi = (float(v) for v in m.jnt_range[jid])
        q = float(d.qpos[adr]) + float(rng.uniform(-amp, amp))
        d.qpos[adr] = float(np.clip(q, lo + JOINT_MARGIN_RAD, hi - JOINT_MARGIN_RAD))
        d.qvel[m.jnt_dofadr[jid]] = 0.0
    sim.forward()
    return {"joint_amplitude_rad": amp}


def apply_env_perturbation(
    sim: Any,
    spec: EnvPerturbation,
    *,
    base: dict[str, Any],
    object_roots: dict[str, str],
    robot_joint_names: list[str],
    robot_qpos_idx: list[int],
    init_state_idx: int,
) -> dict[str, Any]:
    """Apply one perturbation to the freshly reset sim (camera/lights restored from `base` first)."""
    _restore_render_base(sim, base)
    seed = np.random.SeedSequence([zlib.crc32(spec.label.encode("utf-8")), int(init_state_idx)])
    rng = np.random.default_rng(seed)
    if spec.kind == "camera":
        info = _apply_camera(sim, base, spec.level)
    elif spec.kind == "lighting":
        info = _apply_lighting(sim, base, spec.level)
    elif spec.kind == "layout":
        info = _apply_layout(sim, object_roots, spec.level, rng)
    elif spec.kind == "robot_init":
        info = _apply_robot_init(sim, robot_joint_names, robot_qpos_idx, spec.level, rng)
    else:  # pragma: no cover - parse_perturbation rejects unknown kinds
        raise ValueError(f"unknown perturbation kind {spec.kind!r}")
    sim.forward()
    return {"perturb": spec.label, **info}


def main() -> int:
    """Render agentview before/after every perturbation through the real adapter path (for owner review)."""
    import argparse
    from pathlib import Path

    from PIL import Image

    from agent.platforms.libero_adapter import LiberoAdapter

    parser = argparse.ArgumentParser(description="Save agentview previews for each env perturbation")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--init-state", type=int, default=0)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def _render(perturb: str | None) -> tuple[np.ndarray, dict[str, Any] | None]:
        adapter = LiberoAdapter(suite_name=args.suite, task_id=args.task_id, init_state_idx=args.init_state, perturb=perturb)
        try:
            rgb = adapter.capture_rgbd("agentview", 384, 384).rgb.copy()
            info = adapter._perturb_info if hasattr(adapter, "_perturb_info") else None
            return rgb, info
        finally:
            adapter.close()

    base, _ = _render(None)
    Image.fromarray(base).save(out / "agentview_baseline.png")
    print(f"[PREVIEW] baseline -> {out / 'agentview_baseline.png'}")
    for kind in KINDS:
        for level in LEVELS:
            label = f"{kind}:{level}"
            img, _ = _render(label)
            path = out / f"agentview_{kind}-{level}.png"
            Image.fromarray(img).save(path)
            print(f"[PREVIEW] {label} -> {path} (mean abs diff vs baseline {np.abs(img.astype(int) - base.astype(int)).mean():.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
