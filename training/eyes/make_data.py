"""Make training pictures in several processes: make_data.py OUT --scenes 4000 --workers 5 --seed 1"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import mujoco
import numpy as np
import scenes

VIEWS = 3
SCENES_PER_FILE = 40


def view(renderer, model, data, kinds, numbers, r):
    """One picture: colour, exact depth, class and thing number per pixel, thing centres in the camera frame."""
    camera, fovy = scenes.random_camera(r)
    model.vis.global_.fovy = fovy
    renderer.update_scene(data, camera)
    colour = renderer.render().copy()
    renderer.enable_depth_rendering()
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()
    renderer.enable_segmentation_rendering()
    seg = renderer.render()
    renderer.disable_segmentation_rendering()
    geom = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
    kind = np.where(geom >= 0, kinds[geom], 0).astype(np.uint8)
    number = np.where(geom >= 0, numbers[geom], 0).astype(np.uint8)
    eye = renderer.scene.camera[0]
    forward, up = np.array(eye.forward), np.array(eye.up)
    right = np.cross(forward, up)
    axes = np.stack([right, -up, forward])  # x right, y down, z away: the usual picture axes
    at = np.array(renderer.scene.camera[0].pos + renderer.scene.camera[1].pos) / 2
    centres = np.zeros((scenes.MAX_THINGS + 1, 3), np.float32)
    for b in range(model.nbody):
        name = model.body(b).name
        if name.startswith("thing"):
            centres[int(name.split("_")[1]) + 1] = axes @ (data.xpos[b] - at)
    focal = 0.5 * scenes.HEIGHT / np.tan(np.radians(fovy) / 2)
    pose = np.concatenate([axes.ravel(), at, [focal]]).astype(np.float32)
    return colour, np.clip(depth * 1e4, 0, 65535).astype(np.uint16), kind, number, centres, pose


def make_file(path, seed, count):
    r = np.random.default_rng(seed)
    rows = []
    while len(rows) < count * VIEWS:
        try:
            model, data, kinds, numbers = scenes.build(r)
        except (ValueError, mujoco.FatalError):
            continue  # a shape too thin to have a mass; draw another scene
        with mujoco.Renderer(model, scenes.HEIGHT, scenes.WIDTH) as renderer:
            rows += [view(renderer, model, data, kinds, numbers, r) for _ in range(VIEWS)]
    names = ("colour", "depth", "kind", "number", "centres", "pose")
    np.savez_compressed(path, **{n: np.stack(c) for n, c in zip(names, zip(*rows))})
    return path.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scenes", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    files = -(-args.scenes // SCENES_PER_FILE)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(make_file, args.out / f"{args.seed}_{i:04d}.npz", [args.seed, i], SCENES_PER_FILE)
            for i in range(files)
            if not (args.out / f"{args.seed}_{i:04d}.npz").exists()
        ]
        for n, job in enumerate(as_completed(jobs), 1):
            print(f"{n}/{len(jobs)} {job.result()}", flush=True)


if __name__ == "__main__":
    main()
