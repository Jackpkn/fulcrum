"""Film recorded benchmark runs side by side.

film_bench.py OUT.mp4 RECORD_DIR RUN [RUN ...] [--speed 4] [--columns 3]
RUN is the name of a recording without its ending, for example `plug_clean_201`.
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import mujoco
import numpy as np

WIDTH, HEIGHT, FPS = 640, 480, 30
END_SECONDS = 3
GREEN, RED, WHITE, YELLOW = (110, 230, 90), (90, 100, 255), (255, 255, 255), (120, 235, 255)


def write(image, text, row, colour=WHITE, scale=0.55):
    at = (12, 26 + 24 * row)
    for c, thick in (((0, 0, 0), 4), (colour, 1)):
        cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, c, thick, cv2.LINE_AA)


def latest(notes, second, lasting=None):
    past = [(t, text) for t, text in notes if t <= second]
    if not past or (lasting and second - past[-1][0] > lasting):
        return ""
    return past[-1][1]


class Run:
    def __init__(self, folder: Path, name: str):
        lines = (folder / f"{name}.jsonl").read_text().splitlines()
        self.story = json.loads((folder / f"{name}.story.json").read_text())
        self.title = name.rsplit("_", 1)[0].replace("_", " ")
        self.model = mujoco.MjModel.from_xml_string(json.loads(lines[0])["xml"])
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = WIDTH, HEIGHT
        self.poses = [json.loads(line)["qpos"] for line in lines[1:]]
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [0.5, 0.0, 0.1]
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 1.35, 150, -38

    def frame(self, index: int):
        over = index >= len(self.poses)
        second = min(index, len(self.poses)) / FPS
        if self.poses:
            self.data.qpos[:] = self.poses[min(index, len(self.poses) - 1)]
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, self.camera)
        image = self.renderer.render()[:, :, ::-1].copy()
        self._words(image, second, over)
        return image

    def _words(self, image, second, over):
        verdict, report = self.story["verdict"], self.story["report"]
        write(image, f"{self.title}   {second:.0f} s", 0, scale=0.7)
        write(image, latest(report["notes"], second)[:60], 1)
        write(image, latest(verdict["happened"], second, 3.0)[:60], 2, YELLOW)
        if not over:
            return
        if verdict["done"]:
            write(image, "DONE", 4, GREEN, 0.9)
        else:
            write(image, f"FAILED ({verdict['progress']:.0%} of the task)", 4, RED, 0.8)
            if report["claimed"]:
                write(image, "but the robot says it is done", 5, RED, 0.7)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--speed", type=int, default=4)
    parser.add_argument("--columns", type=int, default=3)
    args = parser.parse_args()
    runs = [Run(args.folder, name) for name in args.runs]
    rows = -(-len(runs) // args.columns)
    size = f"{WIDTH * args.columns}x{HEIGHT * rows}"
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", size]
        + ["-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24"]
        + [str(args.out)],
        stdin=subprocess.PIPE,
    )
    longest = max(len(r.poses) for r in runs)
    indices = [*range(0, longest, args.speed), *[longest] * (END_SECONDS * FPS)]
    blank = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    for index in indices:
        images = [r.frame(index) for r in runs]
        images += [blank] * (rows * args.columns - len(images))
        grid = [np.hstack(images[i * args.columns : (i + 1) * args.columns]) for i in range(rows)]
        encoder.stdin.write(np.vstack(grid).tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise SystemExit("ffmpeg failed")


if __name__ == "__main__":
    main()
