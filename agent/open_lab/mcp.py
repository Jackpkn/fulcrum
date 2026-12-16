"""Separate generator parameters from sensor-only policy input."""

import base64
import json
from pathlib import Path
from uuid import uuid4

COMMON = {
    "scene": {"enum": ["carton", "shirt", "cap"]},
    "seed": {"type": "integer", "minimum": 0},
    "profile": {"enum": [0, 1]},
}
TOOLS = [
    {
        "name": "vision_" + verb,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        },
    }
    for verb, description, fields in [
        ("scan", "Capture a calibrated 640x480 overhead RGB view.", COMMON),
        (
            "execute",
            "Execute visual plans with Rust. Each move selects pixel pairs from the initial RGB-D image. No object handles.",
            {**COMMON, "moves": {"type": "array"}, "drop": {"type": "boolean"}},
        ),
    ]
]


def handle(name, args):
    import cv2
    import mujoco as mj
    from .world import make

    m, d = make(args["scene"], args["seed"], args["profile"])
    content = []
    with mj.Renderer(m, height=480, width=640) as camera:

        def read():
            camera.update_scene(d, camera="overhead")
            return cv2.cvtColor(camera.render(), cv2.COLOR_RGB2BGR)

        rgb = read()
        if name == "vision_execute":
            from .episode import run

            camera.enable_depth_rendering()
            depth = camera.render()
            camera.disable_depth_rendering()
            folder = Path("benchmarks/open_lab") / uuid4().hex
            folder.mkdir(parents=True)
            cv2.imwrite(str(folder / "before.png"), rgb)
            result = run(m, d, depth, args, folder, camera)
            rgb = read()
            cv2.imwrite(str(folder / "after.png"), rgb)
            content.append(dict(type="text", text=json.dumps(result)))
        content.append(
            dict(
                type="image",
                mimeType="image/png",
                data=base64.b64encode(cv2.imencode(".png", rgb)[1]).decode(),
            )
        )
    return {"content": content}
