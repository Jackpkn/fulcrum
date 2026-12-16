"""A stateless MCP tool. The same deterministic scene is constructed for view and run."""

import base64
import json
from pathlib import Path
from uuid import uuid4

TASKS = ["egg", "bottle", "cloth", "shirt"]
SCENE = {"task": {"type": "string", "enum": TASKS}}
CONTROLS = {"travel": {"type": "number"}, "effort": {"type": "number"}}
TOOLS = [
    {
        "name": "contact_" + verb,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        },
    }
    for verb, description, props in [
        ("view", "View initial MuJoCo fixture for a visual plan.", SCENE),
        (
            "run",
            "Run Rust policy. Egg travel .05-.14 m, effort .35-1.2 N per pad. Bottle travel 6.28-6.6 rad clockwise, effort .6-1.8 N. Cloth or shirt travel .08-.17 m arc height, effort .12-.35 m/s.",
            {**SCENE, **CONTROLS},
        ),
    ]
]


def handle(name, args):
    import cv2
    from .simulation import Lab
    from .runner import run

    task = args["task"]
    if task not in TASKS or name not in {t["name"] for t in TOOLS}:
        raise ValueError("unknown contact experiment")
    lab = Lab(task)
    content = []
    try:
        if name == "contact_run":
            folder = Path("benchmarks/contact_lab") / uuid4().hex
            result = run(lab, float(args["travel"]), float(args["effort"]), folder)
            content.append({"type": "text", "text": json.dumps(result)})
        image = cv2.imencode(".png", lab.image())[1]
        content.append(
            {
                "type": "image",
                "mimeType": "image/png",
                "data": base64.b64encode(image).decode(),
            }
        )
        return {"content": content}
    finally:
        lab.close()
