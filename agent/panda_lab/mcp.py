"""Local camera-based visual planning interface for the two-Panda workcell."""

from pathlib import Path
import json
import math
import base64
from uuid import uuid4

FIELDS = {
    "scene": {
        "enum": ["egg", "bottle", "shirt", "pinch_shirt", "pinch_towel", "conveyor"]
    },
    "profile": {"enum": [0, 1]},
    "seed": {"type": "integer", "minimum": 0},
}
TOOLS = [
    dict(
        name="panda_" + k,
        description=doc,
        inputSchema=dict(
            type="object",
            properties=dict(
                wrist_rgb={
                    "type": "boolean",
                    "default": False,
                    "description": "Include left and right hand RGB after the overhead image.",
                },
                **(
                    {
                        **fs,
                        "delay_ms": {"type": "integer", "minimum": 0, "maximum": 30000},
                    }
                    if k == "run"
                    else fs
                ),
            ),
            required=list(fs),
            additionalProperties=False,
        ),
    )
    for k, doc, fs in [
        (
            "scan",
            "Return a 640x480 RGB view for visual decisions in a shared articulated workcell.",
            FIELDS,
        ),
        (
            "run",
            "Run a camera-selected dual-arm program. Use an array of visual moves.",
            {**FIELDS, "moves": {"type": "array", "minItems": 1, "maxItems": 16}},
        ),
    ]
]


def validate(args):
    """Reject malformed visual plans before starting the physics worker."""

    def pixel(p):
        return (
            isinstance(p, list)
            and len(p) == 2
            and all(
                type(x) is int and 0 <= x < limit for x, limit in zip(p, (640, 480))
            )
        )

    delay = args.get("delay_ms", 0)
    if (
        type(delay) is not int
        or not 0 <= delay <= 30000
        or (delay and args["scene"] != "conveyor")
    ):
        raise ValueError("Invalid observation delay")
    moves = args.get("moves")
    if not isinstance(moves, list) or not 1 <= len(moves) <= 16:
        raise ValueError("Expected 1 to 16 visual moves")
    for m in moves:
        if not isinstance(m, dict):
            raise ValueError("Expected a visual move")
        op = m.get("op")
        numbers = {
            "lift": {"depth": 0.15, "rise": 0.45, "span_px": 640, "force": 12},
            "close": {"depth": 0.15, "span_px": 640, "body_px": 640, "turn": math.tau},
            "fold": {},
        }
        if not isinstance(op, str) or op not in numbers:
            raise ValueError("Unknown visual move")
        if (op == "fold") != (args["scene"] in ("shirt", "pinch_shirt", "pinch_towel")):
            raise ValueError("Move incompatible with mounted tool")
        keys = {"op", "at", *numbers[op]}
        if op != "lift":
            keys.add("to")
        if op == "fold":
            keys.add("smooth")
        if set(m) != keys or type(m.get("smooth", False)) is not bool:
            raise ValueError("Unexpected visual move fields")
        for k, limit in numbers[op].items():
            if type(m[k]) not in (int, float) or not 0 < m[k] <= limit:
                raise ValueError(f"Out of range: {k}")
        for k in keys & {"at", "to"}:
            pts = m[k] if op != "close" else [m[k]]
            if (
                not isinstance(pts, list)
                or len(pts) != (1 if op == "close" else 2)
                or not all(map(pixel, pts))
            ):
                raise ValueError("Target outside camera frame")


def handle(name, args):
    import cv2
    import mujoco as mj
    from .workcell import build

    if name == "panda_run":
        validate(args)
    wrist_rgb = args.get("wrist_rgb", False)
    if type(wrist_rgb) is not bool:
        raise ValueError("wrist_rgb must be a boolean")
    m, d = build(args["scene"], args["seed"], args["profile"], wrist_rgb=wrist_rgb)
    mj.mj_step(m, d, nstep=420)
    with mj.Renderer(m, height=480, width=640) as cam:

        def scan():
            cam.update_scene(d, camera="overhead")
            bgr = cv2.cvtColor(cam.render(), cv2.COLOR_RGB2BGR)
            cam.enable_depth_rendering()
            depth = cam.render()
            cam.disable_depth_rendering()
            return bgr, depth

        rgb, depth = scan()
        content = []
        if name == "panda_run":
            from .episode import execute

            folder = Path("benchmarks/panda_lab") / uuid4().hex
            folder.mkdir(parents=True)
            cv2.imwrite(str(folder / "start.png"), rgb)
            result = execute(m, d, args, depth, scan, folder)
            rgb, _ = scan()
            cv2.imwrite(str(folder / "end.png"), rgb)
            content.append(dict(type="text", text=json.dumps(result)))
        images = [rgb]
        if wrist_rgb:
            from .wrist import capture

            images.extend(capture(cam, d))
        for image in images:
            content.append(
                dict(
                    type="image",
                    mimeType="image/png",
                    data=base64.b64encode(cv2.imencode(".png", image)[1]).decode(),
                )
            )
        return dict(content=content)
