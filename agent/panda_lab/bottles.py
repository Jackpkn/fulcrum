"""Simulation-only test articles. No policy receives these sampled parameters."""

from dataclasses import dataclass
import random
from xml.etree import ElementTree as ET
from agent.platforms.ycb_bottle import THREAD_LENGTH_M, THREAD_FRICTION_NM


@dataclass(frozen=True)
class Bottle:
    kind: str
    x: float
    y: float
    resistance: float = THREAD_FRICTION_NM
    travel: float = THREAD_LENGTH_M


def panel(seed):
    randomizer = random.Random(seed)
    for tier, (low, high) in enumerate(((0.07, 0.12), (0.14, 0.205), (0.24, 0.32))):
        for index, kind in enumerate(("cola", "round", "square")):
            yield Bottle(
                kind,
                round(randomizer.uniform(-0.115, 0.04), 5),
                round(randomizer.uniform(0.217, 0.288), 5),
                round(randomizer.uniform(low, high), 4),
                (0.006, 0.009, 0.012)[(index + tier) % 3],
            )


def configure(tree, body, spec):
    body.set("pos", f"{spec.x} {spec.y} 0")
    if spec.kind == "cola":
        return 0.2125
    shape, half, height, scale, color = {
        "round": ("cylinder", "0.036", 0.182, 0.9, ".12 .55 .47 1"),
        "square": ("box", ".038 .038", 0.241, 1.1, ".84 .4 .09 1"),
    }[spec.kind]
    for geom in list(body.findall("geom")):
        if not geom.get("name").startswith("pepsi_cap_"):
            body.remove(geom)

    def part(name, kind, size, z, mass):
        ET.SubElement(
            body,
            "geom",
            name="pepsi_" + name + "_col",
            type=kind,
            size=size,
            pos=f"0 0 {z}",
            mass=str(mass),
            rgba=color,
            condim="4",
            friction=".7 .02 .005",
            solref=".004 1",
        )

    part("base", shape, half + " .008", 0.008, 0.12)
    part("body", shape, half + f" {(height - 0.046) / 2}", (height - 0.014) / 2, 0.32)
    part("shoulder", "cylinder", ".014 .015", height - 0.015, 0.045)
    for name in ("vis", "col"):
        tree.find(f'asset/mesh[@name="pepsi_cap_{name}"]').set(
            "scale", f"{scale} {scale} 1"
        )
    return height
