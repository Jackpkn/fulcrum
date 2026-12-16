"""Joint calibration and camera-only collision preview. No task bodies in preview."""

import numpy as np
import mujoco as mj
from .workcell import SIDES, build
from agent.open_lab.episode import ray, F, Z


def chains(model):
    def frame(b):
        return dict(p=b.pos.tolist(), q=b.quat.tolist())

    out = []
    for side in SIDES:
        out.append(
            dict(
                axes=[
                    model.joint(f"{side}_joint{i}").axis.tolist() for i in range(1, 8)
                ],
                base=frame(model.body(side + "_link0")),
                joints=[frame(model.body(f"{side}_link{i}")) for i in range(1, 8)],
                hand=frame(model.body(side + "_hand")),
                tool=frame(model.site(side + "_ee_tip")),
                limits=[
                    model.joint(f"{side}_joint{i}").range.tolist() for i in range(1, 8)
                ],
            )
        )
    return out


def project(depth, moves):
    result = []
    for move in moves:
        v = dict(move)
        for k in ("at", "to"):
            if k in v:
                v[k] = (
                    ray(depth, v[k])
                    if v["op"] == "close"
                    else [ray(depth, uv) for uv in v[k]]
                )
        if "span_px" in v:
            at = v["at"] if v["op"] == "close" else v["at"][0]
            v["span"] = v.pop("span_px") * (Z - at[2]) / F
        if "body_px" in v:
            v["body_span"] = v.pop("body_px") * (Z - v["to"][2]) / F
        result.append(v)
    return result


def sample(data, err=None):
    obs = data.sensordata[:-22].reshape(2, -1)
    return dict(
        q=obs[:, :7].tolist(),
        contact=obs[:, 9:11].tolist(),
        wrist=obs[:, 11].tolist(),
        vac=obs[:, 12].tolist() if obs.shape[1] > 12 else [0.0, 0.0],
        axial=(-data.sensordata[-22:-16].reshape(2, 3)[:, 2]).tolist(),
        err=err,
    )


def collision(a, b):
    links = [s for s in (a, b) if s.startswith(("left_", "right_"))]
    if not links:
        return None
    if len(links) == 2:
        return a + " / " + b
    if links[0].endswith(("_pad", "_shoe")) and "bench" not in (a, b):
        return None
    return links[0] + " / " + ("bench" if "bench" in (a, b) else "surface")


def edge_touch(task, phase, names, distance):
    """Only allow shallow fingertip contact during a cloth entry preview."""
    return (
        task in ("pinch_shirt", "pinch_towel")
        and phase in ("seat outer pad", "skim hem", "close over hem")
        and "bench" in names
        and any(name.endswith("_pad") for name in names)
        and distance >= -0.0005
    )


class Preview:
    def __init__(self, task, depth):
        self.task = task
        self.model, self.data = build(task, 0, 0, empty=True)
        self.names = [self.model.geom(i).name for i in range(self.model.ngeom)]
        self.hulls = [
            i
            for i, n in enumerate(self.names)
            if n and n != "bench" and not n.endswith(("_pad", "_shoe", "_back"))
        ]
        self.refresh(depth)

    def refresh(self, depth):
        y, x = np.nonzero((depth < Z - 0.006) & (depth > Z - 0.26))
        z = depth[y, x]
        self.points = np.column_stack(
            ((x - 319.5) * z / F, (239.5 - y) * z / F, Z - z)
        )[::8]

    def check(self, cmd):
        m, d = self.model, self.data
        for no, pair in enumerate(cmd["check"]):
            for i, q in enumerate(pair):
                d.qpos[9 * i : 9 * i + 7] = q
                d.qpos[9 * i + 7 : 9 * i + 9] = cmd["gap"][i]
            mj.mj_fwdPosition(m, d)
            for c in d.contact:
                names = [self.names[j] for j in c.geom]
                if edge_touch(self.task, cmd.get("phase"), names, c.dist):
                    continue
                problem = collision(*names)
                if problem:
                    return problem
            if no % 4 == 0 and len(self.points):
                # Local mesh bounding boxes against measured camera surfaces.
                for g in self.hulls:
                    origin = d.geom_xpos[g]
                    if origin[2] - m.geom_rbound[g] > 0.26:
                        continue
                    pts = (self.points - origin) @ d.geom_xmat[g].reshape(3, 3)
                    box = m.geom_aabb[g]
                    if np.any(np.all(np.abs(pts - box[:3]) < box[3:] + 0.002, axis=1)):
                        return self.names[g] + " near observed surface"
        return None
