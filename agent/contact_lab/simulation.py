"""Sensor and actuator adapter for the contact experiments."""

import cv2
import numpy as np
import mujoco as mj
from .scenes import build


class Lab:
    def __init__(self, task):
        self.scene = task
        task = self.task = "cloth" if task == "shirt" else task
        self.m = build(self.scene)
        self.d = mj.MjData(self.m)
        mj.mj_forward(self.m, self.d)
        self.camera = mj.MjvCamera()
        self.camera.azimuth = 121
        self.camera.elevation = -53 if task == "cloth" else -17
        self.camera.distance = {"egg": 0.42, "bottle": 0.56, "cloth": 0.69}[task]
        self.camera.lookat[:] = [
            0,
            0,
            {"egg": 0.095, "bottle": 0.153, "cloth": 0.038}[task],
        ]
        self.renderer = None

    def image(self):
        if self.renderer is None:
            self.renderer = mj.Renderer(self.m, height=544, width=896)
        self.renderer.update_scene(self.d, camera=self.camera)
        return cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)

    def close(self):
        if self.renderer:
            self.renderer.close()

    def sense(self):
        m, d = self.m, self.d
        f = dict(
            loads=[0.0, 0.0],
            height=0.0,
            angle=0.0,
            torque=0.0,
            speed=0.0,
            edge=[0.0, 0.0],
            skew=0.0,
            load_z=0.0,
        )
        if self.task == "cloth":
            a, b = d.flexvert_xpos[[0, 150]]
            f.update(
                edge=((a + b)[1:] / 2).tolist(), skew=float(np.linalg.norm((a - b)[1:]))
            )
        else:
            for c, contact in enumerate(d.contact):
                for i, name in enumerate(["left", "right"]):
                    if m.geom(name).id in contact.geom:
                        force = np.zeros(6)
                        mj.mj_contactForce(m, d, c, force)
                        f["loads"][i] += float(force[0])
            f.update(
                speed=float(max(abs(d.qvel[2:4]))),
                torque=float(d.actuator_force[1]),
                load_z=float(d.actuator_force[0]),
            )
            if self.task == "egg":
                f["height"] = float(d.body("egg").xpos[2] - 0.031)
            else:
                f["angle"] = float(d.joint("spin").qpos[0])
        return f

    def apply(self, c):
        d = self.d
        if self.task == "cloth":
            if c["release"]:
                d.eq_active[:2] = False
                d.mocap_pos[:, 2] = min(0.11, d.mocap_pos[0, 2] + 0.002)
            else:
                d.mocap_pos[:, 1:] = c["edge"]
        else:
            d.ctrl[:] = [c["lift"], c["yaw"], c["jaws"], c["jaws"]]
        mj.mj_step(self.m, d, nstep=5)
        if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
            raise RuntimeError("invalid physics")
