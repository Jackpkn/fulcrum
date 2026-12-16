"""Environment-only egg material and contact audit. No body data is returned to Rust."""

import numpy as np
import mujoco as mj
from .bridge import collision


class Monitor:
    def __init__(self, m):
        self.m = m
        self.names = [m.geom(i).name for i in range(m.ngeom)]
        self.shell = {}
        for i, b in enumerate(m.geom_bodyid):
            name = m.body(b).name
            if name.startswith("shell"):
                self.shell[i] = int(name[5:].split("_")[0])
        self.damage = np.zeros(m.neq)
        self.broken = set()
        self.hits = set()
        self.peak = 0.0

    def step(self, d):
        f = np.zeros(6)
        loads = np.zeros_like(self.damage)
        for idx, c in enumerate(d.contact):
            a, b = c.geom
            if a < 0 or b < 0:
                g = max(a, b)
                if (
                    g >= 0
                    and self.names[g].startswith(("left_", "right_"))
                    and not self.names[g].endswith(("_shoe", "_pad"))
                ):
                    self.hits.add(self.names[g] + " / fabric")
                continue
            problem = collision(self.names[a], self.names[b])
            if problem:
                self.hits.add(problem)
            if a in self.shell or b in self.shell:
                i = self.shell.get(a, self.shell.get(b))
                if self.shell.get(a) == self.shell.get(b):
                    continue
                mj.mj_contactForce(self.m, d, idx, f)
                loads[i] = max(loads[i], float(f[0]))
        if len(loads):
            self.peak = max(self.peak, float(loads.max()))
            self.damage += np.maximum(loads - 1.65, 0) * self.m.opt.timestep
            for k in np.flatnonzero(self.damage > 0.006):
                d.eq_active[k] = False
                self.broken.add(int(k))
