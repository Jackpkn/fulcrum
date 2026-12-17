"""Episode-local bridge to the Rust fixed-view cache and planner event policy."""

import ctypes as ct
import json

import numpy as np

from agent.platforms.skill_runner import _lib


class VisualEvents:
    def __init__(self, session):
        self.session = session
        self.events = []
        self.key = None
        self.sent = None
        self.projected_clusters = []
        self.update = _lib().fulcrum_visual_update
        self.update.argtypes = [ct.c_uint32] * 2 + [ct.c_void_p] * 6
        self.update.restype = ct.c_bool
        self.policy = _lib().fulcrum_visual_event
        self.policy.argtypes = [ct.c_bool] * 4
        self.policy.restype = ct.c_uint8

    def observe(self, world):
        self.session.refresh()
        frame = self.session.a._last_ov_frame
        if frame is None:
            self.key = None
            self.events.append({"refresh": "missing"})
            return world
        z = np.require(frame.depth_m, np.float32, ["C", "A"])
        rgb = np.require(frame.rgb, np.uint8, ["C", "A"])
        h, w = z.shape
        if rgb.shape != (h, w, 3):
            raise ValueError("Unregistered RGB-D frame")
        key = (
            frame.camera,
            w,
            h,
            frame.fx,
            frame.fy,
            frame.cx,
            frame.cy,
            frame.z_sign,
            tuple(frame.cam_pos),
            tuple(frame.cam_rot),
        )
        reset = key != self.key
        if reset:
            self.key = key
            self.colors = np.zeros_like(rgb)
            self.depth = np.zeros_like(z)
            self.features = np.zeros(((h + 15) // 16, (w + 15) // 16, 4), np.float32)
        result = np.zeros(8, np.uint32)
        buffers = (rgb, z, self.colors, self.depth, self.features, result)
        if not self.update(w, h, *(a.ctypes.data for a in buffers)):
            raise ValueError("Invalid RGB-D dimensions")
        dirty, near, far, unknown, *bounds = result.tolist()
        event = dict(
            reset=reset,
            dirty=dirty,
            reused=self.features.size // 4 - dirty,
            nearer_px=near,
            farther_px=far,
            unknown_px=unknown,
            bounds=bounds,
        )
        if dirty and not reset:
            x, y, r, b = bounds
            region = self.features[y // 16 : (b + 15) // 16, x // 16 : (r + 15) // 16]
            if np.isfinite(region).all():
                event["region_mean_rgb_z"] = region.mean((0, 1)).round(3).tolist()
        self.events.append(event)
        return world

    def speculate(self, skill):
        contact = skill in {
            "carry",
            "relocate",
            "insert",
            "pull_articulated",
            "pick",
            "place",
        }
        allowed = self.policy(True, contact, False, True)
        if not allowed:
            self.events[-1]["deferred"] = skill
        return bool(allowed)

    def prepare(self, world, render):
        event = self.events[-1]
        repeat = self.sent == len(self.events)
        uncertain = self.key is None or self.session.preview is not None
        if self.policy(False, False, repeat, uncertain) == 1:
            event["text_reuses"] = event.get("text_reuses", 0) + 1
            return dict(world, clusters=self.projected_clusters, _images_b64=[], _reuse_view=True)
        self.sent = len(self.events)
        event["renders"] = event.get("renders", 0) + 1
        rendered = render(world)
        self.projected_clusters = rendered.get("clusters", [])
        return dict(
            rendered, _change=dict(event) if len(self.events) > 1 else None
        )

    def describe(self, prompt, snap):
        if snap.get("_reuse_view"):
            # Preserve the ledger, fault history and bindings. Only omit unchanged geometry.
            prompt = "\n".join(
                line for line in prompt.splitlines() if not line.startswith("  - [")
            )
            return (
                "Same observation. Reuse prior images and cluster coordinates.\n"
                + prompt
            )
        if not snap.get("_change"):
            return prompt
        return (
            prompt
            + "\nOverhead RGB-D change since last observation (px, not identity): "
            + json.dumps(snap["_change"], separators=(",", ":"))
        )
