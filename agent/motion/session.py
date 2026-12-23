"""Bounded VLM motion programs for simulated, instrumented arms.

No planner code is evaluated. Only sensor-relative proposals enter Rust. A
preview is a geometric hypothesis, never a collision certificate.
"""

from __future__ import annotations

import base64
import ctypes
import io
import json
import math
import sqlite3
import time

import numpy as np
from PIL import Image, ImageDraw

from agent.platforms.rgbd_geometry import project_point_to_frame
from agent.platforms.skill_runner import _lib
from agent.scene_predicates import pose_known

from .schema import require
from .routes import proposals


NO_GRASP = ("push",)  # contact that lifts nothing


class MotionStop(Exception):
    pass


class MotionSession:
    def __init__(self, adapter, memory=None):
        self.a = adapter
        self.size = adapter._cam_size
        self.resume_label = None
        self.preview = None
        self.trace = []
        self.db = sqlite3.connect(str(memory or ":memory:"))
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS routes (shape TEXT PRIMARY KEY, counts TEXT NOT NULL)"
        )
        self.ratings = {
            key: json.loads(data)
            for key, data in self.db.execute("SELECT shape,counts FROM routes")
        }
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS grips (shape TEXT, sector INTEGER, rating INTEGER, PRIMARY KEY(shape,sector))"
        )
        self.grips = {
            (shape, sector): score
            for shape, sector, score in self.db.execute(
                "SELECT shape,sector,rating FROM grips"
            )
        }
        self.updates = []
        self.sectors = {}
        self.reference = None
        lib = _lib()
        lib.fulcrum_scene_new.restype = ctypes.c_void_p
        lib.fulcrum_scene_free.argtypes = [ctypes.c_void_p]
        lib.fulcrum_scene_free.restype = None
        lib.fulcrum_scene_update.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_double,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        lib.fulcrum_scene_update.restype = ctypes.c_int32
        lib.fulcrum_pinch_scale.argtypes = [ctypes.c_double] * 5
        lib.fulcrum_pinch_scale.restype = ctypes.c_double
        lib.fulcrum_stopping_margin.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_double,
        ]
        lib.fulcrum_stopping_margin.restype = ctypes.c_double
        self.joint_state = getattr(adapter, "braking_state", None)
        self.scene = lib.fulcrum_scene_new()
        self.buffer = ctypes.create_string_buffer(65536)
        self.fragile = None
        self.progress = _lib().fulcrum_progress
        self.progress.argtypes = [ctypes.c_double] * 6
        self.progress.restype = ctypes.c_double
        self.scale = _lib().fulcrum_contact_scale
        self.scale.argtypes = [ctypes.c_double, ctypes.c_double]
        self.scale.restype = ctypes.c_double
        self.limit = None

    def close(self):
        _lib().fulcrum_scene_free(self.scene)
        self.scene = None
        self.db.close()

    def refresh(self):
        start = time.perf_counter_ns()
        boxes = [
            dict(center=c["centroid"], half=c["half_extents"])
            for c in self.a._last_clusters
        ]
        self.reference = getattr(self.a, "support_frame", None)
        reference = (
            None
            if self.reference is None
            else np.asarray(self.reference, dtype=float).tolist()
        )
        data = json.dumps(
            dict(boxes=boxes, reference=reference), allow_nan=False
        ).encode()
        t = time.perf_counter_ns()
        n = _lib().fulcrum_scene_update(
            self.scene,
            data,
            self.a.profile.gripper_max_width_m,
            self.buffer,
            len(self.buffer),
        )
        dt = time.perf_counter_ns() - t
        require(n > 0, "InvalidScene")
        frame = json.loads(self.buffer.value)
        choices = frame.pop("choices")
        self.sectors = {tuple(b["center"]): v for b, v in zip(boxes, choices)}
        self.updates.append(
            dict(
                frame,
                visible=len(boxes),
                native_us=dt / 1000,
                total_us=(time.perf_counter_ns() - start) / 1000,
            )
        )

    def check_pinch(self, action):
        if self.fragile is None:
            return action
        # The adapter must supply calibrated pad loads, not wrist force.
        left, right, speed = self.a.pinch_readings()
        limit, max_speed = self.fragile
        scale = _lib().fulcrum_pinch_scale(left, right, limit, speed, max_speed)
        if scale < 0:
            raise MotionStop("ForceLimit")
        result = action.copy()
        result[:6] *= scale
        if result[-1] > 0 and scale < 0.25:
            result[-1] = 0.0
        return result

    def force(self):
        f = np.asarray(getattr(self.a._robot(), "ee_force", None), dtype=float)
        if f.shape != (3,) or not np.isfinite(f).all():
            raise MotionStop("ForceUnavailable")
        return f

    def before_step(self, action):
        if self.joint_state is not None:
            raw, delay = self.joint_state()
            axes = np.ascontiguousarray(raw, dtype=np.float64)
            if axes.shape != (self.a.profile.dof, 5):
                raise MotionStop("InvalidJointProfile")
            margin = _lib().fulcrum_stopping_margin(axes.ctypes.data, len(axes), delay)
            if not math.isfinite(margin) or margin <= 0:
                raise MotionStop("StoppingDistance")
        action = self.check_pinch(action)
        pose = self.a._ee_pos().copy()
        if not np.isfinite(pose).all() or not np.isfinite(action).all():
            raise MotionStop("TrackingDiverged")
        if self.previous is not None:
            last, cmd = self.previous
            d = self.progress(*cmd, *(pose - last))
            # Require sustained opposite motion beyond the controller's
            # 14 mm transit tolerance. Ignore isolated braking transients.
            self.reverse = self.reverse - d if d < 0 else 0.0
            self.record["reverse_m"] = max(
                self.reverse, self.record.get("reverse_m", 0.0)
            )
            if self.reverse > 0.014:
                raise MotionStop("TrackingDiverged")
        self.previous = (pose, action[:3].copy())
        if self.limit is None:
            return action
        delta = float(np.linalg.norm(self.force() - self.zero))
        self.record["peak_force_change_n"] = max(
            delta, self.record.get("peak_force_change_n", 0)
        )
        factor = self.scale(delta, self.limit)
        if factor < 0:
            raise MotionStop("ForceLimit")
        scaled = action.copy()
        scaled[:6] *= factor
        return scaled

    def inspect(self, tag):
        a = self.a
        require(a._held_label is None and a._gripper_cmd <= 0, "GripperBusy")
        p = np.array(tag["pos_world"])
        z = max(a._table_z + 0.25, p[2] + tag["half_extents"][2] + 0.17)
        require(z <= self.ceiling()[2], "ViewUnreachable")
        path, _, _ = a._plan_transit_waypoints(tuple(p[:2]), z)
        require(path is not None and len(path), "ViewBlocked")
        points = [np.asarray(w, dtype=float) for w in path]
        check = a._get_fk_guard().check_so3_trajectory(
            a._rgbd,
            a._last_ov_frame,
            a.profile,
            table_z=a._table_z,
            waypoints_pos=[a._ee_pos(), *points],
            rot_start=a._ee_rot(),
            rot_end=a._ee_rot(),
            tags=a._tags,
            clusters=a._last_clusters,
            exclude_labels=[],
            n_samples=12,
            min_clearance_m=0.012,
        )
        require(check.get("ok"), "ViewBlocked")
        reached, _ = a._move_blended_waypoints(points)
        require(reached, "ViewUnreachable")
        return {"ok": True, "view": "wrist"}

    def setup(self, src, dst, via):
        a = self.a
        # Relative shape and enclosure context, never task IDs or benchmark rewards.
        self.key = json.dumps(
            [
                a.profile.name.split(":")[0],
                a.profile.dof,
                a.profile.gripper_max_width_m,
                *[round(v * 50) for t in (src, dst) for v in t["half_extents"]],
                bool(src.get("is_hollow_open")),
                bool(dst.get("is_container")),
            ]
        )
        scores = self.ratings.get(self.key, [0] * 4)
        return dict(
            via=via,
            min=list(a.profile.workspace_min_m),
            max=self.ceiling(),
            experience=scores,
        )

    def ceiling(self):
        a = self.a
        # The overhead camera crop ends below home. Use the measured arm
        # reach for transit height while retaining the profile XY bounds.
        ceiling = list(a.profile.workspace_max_m)
        ceiling[2] = (
            a.profile.arm_base_xyz[2] + (ceiling[0] - a.profile.arm_base_xyz[0]) / 1.05
        )
        return ceiling

    def draw(self, src, dst, req):
        a = self.a
        frame = a._last_ov_frame
        image = Image.fromarray(frame.rgb).copy()
        draw = ImageDraw.Draw(image)
        hover = max(a._table_z + 0.28, dst["pos_world"][2] + 0.19)
        routes = proposals(
            dict(
                req,
                start=[*src["pos_world"][:2], hover],
                end=dst["pos_world"],
                half=src["half_extents"],
                hover=hover,
                obstacles=[
                    [*c["centroid"], *c["half_extents"]] for c in a._last_clusters
                ],
            )
        )
        for r in sorted(routes, key=lambda r: r["id"], reverse=True):
            path = [
                project_point_to_frame(frame, p)
                for p in [src["pos_world"], *r["points"], dst["pos_world"]]
            ]
            if None not in path:
                draw.line(path, fill="cyan" if r["id"] == 0 else "yellow", width=2)
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        self.preview = base64.b64encode(buf.getvalue()).decode()
        self.record["preview"] = routes
        return {"ok": True, "view": "predicted routes"}

    def execute(self, name, args):
        a = self.a
        self.record = {"skill": name, "args": args, "sweeps": []}
        self.trace.append(self.record)
        self.preview = None
        self.limit = None
        self.previous = None
        self.reverse = 0.0
        started = time.monotonic()
        a._motion_session = self
        try:
            result = self._execute(name, dict(args))
        except (ValueError, MotionStop) as e:
            result = {"ok": False, "fault": {"kind": str(e)}}
        finally:
            self.fragile = None
            self.record["execution_s"] = round(time.monotonic() - started, 4)
            a._motion_session = None
            self.limit = None
        fault = result.get("fault")
        if (name in ("carry", "insert") and not result.get("ok")
                and isinstance(fault, dict)
                and fault.get("kind") in {"SweptCollision", "UnreachablePose", "WristSweptCollision"}
                and getattr(a, "_held_label", None) == args.get("label")):
            self.resume_label = args["label"]
        self.record["result"] = result
        return result

    def _execute(self, name, args):
        a = self.a
        ticket, self.resume_label = self.resume_label, None
        src = a._tags.get(args.get("label") or args.get("handle_label"))
        dst = a._tags.get(args.get("target_label"))
        require(src is not None, "TrackingLost")
        if name == "resume_place":
            require(ticket and ticket == args["label"] == a._held_label
                    and src.get("visibility") == "HeldByGripper", "GripUnconfirmed")
            require(dst and dst.get("visibility") == "Visible", "TrackingLost")
            require(self.reference is None and not src.get("fragile")
                    and a._gripper_cmd > 0 and a._held_initial_jaw_w > 0
                    and not a._is_mid_transit_slip(), "GripUnconfirmed")
            proposal = self.setup(src, dst, args.get("via", []))
            return a.execute_skill("carry", dict(label=ticket, target_label=args["target_label"],
                                                  _resume=True, _proposal=proposal, max_retries=0))
        if name == "inspect":
            return self.inspect(src)
        clear = src.get("visibility", "Visible") == "Visible"
        require(clear or (name in NO_GRASP and pose_known(src)), "TrackingLost")
        if args.pop("handling", "normal") == "fragile" or src.get("fragile"):
            profile = getattr(a, "pinch_limits", None)
            if not callable(profile) or not callable(
                getattr(a, "pinch_readings", None)
            ):
                raise MotionStop("CalibratedGripRequired")
            limits = profile(args["label"])
            require(
                limits
                and len(limits) == 2
                and all(math.isfinite(v) and v > 0 for v in limits),
                "CalibratedGripRequired",
            )
            self.fragile = limits
            self.check_pinch(np.zeros(7))
            args.update(max_retries=0)
        if self.reference is not None and name != "relocate":
            # A nonhorizontal frame needs an adapter with frame-aware IK.
            # Never feed local axes to a world-XY skill.
            require(
                callable(getattr(a, "execute_in_frame", None)), "UnsupportedSurface"
            )
            if "target_label" in args:
                require(
                    dst and pose_known(dst),
                    "TrackingLost",
                )
            return a.execute_in_frame(
                name, args, self.reference, self.sectors.get(tuple(src["pos_world"]))
            )
        grip_key = None
        if name == "relocate" and self.reference is not None:
            require(
                callable(getattr(a, "place_on_support", None)), "UnsupportedSurface"
            )
            return a.place_on_support(args, self.reference)
        if name == "relocate":
            uv = args.pop("surface_uv")
            sample = a.query_pixels_3d([uv])[0].get("world_xyz")
            require(
                sample is not None and abs(sample[2] - a._table_z) < 0.008,
                "UnconfirmedSurface",
            )
            radius = max(src["half_extents"][:2])
            for c in a._last_clusters:
                gap = np.maximum(
                    np.abs(np.subtract(c["centroid"][:2], sample[:2]))
                    - c["half_extents"][:2],
                    0.0,
                )
                require(float(np.linalg.norm(gap)) > radius + 0.01, "OccupiedSurface")
            args["target_xyz"] = [
                *sample[:2],
                sample[2] + src["half_extents"][2] + 0.008,
            ]
            name = "carry"
        if name == "carry" and src.get("is_hollow_open") and "grasp_uv" not in args:
            sectors = self.sectors.get(tuple(src["pos_world"]))
            if sectors and sectors["preferred"] is not None:
                self.record["sectors"] = sectors
                if args.get("grasp_mode") == "rim" and "rim_dir_xy" not in args:
                    profile = a.profile
                    shape = json.dumps(
                        [
                            profile.name.split(":")[0],
                            profile.dof,
                            round(profile.gripper_max_width_m, 3),
                            *[round(x * 50) for x in src["half_extents"]],
                            sectors["mask"],
                        ]
                    )
                    candidates = [i for i in range(8) if sectors["mask"] & (1 << i)]
                    selected = max(
                        candidates,
                        key=lambda i: (
                            self.grips.get((shape, i), 0),
                            i == sectors["preferred"],
                        ),
                    )
                    grip_key = shape, selected
                    self.record["selected_sector"] = selected
                    theta = selected * math.pi / 4
                    args["rim_dir_xy"] = [math.cos(theta), math.sin(theta)]
        if "target_xyz" in args:
            require(
                all(
                    lo <= p <= hi
                    for lo, p, hi in zip(
                        a.profile.workspace_min_m,
                        args["target_xyz"],
                        a.profile.workspace_max_m,
                    )
                ),
                "OutsideWorkspace",
            )
        if name == "pinch_pull":
            require(src.get("deformable_ridge"), "NoMeasuredRidge")
            require(
                not src.get("is_hollow_open") and not src.get("is_thin_plate"),
                "AmbiguousRidge",
            )
            require(
                math.dist(src["deformable_ridge"]["xyz"], args["target_xyz"]) <= 0.12,
                "PullTooLong",
            )
            self.limit = args.pop("force_limit_n")
            self.zero = self.force()
            args.update(grasp_mode="ridge", max_retries=0)
            name = "carry"
        elif name in ("carry", "insert", "preview") and "target_xyz" not in args:
            require(
                dst and pose_known(dst), "TrackingLost"
            )
            if "grasp_uv" in args:
                uv = args.pop("grasp_uv")
                depth = a.query_pixels_3d([uv])[0].get("world_xyz")
                require(depth is not None, "InvalidDepth")
                args["_contact_point"] = depth
            via = args.pop("via", [])
            if name == "preview":
                return self.draw(src, dst, self.setup(src, dst, via))
            if "approach_dir" not in args and not src.get("is_thin_plate"):
                args["_proposal"] = self.setup(src, dst, via)
        result = a.execute_skill(name, args)
        if grip_key is not None:
            self.learn_grip(grip_key, result, args)
        if "_proposal" in args:
            self.learn(result, args)
        return result

    def learn_grip(self, key, result, args):
        kind = (result.get("fault") or {}).get("kind")
        if kind in ("GripperEmpty", "GripperSlipped", "MidTransitSlip", "GraspFailed"):
            delta = -1
        elif (
            result.get("ok")
            and result.get("placement_verified") is True
            and result.get("release_xyz")
            and args.get("target_label")
            and not args.get("relation")
        ):
            delta = 1
        else:
            return
        with self.db:
            row = self.db.execute(
                "INSERT INTO grips VALUES(?,?,?) ON CONFLICT(shape,sector) DO UPDATE SET rating=max(-3,min(3,grips.rating+excluded.rating)) RETURNING rating",
                (*key, delta),
            ).fetchone()
        self.grips[key] = row[0]

    def learn(self, result, args):
        # Route zero is a different model proposal each time. Only stable
        # geometric alternatives can share evidence across episodes.
        updates = {
            r["id"]: -1 for r in self.record["sweeps"] if r["id"] and not r["ok"]
        }
        selected = self.record.get("route_id")
        if (
            selected
            and result.get("ok")
            and result.get("placement_verified") is True
            and result.get("release_xyz")
            and not args.get("relation")
            and not self.a._tags[args["label"]].get("is_thin_plate")
        ):
            updates[selected] = 1
        if not updates:
            return
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute(
                "SELECT counts FROM routes WHERE shape=?", (self.key,)
            ).fetchone()
            scores = json.loads(row[0]) if row else [0] * 4
            for i, delta in updates.items():
                scores[i] = max(-3, min(3, scores[i] + delta))
            self.ratings[self.key] = scores
            self.db.execute(
                "INSERT OR REPLACE INTO routes VALUES (?,?)",
                (self.key, json.dumps(scores)),
            )
