"""Zero-copy Python client for Fulcrum's POSIX `mmap` Blackboard (`libfulcrum_shm`).

Attaches directly to the Rust kernel's SeqLock + SPSC ring buffers via C-ABI (`ctypes`)
with sub-microsecond read latency — zero HTTP, zero WebSockets, zero UDP, zero serialization.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import platform
import time
from typing import Any

MAX_DOF = 8
MAX_OBJECT_SLOTS = 128
MAX_SKILL_ENTRIES = 64
DELTA_RING_CAPACITY = 256
MAX_CLUSTERS = 64
MAX_TRACE_STAGES = 12
TRACE_RING_CAPACITY = 32

FNV_OFFSET_BASIS = 0xCBF29CE484222325
FNV_PRIME = 0x00000100000001B3

FAULT_NAMES = {
    0: "None",
    1: "BlockedBy",
    2: "SweptCollision",
    3: "TrackingLost",
    4: "ForceLimitExceeded",
    5: "SlipDetected",
    6: "UnstableStack",
    7: "UnreachablePose",
    8: "InvalidTarget",
    9: "GripperEmpty",
    10: "GripperOccupied",
    11: "EmergencyStop",
    12: "MotionStalled",
}

VISIBILITY_NAMES = {
    0: "Empty",
    1: "Visible",
    2: "Occluded",
    3: "MovedUnconfirmed",
    4: "HeldByGripper",
    5: "TrackingLost",
}

OP_TAG_OBJECT = 1
OP_PICK = 2
OP_PLACE_AT_POSE = 3
OP_STACK = 4
OP_FLIP = 5
OP_CLEAR_BLOCKER = 6
OP_EMERGENCY_STOP = 8
OP_PUSH = 9
OP_POUR = 10
OP_PULL_ARTICULATED = 11
OP_CARRY = 12
OP_PRESS = 13
OP_INSERT = 14

MATERIAL_IDS = {
    "unknown": 0,
    "plastic": 1,
    "rigid_plastic": 1,
    "wood": 2,
    "metal": 3,
    "ceramic": 4,
    "glass": 5,
    "soft": 6,
}


def class_hash(label: str) -> int:
    """Mirror Rust `fulcrum_types::class_hash` (normalized 64-bit FNV-1a)."""
    h = FNV_OFFSET_BASIS
    prev_space = True
    for ch in label.strip().lower().encode("utf-8"):
        is_ws = ch in (9, 10, 11, 12, 13, 32, 45, 95)
        if is_ws:
            if not prev_space:
                h = ((h ^ 95) * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
                prev_space = True
            continue
        prev_space = False
        h = ((h ^ ch) * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


class ObjectKeyC(ctypes.Structure):
    _fields_ = [
        ("class_hash", ctypes.c_uint64),
        ("instance_id", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class SafetyFaultC(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("link_or_code", ctypes.c_uint32),
        ("subject", ObjectKeyC),
        ("blocker", ObjectKeyC),
        ("metric_a", ctypes.c_float),
        ("metric_b", ctypes.c_float),
        ("vec_a", ctypes.c_float * 3),
        ("_pad", ctypes.c_uint32),
    ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": FAULT_NAMES.get(self.kind, f"Unknown({self.kind})"),
            "link_or_code": int(self.link_or_code),
            "subject": {"class_hash": hex(self.subject.class_hash), "instance_id": int(self.subject.instance_id)},
            "blocker": {"class_hash": hex(self.blocker.class_hash), "instance_id": int(self.blocker.instance_id)},
            "metric_a": round(float(self.metric_a), 5),
            "metric_b": round(float(self.metric_b), 5),
            "vec_a": [round(float(v), 4) for v in self.vec_a],
        }


class ObjectSlotC(ctypes.Structure):
    _fields_ = [
        ("key", ObjectKeyC),
        ("pos_world", ctypes.c_float * 3),
        ("quat_world", ctypes.c_float * 4),
        ("vel_world", ctypes.c_float * 3),
        ("half_extents", ctypes.c_float * 3),
        ("top_normal_world", ctypes.c_float * 3),
        ("fragility", ctypes.c_float),
        ("tilt_limit_rad", ctypes.c_float),
        ("mass_prior_kg", ctypes.c_float),
        ("confidence", ctypes.c_float),
        ("last_seen_ns", ctypes.c_uint64),
        ("occluded_by_slot", ctypes.c_int32),
        ("visibility", ctypes.c_uint8),
        ("material", ctypes.c_uint8),
        ("is_container", ctypes.c_uint8),
        ("has_liquid", ctypes.c_uint8),
        ("label", ctypes.c_char * 32),
        ("track_id", ctypes.c_uint32),
        ("_pad_sig", ctypes.c_uint32),
        ("visual_sig", ctypes.c_float * 8),
    ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label.decode("utf-8", errors="replace"),
            "track_id": int(self.track_id),
            "class_hash": hex(self.key.class_hash),
            "instance_id": int(self.key.instance_id),
            "pos_world": [round(float(v), 4) for v in self.pos_world],
            "quat_world": [round(float(v), 5) for v in self.quat_world],
            "vel_world": [round(float(v), 4) for v in self.vel_world],
            "half_extents": [round(float(v), 4) for v in self.half_extents],
            "top_normal_world": [round(float(v), 4) for v in self.top_normal_world],
            "visibility": VISIBILITY_NAMES.get(self.visibility, "Unknown"),
            "confidence": round(float(self.confidence), 3),
            "fragility": round(float(self.fragility), 2),
            "is_container": bool(self.is_container),
            "has_liquid": bool(self.has_liquid),
        }


class SkillEntryC(ctypes.Structure):
    _fields_ = [
        ("class_hash", ctypes.c_uint64),
        ("preferred_grasp", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
        ("learned_grip_force_n", ctypes.c_float),
        ("local_grasp_offset", ctypes.c_float * 3),
        ("local_grasp_quat", ctypes.c_float * 4),
        ("local_flip_axis", ctypes.c_float * 3),
        ("approach_clearance_m", ctypes.c_float),
        ("successes", ctypes.c_uint32),
        ("slips", ctypes.c_uint32),
        ("jams", ctypes.c_uint32),
        ("last_fault_kind", ctypes.c_uint32),
    ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_hash": hex(self.class_hash),
            "preferred_grasp": int(self.preferred_grasp),
            "learned_grip_force_n": round(float(self.learned_grip_force_n), 2),
            "successes": int(self.successes),
            "slips": int(self.slips),
            "jams": int(self.jams),
            "last_fault": FAULT_NAMES.get(self.last_fault_kind, "Unknown"),
        }


class DeltaEventC(ctypes.Structure):
    _fields_ = [
        ("seq", ctypes.c_uint64),
        ("timestamp_ns", ctypes.c_uint64),
        ("kind", ctypes.c_uint32),
        ("fault_kind", ctypes.c_uint32),
        ("subject", ObjectKeyC),
        ("secondary", ObjectKeyC),
        ("pos_world", ctypes.c_float * 3),
        ("metric", ctypes.c_float),
    ]


class RobotTelemetryC(ctypes.Structure):
    _fields_ = [
        ("timestamp_ns", ctypes.c_uint64),
        ("mode", ctypes.c_uint32),
        ("dof", ctypes.c_uint32),
        ("q", ctypes.c_float * MAX_DOF),
        ("qdot", ctypes.c_float * MAX_DOF),
        ("ee_pos", ctypes.c_float * 3),
        ("ee_quat", ctypes.c_float * 4),
        ("jaw_width_m", ctypes.c_float),
        ("ext_force_world", ctypes.c_float * 3),
        ("estimated_payload_n", ctypes.c_float),
        ("held_object", ObjectKeyC),
        ("active_fault", SafetyFaultC),
    ]


class CommandPacketC(ctypes.Structure):
    _fields_ = [
        ("cmd_id", ctypes.c_uint64),
        ("op", ctypes.c_uint32),
        ("grasp_mode", ctypes.c_uint32),
        ("primary", ObjectKeyC),
        ("secondary", ObjectKeyC),
        ("target_pos", ctypes.c_float * 3),
        ("target_axis", ctypes.c_float * 3),
        ("angle_rad", ctypes.c_float),
        ("allow_auto_clear_blocker", ctypes.c_uint8),
        ("upright_lock", ctypes.c_uint8),
        ("fragility", ctypes.c_uint8),
        ("is_container", ctypes.c_uint8),
        ("label", ctypes.c_char * 32),
    ]


class CommandReceiptC(ctypes.Structure):
    _fields_ = [
        ("cmd_id", ctypes.c_uint64),
        ("ok", ctypes.c_uint8),
        ("auto_cleared_blocker", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("duration_us", ctypes.c_uint64),
        ("peak_force_n", ctypes.c_float),
        ("min_clearance_m", ctypes.c_float),
        ("fault", SafetyFaultC),
    ]


class StageTimingC(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 20),
        ("wall_us", ctypes.c_uint32),
        ("sim_ms", ctypes.c_uint32),
    ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.name.decode("utf-8", errors="replace"),
            "wall_us": int(self.wall_us),
            "sim_ms": int(self.sim_ms),
        }


class UnlabeledClusterC(ctypes.Structure):
    _fields_ = [
        ("cluster_id", ctypes.c_uint32),
        ("point_count", ctypes.c_uint32),
        ("centroid", ctypes.c_float * 3),
        ("half_extents", ctypes.c_float * 3),
        ("quat_world", ctypes.c_float * 4),
        ("tagged_key", ObjectKeyC),
    ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": int(self.cluster_id),
            "point_count": int(self.point_count),
            "centroid": [round(float(v), 4) for v in self.centroid],
            "half_extents": [round(float(v), 4) for v in self.half_extents],
            "quat_world": [round(float(v), 5) for v in self.quat_world],
            "tagged_key": {
                "class_hash": hex(self.tagged_key.class_hash),
                "instance_id": int(self.tagged_key.instance_id),
            },
        }


class CommandTraceC(ctypes.Structure):
    _fields_ = [
        ("cmd_id", ctypes.c_uint64),
        ("total_wall_us", ctypes.c_uint64),
        ("plan_us", ctypes.c_uint64),
        ("blocker_diag_us", ctypes.c_uint64),
        ("exec_wall_us", ctypes.c_uint64),
        ("op", ctypes.c_uint32),
        ("fault_kind", ctypes.c_uint32),
        ("fault_capsule_idx", ctypes.c_uint32),
        ("sim_time_ms", ctypes.c_uint32),
        ("ccd_checks", ctypes.c_uint32),
        ("tick_count", ctypes.c_uint32),
        ("tick_avg_us", ctypes.c_uint32),
        ("tick_p99_us", ctypes.c_uint32),
        ("tick_max_us", ctypes.c_uint32),
        ("peak_force_n", ctypes.c_float),
        ("min_clearance_m", ctypes.c_float),
        ("ok", ctypes.c_uint8),
        ("auto_cleared_blocker", ctypes.c_uint8),
        ("dof", ctypes.c_uint8),
        ("stage_count", ctypes.c_uint8),
        ("fault_link_name", ctypes.c_char * 24),
        ("stages", StageTimingC * MAX_TRACE_STAGES),
    ]

    def to_dict(self) -> dict[str, Any]:
        n_st = min(int(self.stage_count), MAX_TRACE_STAGES)
        return {
            "cmd_id": int(self.cmd_id),
            "op": int(self.op),
            "ok": bool(self.ok),
            "auto_cleared_blocker": bool(self.auto_cleared_blocker),
            "dof": int(self.dof),
            "total_wall_us": int(self.total_wall_us),
            "plan_us": int(self.plan_us),
            "blocker_diag_us": int(self.blocker_diag_us),
            "exec_wall_us": int(self.exec_wall_us),
            "sim_time_ms": int(self.sim_time_ms),
            "ccd_checks": int(self.ccd_checks),
            "tick_count": int(self.tick_count),
            "tick_avg_us": int(self.tick_avg_us),
            "tick_p99_us": int(self.tick_p99_us),
            "tick_max_us": int(self.tick_max_us),
            "peak_force_n": round(float(self.peak_force_n), 2),
            "min_clearance_m": round(float(self.min_clearance_m), 4),
            "fault_kind": FAULT_NAMES.get(int(self.fault_kind), f"Unknown({self.fault_kind})"),
            "fault_capsule_idx": int(self.fault_capsule_idx),
            "fault_link": self.fault_link_name.decode("utf-8", errors="replace"),
            "stages": [self.stages[i].to_dict() for i in range(n_st)],
        }


def _default_lib_path() -> Path:
    root = Path(__file__).resolve().parent.parent.parent
    ext = "dylib" if platform.system() == "Darwin" else "so"
    for profile in ("release", "debug"):
        cand = root / "target" / profile / f"libfulcrum_shm.{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"libfulcrum_shm.{ext} not found under {root / 'target'}. Run `cargo build --release` first."
    )


class FulcrumShmClient:
    """Zero-copy shared-memory client for controlling a live Fulcrum daemon."""

    def __init__(self, shm_path: str | Path = "/tmp/fulcrum_bus.shm", lib_path: str | Path | None = None) -> None:
        lib_file = Path(lib_path) if lib_path is not None else _default_lib_path()
        self._lib = ctypes.CDLL(str(lib_file))
        self._configure_signatures()
        self._handle = self._lib.fulcrum_shm_attach(str(shm_path).encode("utf-8"))
        if not self._handle:
            raise RuntimeError(f"Failed to attach to Fulcrum SHM Blackboard at {shm_path}")
        self._next_cmd_id = 1
        self._last_delta_seq = 0
        # Pre-allocated ctypes buffers for zero-allocation hot-path SHM reads.
        self._telem_buf = RobotTelemetryC()
        self._objs_buf = (ObjectSlotC * MAX_OBJECT_SLOTS)()
        self._skills_buf = (SkillEntryC * MAX_SKILL_ENTRIES)()
        self._deltas_buf = (DeltaEventC * DELTA_RING_CAPACITY)()
        self._traces_buf = (CommandTraceC * TRACE_RING_CAPACITY)()
        self._clusters_buf = (UnlabeledClusterC * MAX_CLUSTERS)()

    def _configure_signatures(self) -> None:
        self._lib.fulcrum_shm_attach.argtypes = [ctypes.c_char_p]
        self._lib.fulcrum_shm_attach.restype = ctypes.c_void_p
        self._lib.fulcrum_shm_close.argtypes = [ctypes.c_void_p]
        self._lib.fulcrum_shm_read_telemetry.argtypes = [ctypes.c_void_p, ctypes.POINTER(RobotTelemetryC)]
        self._lib.fulcrum_shm_read_telemetry.restype = ctypes.c_int32
        self._lib.fulcrum_shm_read_objects.argtypes = [ctypes.c_void_p, ctypes.POINTER(ObjectSlotC), ctypes.c_uint32]
        self._lib.fulcrum_shm_read_objects.restype = ctypes.c_int32
        self._lib.fulcrum_shm_read_skills.argtypes = [ctypes.c_void_p, ctypes.POINTER(SkillEntryC), ctypes.c_uint32]
        self._lib.fulcrum_shm_read_skills.restype = ctypes.c_int32
        self._lib.fulcrum_shm_read_deltas.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(DeltaEventC),
            ctypes.c_uint32,
        ]
        self._lib.fulcrum_shm_read_deltas.restype = ctypes.c_int32
        self._lib.fulcrum_shm_push_command.argtypes = [ctypes.c_void_p, ctypes.POINTER(CommandPacketC)]
        self._lib.fulcrum_shm_push_command.restype = ctypes.c_int32
        self._lib.fulcrum_shm_pop_receipt.argtypes = [ctypes.c_void_p, ctypes.POINTER(CommandReceiptC)]
        self._lib.fulcrum_shm_pop_receipt.restype = ctypes.c_int32
        self._lib.fulcrum_shm_read_traces.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CommandTraceC),
            ctypes.c_uint32,
        ]
        self._lib.fulcrum_shm_read_traces.restype = ctypes.c_int32
        self._lib.fulcrum_shm_read_clusters.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(UnlabeledClusterC),
            ctypes.c_uint32,
        ]
        self._lib.fulcrum_shm_read_clusters.restype = ctypes.c_int32

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.fulcrum_shm_close(self._handle)
            self._handle = None

    def __enter__(self) -> FulcrumShmClient:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def observe_world(self) -> dict[str, Any]:
        telem = self._telem_buf
        self._lib.fulcrum_shm_read_telemetry(self._handle, ctypes.byref(telem))

        objs_buf = self._objs_buf
        n_obj = self._lib.fulcrum_shm_read_objects(self._handle, objs_buf, MAX_OBJECT_SLOTS)

        skills_buf = self._skills_buf
        n_sk = self._lib.fulcrum_shm_read_skills(self._handle, skills_buf, MAX_SKILL_ENTRIES)

        deltas_buf = self._deltas_buf
        n_ev = self._lib.fulcrum_shm_read_deltas(self._handle, self._last_delta_seq, deltas_buf, DELTA_RING_CAPACITY)
        clusters_buf = self._clusters_buf
        n_cl = self._lib.fulcrum_shm_read_clusters(self._handle, clusters_buf, MAX_CLUSTERS)
        events = []
        for i in range(max(0, n_ev)):
            ev = deltas_buf[i]
            self._last_delta_seq = max(self._last_delta_seq, int(ev.seq))
            events.append({"seq": int(ev.seq), "kind": int(ev.kind), "pos": [round(float(v), 4) for v in ev.pos_world]})

        dof = max(0, min(MAX_DOF, int(telem.dof)))
        return {
            "telemetry": {
                "timestamp_ns": int(telem.timestamp_ns),
                "dof": dof,
                "q": [round(float(telem.q[i]), 5) for i in range(dof)],
                "ee_pos": [round(float(v), 4) for v in telem.ee_pos],
                "jaw_width_m": round(float(telem.jaw_width_m), 4),
                "ext_force_world": [round(float(v), 2) for v in telem.ext_force_world],
                "active_fault": telem.active_fault.to_dict(),
            },
            "objects": [objs_buf[i].to_dict() for i in range(max(0, n_obj))],
            "clusters": [clusters_buf[i].to_dict() for i in range(max(0, n_cl))],
            "skills": [skills_buf[i].to_dict() for i in range(max(0, n_sk))],
            "recent_deltas": events,
        }

    def send_command(self, cmd: CommandPacketC, *, timeout_s: float = 60.0) -> dict[str, Any]:
        cmd.cmd_id = self._next_cmd_id
        self._next_cmd_id += 1
        rc = self._lib.fulcrum_shm_push_command(self._handle, ctypes.byref(cmd))
        if rc != 0:
            raise RuntimeError(f"SHM command ring push failed (rc={rc})")

        deadline = time.monotonic() + timeout_s
        rec = CommandReceiptC()
        while time.monotonic() < deadline:
            got = self._lib.fulcrum_shm_pop_receipt(self._handle, ctypes.byref(rec))
            if got == 1 and int(rec.cmd_id) == int(cmd.cmd_id):
                return {
                    "cmd_id": int(rec.cmd_id),
                    "ok": bool(rec.ok),
                    "auto_cleared_blocker": bool(rec.auto_cleared_blocker),
                    "duration_us": int(rec.duration_us),
                    "peak_force_n": round(float(rec.peak_force_n), 2),
                    "min_clearance_m": round(float(rec.min_clearance_m), 4),
                    "fault": rec.fault.to_dict(),
                }
            time.sleep(0.001)
        raise TimeoutError(f"Timed out waiting for receipt of cmd_id={cmd.cmd_id}")

    def pick(self, label: str, instance_id: int = 1, *, allow_auto_clear: bool = True) -> dict[str, Any]:
        cmd = CommandPacketC(
            op=OP_PICK,
            primary=ObjectKeyC(class_hash(label), instance_id, 0),
            allow_auto_clear_blocker=1 if allow_auto_clear else 0,
        )
        return self.send_command(cmd)

    def place(self, xyz: tuple[float, float, float]) -> dict[str, Any]:
        cmd = CommandPacketC(op=OP_PLACE_AT_POSE, target_pos=(ctypes.c_float * 3)(*xyz), upright_lock=1)
        return self.send_command(cmd)

    def stack(
        self,
        top_label: str,
        base_label: str,
        top_instance: int = 1,
        base_instance: int = 1,
        *,
        allow_auto_clear: bool = True,
    ) -> dict[str, Any]:
        cmd = CommandPacketC(
            op=OP_STACK,
            primary=ObjectKeyC(class_hash(top_label), top_instance, 0),
            secondary=ObjectKeyC(class_hash(base_label), base_instance, 0),
            allow_auto_clear_blocker=1 if allow_auto_clear else 0,
        )
        return self.send_command(cmd)

    def flip(
        self,
        label: str,
        instance_id: int = 1,
        *,
        axis: tuple[float, float, float] = (1.0, 0.0, 0.0),
        angle_rad: float = 3.14159265,
        allow_auto_clear: bool = True,
    ) -> dict[str, Any]:
        cmd = CommandPacketC(
            op=OP_FLIP,
            primary=ObjectKeyC(class_hash(label), instance_id, 0),
            target_axis=(ctypes.c_float * 3)(*axis),
            angle_rad=float(angle_rad),
            allow_auto_clear_blocker=1 if allow_auto_clear else 0,
        )
        return self.send_command(cmd)

    def emergency_stop(self) -> dict[str, Any]:
        return self.send_command(CommandPacketC(op=OP_EMERGENCY_STOP))

    def tag_object(
        self,
        cluster_id: int,
        label: str,
        instance_id: int = 1,
        *,
        material: str = "unknown",
        fragility: float = 0.3,
        is_container: bool = False,
        has_liquid: bool = False,
    ) -> dict[str, Any]:
        raw_label = label.strip().encode("utf-8")[:31]
        cmd = CommandPacketC(
            op=OP_TAG_OBJECT,
            grasp_mode=MATERIAL_IDS.get(material.strip().lower(), 0),
            primary=ObjectKeyC(class_hash(label), instance_id, 0),
            secondary=ObjectKeyC(0, int(cluster_id), 0),
            upright_lock=1 if has_liquid else 0,
            fragility=max(0, min(255, int(round(fragility * 255.0)))),
            is_container=1 if is_container else 0,
            label=raw_label,
        )
        return self.send_command(cmd)

    def push(
        self,
        label: str,
        target_xyz: tuple[float, float, float],
        instance_id: int = 1,
    ) -> dict[str, Any]:
        cmd = CommandPacketC(
            op=OP_PUSH,
            primary=ObjectKeyC(class_hash(label), instance_id, 0),
            target_pos=(ctypes.c_float * 3)(*target_xyz),
        )
        return self.send_command(cmd)

    def pour(
        self,
        source_label: str,
        target_label: str,
        source_instance: int = 1,
        target_instance: int = 1,
        *,
        angle_rad: float = 1.82,
        allow_auto_clear: bool = True,
    ) -> dict[str, Any]:
        cmd = CommandPacketC(
            op=OP_POUR,
            primary=ObjectKeyC(class_hash(source_label), source_instance, 0),
            secondary=ObjectKeyC(class_hash(target_label), target_instance, 0),
            angle_rad=float(angle_rad),
            allow_auto_clear_blocker=1 if allow_auto_clear else 0,
        )
        return self.send_command(cmd)

    def pull_articulated(
        self,
        handle_label: str,
        *,
        instance_id: int = 1,
        pull_axis_hint: tuple[float, float, float] = (0.0, -1.0, 0.0),
        distance_m: float = 0.12,
    ) -> dict[str, Any]:
        cmd = CommandPacketC(
            op=OP_PULL_ARTICULATED,
            primary=ObjectKeyC(class_hash(handle_label), instance_id, 0),
            target_axis=(ctypes.c_float * 3)(*pull_axis_hint),
            angle_rad=float(distance_m),
        )
        return self.send_command(cmd)

    def carry(
        self,
        label: str,
        *,
        target_label: str | None = None,
        target_xyz: tuple[float, float, float] | None = None,
        instance_id: int = 1,
        target_instance: int = 1,
        allow_auto_clear: bool = True,
    ) -> dict[str, Any]:
        sec = ObjectKeyC(class_hash(target_label), target_instance, 0) if target_label else ObjectKeyC(0, 0, 0)
        xyz = target_xyz if target_xyz is not None else (0.0, 0.0, 0.0)
        cmd = CommandPacketC(
            op=OP_CARRY,
            primary=ObjectKeyC(class_hash(label), instance_id, 0),
            secondary=sec,
            target_pos=(ctypes.c_float * 3)(*xyz),
            allow_auto_clear_blocker=1 if allow_auto_clear else 0,
        )
        return self.send_command(cmd)

    def press(
        self,
        label: str,
        *,
        instance_id: int = 1,
        axis: tuple[float, float, float] = (0.0, 0.0, -1.0),
        force_n: float = 5.0,
    ) -> dict[str, Any]:
        cmd = CommandPacketC(
            op=OP_PRESS,
            primary=ObjectKeyC(class_hash(label), instance_id, 0),
            target_axis=(ctypes.c_float * 3)(*axis),
            angle_rad=float(force_n),
        )
        return self.send_command(cmd)

    def insert(
        self,
        source_label: str,
        receptacle_label: str,
        *,
        source_instance: int = 1,
        receptacle_instance: int = 1,
        allow_auto_clear: bool = True,
    ) -> dict[str, Any]:
        cmd = CommandPacketC(
            op=OP_INSERT,
            primary=ObjectKeyC(class_hash(source_label), source_instance, 0),
            secondary=ObjectKeyC(class_hash(receptacle_label), receptacle_instance, 0),
            allow_auto_clear_blocker=1 if allow_auto_clear else 0,
        )
        return self.send_command(cmd)

    def get_traces(self, *, cmd_id: int = 0, limit: int = 5) -> list[dict[str, Any]]:
        buf = self._traces_buf
        n = self._lib.fulcrum_shm_read_traces(self._handle, buf, TRACE_RING_CAPACITY)
        traces = [buf[i].to_dict() for i in range(max(0, n))]
        if cmd_id > 0:
            traces = [t for t in traces if t["cmd_id"] == cmd_id]
        return traces[: max(1, limit)]
