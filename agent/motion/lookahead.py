"""Bridge frozen sensor evidence to the native lookahead policy."""
import ctypes as ct

from agent.plan_versioning import PlanStamp, find_stale_references, snapshot_object_states
from agent.platforms.skill_runner import _lib


class Lookahead:
    def __init__(self):
        self.policy = _lib().fulcrum_lookahead
        self.policy.argtypes = [ct.c_uint32] * 3 + [ct.c_bool] * 2
        self.policy.restype = ct.c_bool
        self.events = []

    def begin(self, prefix, world, remaining):
        labels = {obj.get("label") for obj in world["objects"]}
        self.stamp = PlanStamp(0, snapshot_object_states(world, labels))
        self.moving = frozenset().union(*(op.moved_labels for op in prefix))
        required = frozenset().union(*(op.referenced_labels for op in prefix))
        allowed = self.policy(remaining, len(self.stamp.objects), len(required),
                              not required.issubset(self.stamp.objects), False)
        self.events.append(dict(start=allowed, remaining=remaining))
        return allowed

    def admit(self, ops, world, tolerance):
        required = frozenset().union(*(op.referenced_labels for op in ops))
        reasons = find_stale_references(self.stamp, world, required, pose_tolerance_m=tolerance)
        changed = bool(reasons or self.moving & required or any(
            "target_xyz" in op.args for op in ops
        ))
        allowed = self.policy(0, len(required.intersection(self.stamp.objects)),
                              len(required), changed, True)
        self.events.append(dict(commit=allowed, stale=reasons))
        return allowed
