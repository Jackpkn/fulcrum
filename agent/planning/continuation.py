"""Admission rules for speculative plans and retries after execution faults."""

import json
import math

from agent.plan_versioning import snapshot_object_states


def frame_bound(value):
    """Image coordinates and cluster indices expire when the scene advances."""
    if isinstance(value, dict):
        return any(k == "cluster_id" or k == "uv" or k.endswith("_uv") or frame_bound(v)
                   for k, v in value.items())
    return isinstance(value, list) and any(map(frame_bound, value))


class FailedAttempts:
    """Invalidate failed action choices until the scene or approach changes."""

    def __init__(self, tolerance):
        self.tolerance = tolerance
        self.failed = {}

    @staticmethod
    def key(op):
        return json.dumps(op.to_dict(), sort_keys=True)

    def record(self, op, world):
        self.failed[self.key(op)] = snapshot_object_states(world, op.referenced_labels)

    def repeated(self, op, world):
        before = self.failed.get(self.key(op))
        if before is None:
            return False
        now = snapshot_object_states(world, op.referenced_labels)
        return not any(
            label not in before
            or obj.held != before[label].held
            or obj.container != before[label].container
            or math.dist(obj.pos_world, before[label].pos_world) > self.tolerance
            for label, obj in now.items()
        )

    def progress(self, moved_labels):
        # A successful operation elsewhere cannot erase a measured failure.
        # Keep the legacy reset for adapters with no object observations.
        self.failed = {
            key: states for key, states in self.failed.items()
            if states and moved_labels.isdisjoint(states)
        }
