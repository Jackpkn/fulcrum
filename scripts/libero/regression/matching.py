"""Match archived camera bounds to current frame-local labels."""

import re


def clusters(snapshot):
    # IDs are frame-local. Compare the observed bounds across frames.
    return {int(i): data for i, data in re.findall(
        r"^\s*- \[(\d+)\] (uv=.+)$", snapshot, re.MULTILINE
    )}


def same_bounds(a, b):
    def values(data):
        return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", data)][2:]

    x, y = values(a), values(b)
    return len(x) == len(y) == 6 and all(
        abs(x[i] - y[i]) <= min(x[i+3], y[i+3]) / 2
        and min(x[i+3], y[i+3]) >= 0.75 * max(x[i+3], y[i+3])
        for i in range(3)
    )
