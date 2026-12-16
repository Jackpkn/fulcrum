"""Frozen LIBERO panel. Append new layouts separately to preserve comparisons."""

EPISODES = tuple(
    (suite, task, 3)
    for suite, tasks in (("libero_90", (46, 6, 14, 19)), ("libero_10", (0, 6)))
    for task in tasks
)


def key(episode):
    return "_".join(map(str, episode))
