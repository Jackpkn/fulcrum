"""Pixels that point at the same middle are one thing. The robot uses the same rule (see eyes.rs)."""

import numpy as np

CELL_M = 0.006
REACH_M = 0.016
FEWEST = 25


def group(votes):
    """Number (from 1) of the thing each vote belongs to, 0 for none. Strongest agreement first."""
    out = np.zeros(len(votes), np.int32)
    if not len(votes):
        return out
    cells, where, count = np.unique(np.floor(votes / CELL_M).astype(np.int32), axis=0, return_inverse=True, return_counts=True)
    where = where.ravel()
    middle = np.stack([np.bincount(where, votes[:, k]) for k in range(3)], 1) / count[:, None]
    near = [np.nonzero(np.abs(cells - c).max(1) <= 1)[0] for c in cells]
    density = np.array([count[n].sum() for n in near])
    free = np.ones(len(cells), bool)
    number = 0
    for c in np.argsort(-density, kind="stable"):
        if not free[c]:
            continue
        around = near[c][free[near[c]]]
        peak = np.average(middle[around], axis=0, weights=count[around])
        mine = free & (np.linalg.norm(middle - peak, axis=1) < REACH_M)
        mine[c] = True
        free &= ~mine
        if count[mine].sum() >= FEWEST:
            number += 1
            out[mine[where]] = number
    return out


def found(truth, guess, fewest=60, overlap=0.5):
    """(things found, things there, groups made): a thing is found when a group covers it with this overlap."""
    there = [t for t in np.unique(truth) if t and (truth == t).sum() >= fewest]
    hits = 0
    for t in there:
        mask = truth == t
        ids, n = np.unique(guess[mask], return_counts=True)
        best = max((k / (mask.sum() + (guess == i).sum() - k) for i, k in zip(ids, n) if i), default=0)
        hits += best > overlap
    return hits, len(there), len(np.unique(guess[guess > 0]))
