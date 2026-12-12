"""Shape affordance predicates shared by the platform adapters (grasp/placement decisions run in Rust)."""

from __future__ import annotations


def is_rolling_spheroid(half_extents: list[float]) -> bool:
    """Detect compact rolling spheroids (`017_orange`, lemon, apple, ball) from 3D half-extents."""
    hx, hy, hz = (max(float(v), 1e-4) for v in half_extents[:3])
    max_xy = max(hx, hy)
    min_xy = min(hx, hy)
    return (max_xy / min_xy) <= 1.28 and (2.0 * max_xy) <= 0.098 and (0.52 <= (hz / max_xy) <= 1.45)
