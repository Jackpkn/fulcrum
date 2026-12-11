"""C11/NEON Detour Waypoint Planner & Blocker Attribution / Auto-Clear Bridge.

Brings `fulcrum-control`'s curved collision-free detour planning and `BlockerAnalyzer`
(`BlockedBy` attribution + collision-free table parking) to any Python `PlatformAdapter`
backed by `libfulcrum_memory.dylib`.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np


ClearanceCheckFn = Callable[[np.ndarray, np.ndarray, list[str] | None], tuple[float, str]]


def plan_clear_transit_waypoints(
    start_xyz: np.ndarray,
    goal_xy: tuple[float, float],
    base_hover_z: float,
    table_z: float,
    arm_base_xyz: tuple[float, float, float],
    workspace_min: tuple[float, float, float],
    workspace_max: tuple[float, float, float],
    check_segment_fn: ClearanceCheckFn,
    *,
    exclude_labels: list[str] | None = None,
    min_clearance_m: float = 0.012,
) -> tuple[list[np.ndarray] | None, float, str]:
    """Plan a 1-segment (vertical lift) or 2-segment (lateral C11/NEON detour) collision-free path.

    Returns `(waypoints, best_clearance_m, worst_link)` where `waypoints` ends at `[gx, gy, hz]`.
    """
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    max_z = max(base_hover_z, table_z + 0.44)
    best_d = -1.0
    best_link = "unknown"

    # Stage 1: Fast vertical lift search (0..18 cm above base_hover_z).
    for step in range(5):
        hz = min(base_hover_z + 0.045 * step, max_z)
        wp = np.array([gx, gy, hz], dtype=np.float64)
        d, link = check_segment_fn(start_xyz, wp, exclude_labels)
        if d > best_d:
            best_d, best_link = d, link
        if d >= min_clearance_m:
            return [wp], d, link
        if hz >= max_z - 1e-4:
            break

    # Stage 2: Lateral NEON-verified detour arc around tall overhanging or towering obstacles.
    s_xy = np.asarray(start_xyz[:2], dtype=np.float64)
    g_xy = np.array([gx, gy], dtype=np.float64)
    chord = g_xy - s_xy
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 0.02:
        return None, best_d, best_link

    perp = np.array([-chord[1] / chord_len, chord[0] / chord_len], dtype=np.float64)
    mid_xy = 0.5 * (s_xy + g_xy)
    to_base = np.asarray(arm_base_xyz[:2], dtype=np.float64) - mid_xy
    tb_norm = float(np.linalg.norm(to_base))
    toward_base = (to_base / tb_norm) if tb_norm > 1e-4 else -perp

    candidate_dirs = [perp, -perp, toward_base]
    for hz in (min(base_hover_z + 0.08, max_z), max_z):
        for offset_m in (0.11, 0.19, 0.27):
            for u in candidate_dirs:
                cand_xy = mid_xy + u * offset_m
                if not (
                    workspace_min[0] + 0.02 <= cand_xy[0] <= workspace_max[0] - 0.02
                    and workspace_min[1] + 0.02 <= cand_xy[1] <= workspace_max[1] - 0.02
                ):
                    continue
                via = np.array([float(cand_xy[0]), float(cand_xy[1]), hz], dtype=np.float64)
                end = np.array([gx, gy, hz], dtype=np.float64)
                d1, l1 = check_segment_fn(start_xyz, via, exclude_labels)
                if d1 < min_clearance_m:
                    if d1 > best_d:
                        best_d, best_link = d1, l1
                    continue
                d2, l2 = check_segment_fn(via, end, exclude_labels)
                d_both = min(d1, d2)
                link_both = l1 if d1 <= d2 else l2
                if d_both > best_d:
                    best_d, best_link = d_both, link_both
                if d_both >= min_clearance_m:
                    return [via, end], d_both, link_both

    return None, best_d, best_link


def diagnose_nearest_blocker(
    target_xy: tuple[float, float],
    target_label: str | None,
    tags: dict[str, dict[str, Any]],
    clusters: list[dict[str, Any]],
    *,
    max_blocker_dist_m: float = 0.15,
) -> dict[str, Any] | None:
    """Identify the neighboring object or cluster obstructing grasp/placement at `target_xy`."""
    tx, ty = float(target_xy[0]), float(target_xy[1])
    best: dict[str, Any] | None = None
    best_edge_d = max_blocker_dist_m

    for lbl, meta in tags.items():
        if lbl == target_label:
            continue
        pos = meta.get("pos_world")
        he = meta.get("half_extents", [0.03, 0.03, 0.03])
        if not pos:
            continue
        d_center = math.hypot(float(pos[0]) - tx, float(pos[1]) - ty)
        if d_center < 0.015:
            continue
        edge_d = d_center - max(float(he[0]), float(he[1]))
        if edge_d < best_edge_d:
            best_edge_d = edge_d
            best = {"blocker_label": lbl, "cluster_id": None, "pos_world": list(pos), "edge_dist_m": round(edge_d, 4)}

    if best is not None:
        return best

    for cl in clusters:
        cpos = cl["centroid"]
        d_center = math.hypot(float(cpos[0]) - tx, float(cpos[1]) - ty)
        if d_center < 0.030:
            continue
        he = cl.get("half_extents", [0.03, 0.03, 0.03])
        edge_d = d_center - max(float(he[0]), float(he[1]))
        if edge_d < best_edge_d:
            best_edge_d = edge_d
            best = {
                "blocker_label": None,
                "cluster_id": int(cl["cluster_id"]),
                "pos_world": list(cpos),
                "edge_dist_m": round(edge_d, 4),
            }
    return best


def find_clear_parking_xyz(
    blocker_pos: list[float],
    blocker_he: list[float],
    avoid_points_xy: list[tuple[float, float]],
    clusters: list[dict[str, Any]],
    table_z: float,
    workspace_min: tuple[float, float, float],
    workspace_max: tuple[float, float, float],
) -> list[float] | None:
    """Find the closest collision-free tabletop parking coordinate outside active task corridors."""
    bx, by = float(blocker_pos[0]), float(blocker_pos[1])
    b_rad = max(float(blocker_he[0]), float(blocker_he[1]), 0.035) + 0.035
    best_xy: tuple[float, float] | None = None
    best_cost = 1e9

    for ring_r in (0.14, 0.20, 0.26):
        for k in range(12):
            ang = k * (math.tau / 12.0)
            cx = bx + ring_r * math.cos(ang)
            cy = by + ring_r * math.sin(ang)
            if not (
                workspace_min[0] + b_rad <= cx <= workspace_max[0] - b_rad
                and workspace_min[1] + b_rad <= cy <= workspace_max[1] - b_rad
            ):
                continue
            if any(math.hypot(cx - ax, cy - ay) < b_rad + 0.06 for ax, ay in avoid_points_xy):
                continue
            collision = False
            for cl in clusters:
                ox, oy = float(cl["centroid"][0]), float(cl["centroid"][1])
                if math.hypot(ox - bx, oy - by) < 0.03:
                    continue
                o_rad = max(float(cl["half_extents"][0]), float(cl["half_extents"][1]))
                if math.hypot(cx - ox, cy - oy) < b_rad + o_rad + 0.015:
                    collision = True
                    break
            if not collision and ring_r < best_cost:
                best_cost = ring_r
                best_xy = (cx, cy)
        if best_xy is not None:
            break

    if best_xy is None:
        return None
    return [round(best_xy[0], 4), round(best_xy[1], 4), round(table_z + float(blocker_he[2]) + 0.030, 4)]
