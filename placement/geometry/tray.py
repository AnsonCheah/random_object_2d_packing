"""Tray geometry. Frame origin at the centre of the inner floor, Z up."""
from __future__ import annotations

import numpy as np
import trimesh

TRAY_X = 760.0
TRAY_Y = 590.0
TRAY_Z = 80.0
TRAY_WALL = 10.0


def make_tray_mesh() -> trimesh.Trimesh:
    floor = trimesh.creation.box(
        extents=[TRAY_X + 2 * TRAY_WALL, TRAY_Y + 2 * TRAY_WALL, TRAY_WALL]
    )
    floor.apply_translation([0, 0, -TRAY_WALL / 2])

    walls = []
    for sx, sy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        if sx != 0:
            ext = [TRAY_WALL, TRAY_Y + 2 * TRAY_WALL, TRAY_Z]
            tx = sx * (TRAY_X / 2 + TRAY_WALL / 2)
            ty = 0.0
        else:
            ext = [TRAY_X, TRAY_WALL, TRAY_Z]
            tx = 0.0
            ty = sy * (TRAY_Y / 2 + TRAY_WALL / 2)
        wall = trimesh.creation.box(extents=ext)
        wall.apply_translation([tx, ty, TRAY_Z / 2])
        walls.append(wall)

    parts = [floor, *walls]
    mesh = trimesh.util.concatenate(parts)
    return mesh


def inside_inner_extent(x: float, y: float, margin: float = 0.0) -> bool:
    return abs(x) <= TRAY_X / 2 - margin and abs(y) <= TRAY_Y / 2 - margin
