"""Heightmap operations: yaw rotation + min-plus erosion via configurable backend."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import rotate as scipy_rotate

from placement.backends.base import PlacementBackend


def rotate_heightmap(
    H: np.ndarray, valid: np.ndarray, angle_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a (heightmap, valid) pair around their centre."""
    if angle_deg == 0:
        return H.copy(), valid.copy()
    H_rot = scipy_rotate(
        H, angle_deg, reshape=True, mode="constant", cval=0.0, order=1
    ).astype(np.float32)
    valid_rot = scipy_rotate(
        valid.astype(np.float32), angle_deg, reshape=True, mode="constant", cval=0.0, order=1
    ) > 0.5
    H_rot[~valid_rot] = 0.0
    return H_rot, valid_rot


def stack_orientations(
    heightmaps: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Pad each (H, valid) to a common shape and stack on a new leading axis."""
    max_x = max(h.shape[0] for h, _ in heightmaps)
    max_y = max(h.shape[1] for h, _ in heightmaps)

    n = len(heightmaps)
    H_stack = np.zeros((n, max_x, max_y), dtype=np.float32)
    V_stack = np.zeros((n, max_x, max_y), dtype=bool)

    for k, (H, V) in enumerate(heightmaps):
        nx, ny = H.shape
        ox = (max_x - nx) // 2
        oy = (max_y - ny) // 2
        H_stack[k, ox : ox + nx, oy : oy + ny] = H
        V_stack[k, ox : ox + nx, oy : oy + ny] = V

    return H_stack, V_stack


def compute_tightest_z_per_orientation(
    H_tray: np.ndarray,
    H_obj_stack: np.ndarray,
    valid_stack: np.ndarray,
    backend: PlacementBackend,
    stride: int = 1,
) -> np.ndarray:
    """Dispatch the min-plus erosion to a backend.

    Returns Z[n_orient, out_x, out_y] = tightest feasible Z_place at each (orient, x, y).
    Infeasible cells contain +inf.
    """
    return backend.tightest_z(H_tray, H_obj_stack, valid_stack, stride=stride)
