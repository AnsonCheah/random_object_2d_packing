"""Mesh -> heightmap rendering via Open3D raycasting (fast)."""
from __future__ import annotations

import numpy as np
import open3d as o3d
import trimesh

HEIGHTMAP_RES_MM = 2.0
SENTINEL_FAR = 1e9


def _build_raycasting_scene(mesh: trimesh.Trimesh) -> o3d.t.geometry.RaycastingScene:
    o3d_legacy = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices.astype(np.float64)),
        o3d.utility.Vector3iVector(mesh.faces.astype(np.int32)),
    )
    o3d_t = o3d.t.geometry.TriangleMesh.from_legacy(o3d_legacy)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d_t)
    return scene


def _cast_axial_rays(
    scene: o3d.t.geometry.RaycastingScene,
    xs: np.ndarray,
    ys: np.ndarray,
    z_start: float,
    direction_z: float,
) -> np.ndarray:
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    n = xx.size
    origins = np.stack([xx.flatten(), yy.flatten(), np.full(n, z_start)], axis=1)
    directions = np.tile([0.0, 0.0, direction_z], (n, 1))
    rays = np.concatenate([origins, directions], axis=1).astype(np.float32)
    result = scene.cast_rays(o3d.core.Tensor(rays))
    t_hit = result["t_hit"].numpy()
    return t_hit.reshape(xx.shape)


def tray_heightmap(
    scene_mesh: trimesh.Trimesh,
    x_extent: float,
    y_extent: float,
    resolution: float = HEIGHTMAP_RES_MM,
    floor_z: float = 0.0,
) -> np.ndarray:
    """Top-down heightmap of `scene_mesh`. H[i, j] = max Z at cell (i, j).

    Cells with no intersection are filled with `floor_z` (assumed flat tray floor).
    Cells whose centres are inside the inner extent of the tray.
    """
    nx = int(np.ceil(x_extent / resolution))
    ny = int(np.ceil(y_extent / resolution))
    xs = -x_extent / 2 + (np.arange(nx) + 0.5) * resolution
    ys = -y_extent / 2 + (np.arange(ny) + 0.5) * resolution

    z_start = float(scene_mesh.bounds[1, 2]) + 100.0
    scene = _build_raycasting_scene(scene_mesh)
    t_hit = _cast_axial_rays(scene, xs, ys, z_start=z_start, direction_z=-1.0)

    z_hit = z_start - t_hit
    H = np.where(np.isinf(t_hit), floor_z, z_hit).astype(np.float32)
    return H


def object_bottom_heightmap(
    combined_mesh: trimesh.Trimesh,
    resolution: float = HEIGHTMAP_RES_MM,
    margin_mm: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Bottom-up silhouette heightmap of `combined_mesh` (gripper + part).

    The heightmap is centred on the mesh's local origin (gripper TCP) so that
    rotations around the array centre correspond to rotations around the TCP, and
    so that cell index nx/2 corresponds to local XY = 0.

    Returns:
      H: (nx, ny) Z values (0.0 where empty).
      valid: (nx, ny) bool mask of occupied cells.
      xy_origin: (x0, y0) local-frame XY of cell (0, 0) centre.
    """
    bounds = combined_mesh.bounds
    half_x = max(abs(bounds[0, 0]), abs(bounds[1, 0])) + margin_mm
    half_y = max(abs(bounds[0, 1]), abs(bounds[1, 1])) + margin_mm
    nx = 2 * int(np.ceil(half_x / resolution))
    ny = 2 * int(np.ceil(half_y / resolution))

    xs = (np.arange(nx) - nx / 2 + 0.5) * resolution
    ys = (np.arange(ny) - ny / 2 + 0.5) * resolution

    z_start = float(bounds[0, 2]) - 100.0
    scene = _build_raycasting_scene(combined_mesh)
    t_hit = _cast_axial_rays(scene, xs, ys, z_start=z_start, direction_z=1.0)

    valid = np.isfinite(t_hit)
    H = np.zeros_like(t_hit, dtype=np.float32)
    H[valid] = z_start + t_hit[valid]

    return H, valid, (float(xs[0]), float(ys[0]))


def pad_or_crop(
    H: np.ndarray, valid: np.ndarray, target_shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Pad or crop a heightmap+valid mask to a target (nx, ny) shape, centred."""
    nx, ny = H.shape
    tx, ty = target_shape
    out_H = np.zeros((tx, ty), dtype=H.dtype)
    out_valid = np.zeros((tx, ty), dtype=bool)

    pad_x = max(0, (tx - nx) // 2)
    pad_y = max(0, (ty - ny) // 2)
    src_x0 = max(0, (nx - tx) // 2)
    src_y0 = max(0, (ny - ty) // 2)
    copy_x = min(nx, tx)
    copy_y = min(ny, ty)

    out_H[pad_x : pad_x + copy_x, pad_y : pad_y + copy_y] = H[
        src_x0 : src_x0 + copy_x, src_y0 : src_y0 + copy_y
    ]
    out_valid[pad_x : pad_x + copy_x, pad_y : pad_y + copy_y] = valid[
        src_x0 : src_x0 + copy_x, src_y0 : src_y0 + copy_y
    ]
    return out_H, out_valid
