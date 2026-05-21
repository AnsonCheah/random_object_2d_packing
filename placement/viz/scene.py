"""Open3D-based visualisation of placement scenes."""
from __future__ import annotations

import numpy as np
import open3d as o3d
import trimesh

from placement.geometry.gripper import make_gripper_mesh
from placement.geometry.tray import TRAY_X, TRAY_Y, TRAY_Z

_TRAY_COLOR = (0.65, 0.65, 0.68)
_GRIPPER_COLOR = (0.45, 0.50, 0.60)
_INITIAL_PART_COLOR = (0.95, 0.55, 0.20)
_TOP1_PART_COLOR = (0.20, 0.85, 0.35)
_TOP1_GRIPPER_COLOR = (0.30, 0.55, 0.85)
_ACCUMULATED_COLORS = [
    (0.85, 0.60, 0.30),
    (0.55, 0.75, 0.35),
    (0.85, 0.45, 0.65),
    (0.45, 0.80, 0.80),
    (0.80, 0.80, 0.30),
    (0.55, 0.45, 0.85),
]


def _to_o3d(mesh: trimesh.Trimesh, color: tuple[float, float, float]) -> o3d.geometry.TriangleMesh:
    o = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices.astype(np.float64)),
        o3d.utility.Vector3iVector(mesh.faces.astype(np.int32)),
    )
    o.paint_uniform_color(color)
    o.compute_vertex_normals()
    return o


def _viridis(t: float) -> tuple[float, float, float]:
    t = max(0.0, min(1.0, float(t)))
    # Simple approximation of viridis without matplotlib
    stops = np.array(
        [
            [0.267004, 0.004874, 0.329415],
            [0.282623, 0.140926, 0.457517],
            [0.253935, 0.265254, 0.529983],
            [0.206756, 0.371758, 0.553117],
            [0.163625, 0.471133, 0.558148],
            [0.127568, 0.566949, 0.550556],
            [0.134692, 0.658636, 0.517649],
            [0.266941, 0.748751, 0.440573],
            [0.477504, 0.821444, 0.318195],
            [0.741388, 0.873449, 0.149561],
            [0.993248, 0.906157, 0.143936],
        ]
    )
    idx = t * (len(stops) - 1)
    lo = int(np.floor(idx))
    hi = min(lo + 1, len(stops) - 1)
    frac = idx - lo
    c = stops[lo] * (1 - frac) + stops[hi] * frac
    return tuple(c.tolist())


def _gripper_part_at(
    combined_mesh: trimesh.Trimesh, pose: np.ndarray
) -> trimesh.Trimesh:
    out = combined_mesh.copy()
    out.apply_transform(pose)
    return out


def _bbox_lineset(mesh: trimesh.Trimesh, color: tuple[float, float, float]) -> o3d.geometry.LineSet:
    bounds = mesh.bounds
    corners = np.array(
        [
            [bounds[0, 0], bounds[0, 1], bounds[0, 2]],
            [bounds[1, 0], bounds[0, 1], bounds[0, 2]],
            [bounds[1, 0], bounds[1, 1], bounds[0, 2]],
            [bounds[0, 0], bounds[1, 1], bounds[0, 2]],
            [bounds[0, 0], bounds[0, 1], bounds[1, 2]],
            [bounds[1, 0], bounds[0, 1], bounds[1, 2]],
            [bounds[1, 0], bounds[1, 1], bounds[1, 2]],
            [bounds[0, 0], bounds[1, 1], bounds[1, 2]],
        ]
    )
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    ls = o3d.geometry.LineSet(
        o3d.utility.Vector3dVector(corners),
        o3d.utility.Vector2iVector(edges),
    )
    ls.colors = o3d.utility.Vector3dVector([list(color)] * len(edges))
    return ls


def _tray_geometry(tray_mesh: trimesh.Trimesh) -> o3d.geometry.TriangleMesh:
    return _to_o3d(tray_mesh, _TRAY_COLOR)


def _accumulated_geometries(accumulated_parts: list[trimesh.Trimesh]) -> list:
    out = []
    for idx, mesh in enumerate(accumulated_parts):
        color = _ACCUMULATED_COLORS[idx % len(_ACCUMULATED_COLORS)]
        out.append(_to_o3d(mesh, color))
    return out


def _world_axes() -> o3d.geometry.TriangleMesh:
    return o3d.geometry.TriangleMesh.create_coordinate_frame(size=80.0, origin=[0, 0, 0])


def show_initial_state(
    tray_mesh: trimesh.Trimesh,
    accumulated_parts: list[trimesh.Trimesh],
    combined_mesh: trimesh.Trimesh,
    title: str,
    hover_height_mm: float = 200.0,
):
    """Visualise tray + accumulated parts + gripper-with-part hovering above tray centre."""
    hover_pose = np.eye(4)
    hover_pose[2, 3] = TRAY_Z + hover_height_mm
    hover_mesh = _gripper_part_at(combined_mesh, hover_pose)

    geos = [
        _tray_geometry(tray_mesh),
        *_accumulated_geometries(accumulated_parts),
        _to_o3d(hover_mesh, _INITIAL_PART_COLOR),
        _world_axes(),
    ]

    o3d.visualization.draw_geometries(geos, window_name=title)


def show_top_k(
    tray_mesh: trimesh.Trimesh,
    accumulated_parts: list[trimesh.Trimesh],
    combined_mesh: trimesh.Trimesh,
    part_only_mesh: trimesh.Trimesh,
    candidates: list,
    title: str,
):
    """Render the K placement candidates with top-1 opaque and 2..K as bbox ghosts.

    Ghost colour is keyed on score via the viridis ramp.
    """
    if not candidates:
        return

    geos = [
        _tray_geometry(tray_mesh),
        *_accumulated_geometries(accumulated_parts),
        _world_axes(),
    ]

    top1 = candidates[0]
    pose1 = top1.gripper_world_pose()
    top1_combined = _gripper_part_at(combined_mesh, pose1)
    top1_part = _gripper_part_at(part_only_mesh, pose1)
    geos.append(_to_o3d(top1_part, _TOP1_PART_COLOR))
    geos.append(_to_o3d(top1_combined, _TOP1_GRIPPER_COLOR))

    if len(candidates) > 1:
        scores = np.array([c.score for c in candidates], dtype=np.float64)
        s_min, s_max = float(scores.min()), float(scores.max())
        for rank, cand in enumerate(candidates[1:], start=1):
            t = 0.0 if s_max == s_min else (cand.score - s_min) / (s_max - s_min)
            color = _viridis(t)
            pose = cand.gripper_world_pose()
            ghost_combined = _gripper_part_at(combined_mesh, pose)
            geos.append(_bbox_lineset(ghost_combined, color))

    o3d.visualization.draw_geometries(geos, window_name=title)


def show_final_summary(
    tray_mesh: trimesh.Trimesh,
    accumulated_parts: list[trimesh.Trimesh],
    title: str = "Final accumulated tray",
):
    geos = [
        _tray_geometry(tray_mesh),
        *_accumulated_geometries(accumulated_parts),
        _world_axes(),
    ]
    o3d.visualization.draw_geometries(geos, window_name=title)
