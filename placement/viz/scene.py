"""Open3D-based visualisation of placement scenes."""
from __future__ import annotations

import numpy as np
import open3d as o3d
import trimesh
from shapely.geometry import Polygon
from shapely.ops import unary_union

from placement.geometry.gripper import make_gripper_mesh
from placement.geometry.tray import TRAY_X, TRAY_Y, TRAY_Z
from placement.heightmap.render import HEIGHTMAP_RES_MM
from placement.scoring.ler import Rectangle, rect_to_world_bounds

_TRAY_COLOR = (0.65, 0.65, 0.68)
_INITIAL_PART_COLOR = (0.95, 0.55, 0.20)
_TOP1_PART_COLOR = (0.20, 0.85, 0.35)
_FOOTPRINT_COLOR = (0.05, 0.35, 0.12)  # part's floor-projected footprint (coplanar with LER)
_AABB_COLOR = (0.95, 0.75, 0.10)  # axis-aligned bounding box of the grasped part
_TOP1_GRIPPER_COLOR = (0.30, 0.55, 0.85)
_LER_COLOR = (0.90, 0.20, 0.25)  # largest empty rectangle slab + outline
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


def _gripper_part_at(
    combined_mesh: trimesh.Trimesh, pose: np.ndarray
) -> trimesh.Trimesh:
    out = combined_mesh.copy()
    out.apply_transform(pose)
    return out


def footprint_polygon(mesh: trimesh.Trimesh):
    """Shapely polygon of the mesh's top-down (XY) footprint (union of projected faces)."""
    tris = mesh.triangles[:, :, :2]
    polys = [Polygon(t) for t in tris]
    polys = [p for p in polys if p.is_valid and p.area > 1e-6]
    if not polys:
        return None
    return unary_union(polys)


def _footprint_outline(
    mesh: trimesh.Trimesh, color: tuple[float, float, float], z: float = 0.8
) -> list:
    """Outline of the mesh's top-down (XY) footprint, drawn on the floor.

    Drawing the part's true footprint coplanar with the reserved rectangle lets the
    viewer compare them on the floor plane, free of the perspective parallax that makes
    a tall part appear to overlap a flat floor rectangle behind it.
    """
    poly = footprint_polygon(mesh)
    if poly is None or poly.is_empty:
        return []
    geoms = list(poly.geoms) if poly.geom_type == "MultiPolygon" else [poly]
    pts: list[list[float]] = []
    segs: list[list[int]] = []
    for g in geoms:
        for ring in [g.exterior, *g.interiors]:
            coords = np.asarray(ring.coords)
            base = len(pts)
            pts.extend([float(cx), float(cy), z] for cx, cy in coords)
            segs.extend([base + i, base + i + 1] for i in range(len(coords) - 1))
    if not segs:
        return []
    ls = o3d.geometry.LineSet(
        o3d.utility.Vector3dVector(np.array(pts)), o3d.utility.Vector2iVector(np.array(segs))
    )
    ls.colors = o3d.utility.Vector3dVector([list(color)] * len(segs))
    return [ls]


def _aabb_wireframe(
    mesh: trimesh.Trimesh, color: tuple[float, float, float]
) -> o3d.geometry.LineSet:
    """Axis-aligned bounding box of the mesh as a 12-edge wireframe."""
    lo, hi = mesh.bounds
    c = np.array(
        [
            [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]],
        ]
    )
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    ls = o3d.geometry.LineSet(
        o3d.utility.Vector3dVector(c), o3d.utility.Vector2iVector(edges)
    )
    ls.colors = o3d.utility.Vector3dVector([list(color)] * len(edges))
    return ls


def _extruded_rect(
    rect: Rectangle, color: tuple[float, float, float], height: float
) -> list:
    """The reserved rectangle extruded into a 3-D box (floor to `height`) as a wireframe.

    Lets the viewer check directly whether the placed part pokes into the reserved
    volume in 3-D, instead of comparing a flat floor rectangle against a raised part.
    """
    if rect is None or rect.area <= 0:
        return []
    x0, x1, y0, y1 = rect_to_world_bounds(rect, HEIGHTMAP_RES_MM, TRAY_X, TRAY_Y)
    box = trimesh.creation.box(extents=[x1 - x0, y1 - y0, height])
    box.apply_translation([(x0 + x1) / 2, (y0 + y1) / 2, height / 2])
    return [_aabb_wireframe(box, color)]


def _mesh_wireframe(
    mesh: trimesh.Trimesh, color: tuple[float, float, float]
) -> o3d.geometry.LineSet:
    """Edge wireframe of the *actual* (possibly rotated) mesh.

    Unlike an axis-aligned bounding box, this traces the true oriented geometry, so a
    yawed gripper does not appear oversized or falsely overlapping nearby parts.
    """
    ls = o3d.geometry.LineSet.create_from_triangle_mesh(_to_o3d(mesh, color))
    ls.colors = o3d.utility.Vector3dVector([list(color)] * len(ls.lines))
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


def _ler_overlay(
    rect: Rectangle,
    color: tuple[float, float, float] = _LER_COLOR,
    slab_h: float = 2.0,
) -> list:
    """Geometries marking the largest empty rectangle on the tray floor.

    A thin coloured slab fills the rectangle and a brighter outline traces its edge,
    so the reserved free region reads clearly from a top-down view.
    """
    if rect is None or rect.area <= 0:
        return []
    x0, x1, y0, y1 = rect_to_world_bounds(rect, HEIGHTMAP_RES_MM, TRAY_X, TRAY_Y)
    slab = trimesh.creation.box(extents=[x1 - x0, y1 - y0, slab_h])
    slab.apply_translation([(x0 + x1) / 2.0, (y0 + y1) / 2.0, slab_h / 2.0])

    z = slab_h + 0.5
    corners = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    outline = o3d.geometry.LineSet(
        o3d.utility.Vector3dVector(corners),
        o3d.utility.Vector2iVector(edges),
    )
    outline.colors = o3d.utility.Vector3dVector([list(color)] * len(edges))
    return [_to_o3d(slab, color), outline]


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


def show_candidate(
    tray_mesh: trimesh.Trimesh,
    accumulated_parts: list[trimesh.Trimesh],
    part_only_mesh: trimesh.Trimesh,
    candidate,
    title: str,
):
    """Render a single placement candidate plus the empty rectangle it would reserve.

    The placed part is opaque green with its floor-projected footprint outline (coplanar
    with the reserved rectangle, so the two can be compared without perspective
    parallax); the part's axis-aligned bounding box is drawn in yellow; the gripper is a
    true oriented wireframe; the largest empty rectangle is shown both as a red floor
    slab and extruded into a 3-D box for unambiguous interference checking.
    """
    pose = candidate.gripper_world_pose()
    placed_part = _gripper_part_at(part_only_mesh, pose)
    gripper = make_gripper_mesh()
    gripper.apply_transform(pose)
    rect_height = max(float(placed_part.bounds[1, 2]), 60.0)

    geos = [
        _tray_geometry(tray_mesh),
        *_accumulated_geometries(accumulated_parts),
        *_ler_overlay(candidate.rect),
        *_extruded_rect(candidate.rect, _LER_COLOR, rect_height),
        *_footprint_outline(placed_part, _FOOTPRINT_COLOR),
        _to_o3d(placed_part, _TOP1_PART_COLOR),
        _aabb_wireframe(placed_part, _AABB_COLOR),
        _mesh_wireframe(gripper, _TOP1_GRIPPER_COLOR),
        _world_axes(),
    ]
    o3d.visualization.draw_geometries(geos, window_name=title)


def show_final_summary(
    tray_mesh: trimesh.Trimesh,
    accumulated_parts: list[trimesh.Trimesh],
    title: str = "Final accumulated tray",
    rect: Rectangle | None = None,
):
    geos = [
        _tray_geometry(tray_mesh),
        *_accumulated_geometries(accumulated_parts),
        *_ler_overlay(rect),
        _world_axes(),
    ]
    o3d.visualization.draw_geometries(geos, window_name=title)
