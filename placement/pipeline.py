"""Placement pipeline: orchestrate mode dispatch, orientations, scoring."""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import trimesh
from scipy.ndimage import maximum_filter

from placement.backends.base import select_backend
from placement.geometry.tray import TRAY_X, TRAY_Y
from placement.heightmap.ops import (
    compute_tightest_z_per_orientation,
    rotate_heightmap,
    stack_orientations,
)
from placement.heightmap.render import (
    HEIGHTMAP_RES_MM,
    object_bottom_heightmap,
    tray_heightmap,
)
from placement.scoring.ler import DEFAULT_METRIC, Rectangle, score_placement


class PlacementMode(Enum):
    A = "A"  # yaw-only, gripper-Z = tray-Z
    B = "B"  # rest-axis correction, then yaw
    C = "C"  # full pitch/roll grid + yaw


@dataclass
class Candidate:
    x_mm: float
    y_mm: float
    z_mm: float
    yaw_rad: float
    pitch_rad: float = 0.0
    roll_rad: float = 0.0
    score: float = 0.0
    base_idx: int = 0
    base_R: np.ndarray = field(default_factory=lambda: np.eye(3))
    rect: Rectangle | None = None  # largest empty rectangle remaining after this placement
    total_free_cells: int = 0
    compactness: float = 0.0  # rect.area / total_free_cells

    def gripper_world_pose(self) -> np.ndarray:
        """Return T_gripper_in_world (4x4) for this candidate."""
        R_yaw = trimesh.transformations.rotation_matrix(self.yaw_rad, [0, 0, 1])[:3, :3]
        R = R_yaw @ self.base_R
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [self.x_mm, self.y_mm, self.z_mm]
        return T


@dataclass
class _OrientationData:
    base_idx: int
    base_R: np.ndarray
    pitch_rad: float
    roll_rad: float
    H_combined: np.ndarray
    valid_combined: np.ndarray
    H_part_top_rel: np.ndarray  # part top Z, relative to combined bottom min
    valid_part: np.ndarray
    combined_bottom_min: float  # min Z of the combined body in its local frame


def _rotation_matrix_from_euler(pitch_rad: float, roll_rad: float) -> np.ndarray:
    """Apply roll around X, then pitch around Y. 4x4."""
    Rx = trimesh.transformations.rotation_matrix(roll_rad, [1, 0, 0])
    Ry = trimesh.transformations.rotation_matrix(pitch_rad, [0, 1, 0])
    return Ry @ Rx


def _mode_b_correction(part_mesh: trimesh.Trimesh, T_part_in_gripper: np.ndarray) -> np.ndarray:
    """4x4 rotation to apply to the combined body to put the part in its most-stable rest pose."""
    try:
        stable, probs = trimesh.poses.compute_stable_poses(part_mesh, n_samples=8)
    except Exception:
        return np.eye(4)
    if len(stable) == 0:
        return np.eye(4)
    best = int(np.argmax(probs))
    T_rest = stable[best]
    R_rest = T_rest[:3, :3]
    R_grasp = T_part_in_gripper[:3, :3]
    R_correct = R_rest @ np.linalg.inv(R_grasp)
    T = np.eye(4)
    T[:3, :3] = R_correct
    return T


def _tilt_grid(n_steps: int, range_deg: float) -> list[tuple[float, float]]:
    if n_steps <= 1:
        return [(0.0, 0.0)]
    angles = np.deg2rad(np.linspace(-range_deg, range_deg, n_steps))
    return [(float(p), float(r)) for p in angles for r in angles]


def _render_orientation_data(
    combined_mesh: trimesh.Trimesh,
    part_mesh: trimesh.Trimesh,
    T_part_in_gripper: np.ndarray,
    base_T: np.ndarray,
    pitch_rad: float,
    roll_rad: float,
    base_idx: int,
) -> _OrientationData:
    combined = combined_mesh.copy()
    combined.apply_transform(base_T)
    H_c, V_c, _ = object_bottom_heightmap(combined)

    part_in_world = part_mesh.copy()
    part_in_world.apply_transform(T_part_in_gripper)
    part_in_world.apply_transform(base_T)
    H_p_top, V_p, _ = _object_top_heightmap(part_in_world)

    bottom_min = float(H_c[V_c].min()) if V_c.any() else 0.0
    H_part_top_rel = np.where(V_p, H_p_top - bottom_min, 0.0).astype(np.float32)

    H_c_local = np.where(V_c, H_c - bottom_min, 0.0).astype(np.float32)

    nx_target = max(H_c_local.shape[0], H_part_top_rel.shape[0])
    ny_target = max(H_c_local.shape[1], H_part_top_rel.shape[1])
    H_c_local, V_c = _pad_to(H_c_local, V_c, (nx_target, ny_target))
    H_part_top_rel, V_p = _pad_to(H_part_top_rel, V_p, (nx_target, ny_target))

    return _OrientationData(
        base_idx=base_idx,
        base_R=base_T[:3, :3].copy(),
        pitch_rad=pitch_rad,
        roll_rad=roll_rad,
        H_combined=H_c_local,
        valid_combined=V_c,
        H_part_top_rel=H_part_top_rel,
        valid_part=V_p,
        combined_bottom_min=bottom_min,
    )


def _object_top_heightmap(mesh: trimesh.Trimesh):
    """Top-down silhouette centred on local origin: max Z at each cell."""
    from placement.heightmap.render import (
        HEIGHTMAP_RES_MM,
        _build_raycasting_scene,
        _cast_axial_rays,
    )

    margin = 4.0
    bounds = mesh.bounds
    half_x = max(abs(bounds[0, 0]), abs(bounds[1, 0])) + margin
    half_y = max(abs(bounds[0, 1]), abs(bounds[1, 1])) + margin
    nx = 2 * int(np.ceil(half_x / HEIGHTMAP_RES_MM))
    ny = 2 * int(np.ceil(half_y / HEIGHTMAP_RES_MM))
    xs = (np.arange(nx) - nx / 2 + 0.5) * HEIGHTMAP_RES_MM
    ys = (np.arange(ny) - ny / 2 + 0.5) * HEIGHTMAP_RES_MM
    z_start = float(bounds[1, 2]) + 100.0
    scene = _build_raycasting_scene(mesh)
    t_hit = _cast_axial_rays(scene, xs, ys, z_start=z_start, direction_z=-1.0)
    valid = np.isfinite(t_hit)
    H = np.zeros_like(t_hit, dtype=np.float32)
    H[valid] = z_start - t_hit[valid]
    return H, valid, (float(xs[0]), float(ys[0]))


def _pad_to(H: np.ndarray, V: np.ndarray, target: tuple[int, int]):
    tx, ty = target
    nx, ny = H.shape
    out_H = np.zeros((tx, ty), dtype=H.dtype)
    out_V = np.zeros((tx, ty), dtype=bool)
    ox = (tx - nx) // 2
    oy = (ty - ny) // 2
    out_H[ox : ox + nx, oy : oy + ny] = H
    out_V[ox : ox + nx, oy : oy + ny] = V
    return out_H, out_V


def _world_xy_for_cell(
    x_cell: int,
    y_cell: int,
    h_o: int,
    w_o: int,
    resolution: float,
) -> tuple[float, float]:
    """Convert top-left placement cell index to world XY of the object's footprint centre."""
    x_centre_idx = x_cell + h_o / 2.0
    y_centre_idx = y_cell + w_o / 2.0
    x_mm = -TRAY_X / 2.0 + x_centre_idx * resolution
    y_mm = -TRAY_Y / 2.0 + y_centre_idx * resolution
    return x_mm, y_mm


@dataclass
class PipelineConfig:
    yaw_steps: int = 36
    mode_c_tilt_steps: int = 3
    mode_c_tilt_range_deg: float = 15.0
    pre_filter_n: int = 256
    top_k: int = 10
    prefer_gpu: bool = True
    # Single-layer constraint: a placement is feasible only if the gripper+part body
    # can descend until the part rests on the tray floor (tightest rest height ~0).
    # Z is the rest height of the whole body, so this also guarantees a collision-free
    # vertical approach past already-placed parts. Raise it to permit stacking.
    max_rest_z_mm: float = 10.0
    # Minimum clearance (mm) the placed body must keep from already-placed parts.
    # Enforced by dilating the obstacle heightmap before the feasibility erosion, so
    # candidates are never generated flush against (or overhanging) existing parts.
    clearance_mm: float = 15.0
    # Longest single-axis part dimension expected, in heightmap cells (~2 mm/cell).
    # Used to saturate the reservation score: once a free rectangle's relevant side
    # reaches this, any part fits along it, so further headroom is not rewarded.
    # The procedural pool tops out at ~318 mm (capsule) ~= 160 cells.
    longest_expected_part_cells: int = 160
    stride: int = 1
    score_metric: str = DEFAULT_METRIC
    # Pre-filter diversity: spread scored candidates across the tray + orientations
    # instead of taking the globally lowest-Z cells (which tie and cluster in a corner).
    diversify_prefilter: bool = True
    prefilter_yaw_buckets: int = 3
    # Final non-maximum suppression so the returned top-K are distinct poses, not
    # near-duplicates shifted by one cell.
    apply_nms: bool = True
    nms_xy_sep_mm: float = 45.0
    nms_yaw_sep_deg: float = 25.0


class PlacementPipeline:
    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        # Populated each compute_candidates() call for offline diagnosis.
        self.last_diagnostics: dict = {}

    @staticmethod
    def _diverse_prefilter(
        indices: np.ndarray,
        z_values: np.ndarray,
        yaw_per_orient: np.ndarray,
        target: int,
        yaw_buckets: int,
        out_shape: tuple[int, int],
    ) -> np.ndarray:
        """Select ~`target` feasible cells spread over the tray and orientations.

        Returns row indices into `indices`. For each (spatial bucket, yaw bucket) we
        keep the single lowest-Z cell, so the scored set covers the whole tray and a
        range of orientations rather than collapsing onto one corner of one yaw.
        """
        out_h, out_w = out_shape
        yb_n = max(1, yaw_buckets)
        spatial_target = max(1, target // yb_n)
        ar = out_w / max(1, out_h)
        nbx = max(1, int(round(np.sqrt(spatial_target / max(ar, 1e-6)))))
        nby = max(1, int(np.ceil(spatial_target / nbx)))

        xo = indices[:, 1]
        yo = indices[:, 2]
        bx = np.minimum((xo * nbx) // max(out_h, 1), nbx - 1)
        by = np.minimum((yo * nby) // max(out_w, 1), nby - 1)
        yaw = yaw_per_orient[indices[:, 0]] % np.pi  # footprint is 180-deg symmetric
        yb = np.minimum((yaw * yb_n / np.pi).astype(int), yb_n - 1)
        bucket = (bx.astype(np.int64) * nby + by) * yb_n + yb

        order = np.lexsort((z_values, bucket))  # group by bucket, lowest Z first
        b_sorted = bucket[order]
        first = np.ones(len(b_sorted), dtype=bool)
        first[1:] = b_sorted[1:] != b_sorted[:-1]
        sel = order[first]
        if len(sel) > target:
            sel = sel[np.argsort(z_values[sel])[:target]]
        return sel

    @staticmethod
    def _sort_key(c: Candidate) -> tuple[float, float, float]:
        """Rank by reservation score, then least fragmentation, then tightest height.

        Many placements tie on score (e.g. sliding a part along the same wall leaves the
        same largest rectangle), so the secondary keys make the choice favour compact,
        low placements rather than an arbitrary tied cell.
        """
        return (-c.score, -c.compactness, c.z_mm)

    @staticmethod
    def _nms(
        candidates: list[Candidate], k: int, xy_sep_mm: float, yaw_sep_deg: float
    ) -> list[Candidate]:
        """Greedy NMS: keep high-score poses, drop near-duplicates (close in XY *and* yaw)."""
        kept: list[Candidate] = []
        for c in sorted(candidates, key=PlacementPipeline._sort_key):
            if len(kept) >= k:
                break
            duplicate = False
            for s in kept:
                dxy = float(np.hypot(c.x_mm - s.x_mm, c.y_mm - s.y_mm))
                dyaw = abs((np.rad2deg(c.yaw_rad - s.yaw_rad) + 90.0) % 180.0 - 90.0)
                if dxy < xy_sep_mm and dyaw < yaw_sep_deg:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(c)
        return kept

    def compute_candidates(
        self,
        tray_mesh: trimesh.Trimesh,
        part_mesh: trimesh.Trimesh,
        combined_mesh: trimesh.Trimesh,
        T_part_in_gripper: np.ndarray,
        mode: PlacementMode,
    ) -> tuple[list[Candidate], dict]:
        cfg = self.config
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        H_tray = tray_heightmap(tray_mesh, TRAY_X, TRAY_Y)
        timings["tray_heightmap"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        base_transforms: list[tuple[np.ndarray, float, float]] = []
        if mode is PlacementMode.A:
            base_transforms.append((np.eye(4), 0.0, 0.0))
        elif mode is PlacementMode.B:
            base_transforms.append((_mode_b_correction(part_mesh, T_part_in_gripper), 0.0, 0.0))
        elif mode is PlacementMode.C:
            for pitch, roll in _tilt_grid(cfg.mode_c_tilt_steps, cfg.mode_c_tilt_range_deg):
                base_transforms.append((_rotation_matrix_from_euler(pitch, roll), pitch, roll))

        base_data: list[_OrientationData] = []
        for idx, (T_base, pitch_rad, roll_rad) in enumerate(base_transforms):
            data = _render_orientation_data(
                combined_mesh,
                part_mesh,
                T_part_in_gripper,
                T_base,
                pitch_rad,
                roll_rad,
                idx,
            )
            base_data.append(data)
        timings["base_orientations"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        all_heightmaps: list[tuple[np.ndarray, np.ndarray]] = []
        all_part_top: list[tuple[np.ndarray, np.ndarray]] = []
        orient_meta: list[tuple[int, float]] = []
        yaw_angles = np.deg2rad(np.arange(0, 360, 360 / cfg.yaw_steps))
        for data in base_data:
            for yaw in yaw_angles:
                yaw_deg = float(np.rad2deg(yaw))
                H_c, V_c = rotate_heightmap(data.H_combined, data.valid_combined, yaw_deg)
                H_p, V_p = rotate_heightmap(data.H_part_top_rel, data.valid_part, yaw_deg)
                nx_target = max(H_c.shape[0], H_p.shape[0])
                ny_target = max(H_c.shape[1], H_p.shape[1])
                H_c, V_c = _pad_to(H_c, V_c, (nx_target, ny_target))
                H_p, V_p = _pad_to(H_p, V_p, (nx_target, ny_target))
                all_heightmaps.append((H_c, V_c))
                all_part_top.append((H_p, V_p))
                orient_meta.append((data.base_idx, float(yaw)))
        H_combined_stack, V_combined_stack = stack_orientations(all_heightmaps)
        H_part_top_stack, V_part_stack = stack_orientations(all_part_top)
        timings["yaw_rotations"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        # Dilate obstacles horizontally so the body must keep `clearance_mm` from any
        # placed part. The real heightmap is still used for scoring (below).
        clearance_cells = int(round(cfg.clearance_mm / HEIGHTMAP_RES_MM))
        H_obstacle = (
            maximum_filter(H_tray, size=2 * clearance_cells + 1, mode="nearest")
            if clearance_cells > 0
            else H_tray
        )
        backend = select_backend(mode.value, prefer_gpu=cfg.prefer_gpu)
        Z = compute_tightest_z_per_orientation(
            H_obstacle, H_combined_stack, V_combined_stack, backend, stride=cfg.stride
        )
        timings[f"min_plus_erosion_{backend.name}"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        feasible_mask = np.isfinite(Z) & (Z <= cfg.max_rest_z_mm)  # floor-resting only: no stacking
        indices = np.argwhere(feasible_mask)
        z_values = Z[feasible_mask].astype(np.float64)
        if len(indices) == 0:
            self.last_diagnostics = {"n_feasible": 0}
            return [], timings

        yaw_per_orient = np.array([m[1] for m in orient_meta], dtype=np.float64)
        z_min = float(z_values.min())
        z_tie_frac = float(np.mean(z_values <= z_min + 1.0))  # within 1 mm of the tightest
        out_shape = (Z.shape[1], Z.shape[2])

        if cfg.diversify_prefilter:
            sel = self._diverse_prefilter(
                indices, z_values, yaw_per_orient, cfg.pre_filter_n,
                cfg.prefilter_yaw_buckets, out_shape,
            )
        else:
            sel = np.argsort(z_values, kind="stable")[: cfg.pre_filter_n]
        sel_indices = indices[sel]
        sel_z = z_values[sel]
        timings["pre_filter"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        candidates: list[Candidate] = []
        for (k, x_idx, y_idx), Z_place in zip(sel_indices, sel_z, strict=False):
            base_idx, yaw = orient_meta[k]
            base_R = base_data[base_idx].base_R
            base_min = base_data[base_idx].combined_bottom_min

            part_top_rel = H_part_top_stack[k]
            part_valid = V_part_stack[k]
            x_real = x_idx * cfg.stride
            y_real = y_idx * cfg.stride
            h_o, w_o = part_top_rel.shape
            if x_real + h_o > H_tray.shape[0] or y_real + w_o > H_tray.shape[1]:
                continue

            H_after = H_tray.copy()
            target = H_after[x_real : x_real + h_o, y_real : y_real + w_o]
            H_after[x_real : x_real + h_o, y_real : y_real + w_o] = np.where(
                part_valid, np.maximum(target, Z_place + part_top_rel), target
            )
            scored = score_placement(
                H_after,
                longest_expected_part_cells=cfg.longest_expected_part_cells,
                metric=cfg.score_metric,
                clearance_cells=clearance_cells,
            )

            x_mm, y_mm = _world_xy_for_cell(x_real, y_real, h_o, w_o, HEIGHTMAP_RES_MM)
            z_world = float(Z_place - base_min)
            cand = Candidate(
                x_mm=float(x_mm),
                y_mm=float(y_mm),
                z_mm=z_world,
                yaw_rad=float(yaw),
                pitch_rad=base_data[base_idx].pitch_rad,
                roll_rad=base_data[base_idx].roll_rad,
                score=float(scored.score),
                base_idx=base_idx,
                base_R=base_R,
                rect=scored.rect,
                total_free_cells=scored.total_free_cells,
                compactness=scored.compactness,
            )
            candidates.append(cand)
        timings["scoring"] = time.perf_counter() - t0

        candidates.sort(key=self._sort_key)
        if cfg.apply_nms:
            returned = self._nms(
                candidates, cfg.top_k, cfg.nms_xy_sep_mm, cfg.nms_yaw_sep_deg
            )
        else:
            returned = candidates[: cfg.top_k]

        self.last_diagnostics = {
            "n_feasible": int(len(indices)),
            "z_min_mm": z_min,
            "z_tie_frac": z_tie_frac,
            "n_scored": len(candidates),
            "scored_x_mm": np.array([c.x_mm for c in candidates]),
            "scored_y_mm": np.array([c.y_mm for c in candidates]),
            "scored_yaw_deg": np.array([float(np.rad2deg(c.yaw_rad)) for c in candidates]),
            "scored_score": np.array([c.score for c in candidates]),
            "scored_area": np.array([c.rect.area if c.rect else 0 for c in candidates]),
            "scored_short": np.array([c.rect.shortest_dim if c.rect else 0 for c in candidates]),
            "scored_long": np.array([c.rect.longest_dim if c.rect else 0 for c in candidates]),
            "metric": cfg.score_metric,
            "n_returned": len(returned),
        }
        return returned, timings
