"""Scoring: Largest Empty Rectangle on the post-placement free-space mask."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter

# Metric used to turn a largest-empty-rectangle into a scalar reservation score.
#   "reserve_min": min(shortest_dim, L) * area  -- rewards a large, balanced free
#                  rectangle. The *shorter* side is the binding constraint for
#                  fitting an unknown next part, so this is the default.
#   "longest_area": min(longest_dim, 2L) * area -- the original v1 metric, kept for
#                   A/B comparison. Biases toward long thin strips.
DEFAULT_METRIC = "reserve_min"


@dataclass
class Rectangle:
    row: int
    col: int
    height: int
    width: int

    @property
    def area(self) -> int:
        return int(self.height) * int(self.width)

    @property
    def longest_dim(self) -> int:
        return int(max(self.height, self.width))

    @property
    def shortest_dim(self) -> int:
        return int(min(self.height, self.width))

    @property
    def aspect(self) -> float:
        """Longest / shortest. 1.0 is a square; large means a thin strip."""
        short = self.shortest_dim
        return float(self.longest_dim) / float(short) if short > 0 else 0.0


@dataclass
class ScoredPlacement:
    """Result of scoring one post-placement tray heightmap."""

    score: float
    rect: Rectangle
    total_free_cells: int

    @property
    def compactness(self) -> float:
        """Fraction of all free cells contained in the largest empty rectangle.

        1.0 means the free space is one clean rectangle; low means it is
        fragmented into pieces the largest rectangle cannot capture.
        """
        return float(self.rect.area) / float(self.total_free_cells) if self.total_free_cells else 0.0


def _largest_in_row(heights: np.ndarray) -> tuple[int, int, int, int]:
    """Largest rectangle in a histogram. Returns (col_start, height, width, area)."""
    stack: list[tuple[int, int]] = []
    best = (0, 0, 0, 0)
    n = len(heights)
    for c in range(n):
        h = int(heights[c])
        start = c
        while stack and stack[-1][1] > h:
            col_start, top_h = stack.pop()
            width = c - col_start
            area = top_h * width
            if area > best[3]:
                best = (col_start, top_h, width, area)
            start = col_start
        if h > 0:
            stack.append((start, h))
    while stack:
        col_start, top_h = stack.pop()
        width = n - col_start
        area = top_h * width
        if area > best[3]:
            best = (col_start, top_h, width, area)
    return best


def largest_empty_rectangle(mask: np.ndarray) -> Rectangle:
    """Find the largest all-True rectangle in `mask` via the histogram-stack method."""
    if mask.size == 0 or not mask.any():
        return Rectangle(0, 0, 0, 0)

    nrows, ncols = mask.shape
    heights = np.zeros(ncols, dtype=np.int32)
    best = Rectangle(0, 0, 0, 0)

    for r in range(nrows):
        heights = np.where(mask[r], heights + 1, 0)
        col_start, h, w, area = _largest_in_row(heights)
        if area > best.area:
            best = Rectangle(row=r - h + 1, col=col_start, height=h, width=w)

    return best


def free_space_mask(
    H_tray: np.ndarray,
    floor_z: float = 0.0,
    tolerance_mm: float = 2.0,
    clearance_cells: int = 0,
) -> np.ndarray:
    """Cells where a next part could rest: floor-level and clear of existing parts.

    A cell is free if it is within `tolerance_mm` of the floor AND at least
    `clearance_cells` away from any raised (occupied) cell. The clearance erosion makes
    the reserved space match the placement constraint, so the largest free rectangle is
    actually usable by the next part (and never overlaps a just-placed one).
    """
    floor = np.abs(H_tray - floor_z) <= tolerance_mm
    if clearance_cells > 0:
        occupied = maximum_filter(
            (~floor).astype(np.uint8), size=2 * clearance_cells + 1, mode="constant", cval=0
        )
        return floor & (occupied == 0)
    return floor


def rect_to_world_bounds(
    rect: Rectangle, resolution: float, tray_x: float, tray_y: float
) -> tuple[float, float, float, float]:
    """Convert a cell-space rectangle in the tray heightmap frame to world XY bounds.

    The tray heightmap's axis 0 maps to world X and axis 1 to world Y, with cell
    (i, j) spanning x in [-tray_x/2 + i*res, -tray_x/2 + (i+1)*res] (same for Y).

    Returns (x0, x1, y0, y1) in mm.
    """
    x0 = -tray_x / 2.0 + rect.row * resolution
    x1 = -tray_x / 2.0 + (rect.row + rect.height) * resolution
    y0 = -tray_y / 2.0 + rect.col * resolution
    y1 = -tray_y / 2.0 + (rect.col + rect.width) * resolution
    return x0, x1, y0, y1


def rect_score(rect: Rectangle, metric: str, longest_expected_part_cells: int) -> float:
    """Scalar reservation score for a free rectangle. Higher is better.

    See DEFAULT_METRIC for the meaning of each metric.
    """
    if metric == "reserve_min":
        short = min(rect.shortest_dim, longest_expected_part_cells)
        return float(short) * float(rect.area)
    if metric == "longest_area":
        longest = min(rect.longest_dim, longest_expected_part_cells * 2)
        return float(longest) * float(rect.area)
    raise ValueError(f"unknown scoring metric {metric!r}")


def score_placement(
    H_tray_after: np.ndarray,
    floor_z: float = 0.0,
    tolerance_mm: float = 2.0,
    longest_expected_part_cells: int = 160,
    metric: str = DEFAULT_METRIC,
    clearance_cells: int = 0,
) -> ScoredPlacement:
    """Score the post-placement tray. Higher is better.

    Computes the (clearance-aware) free-space mask, its largest empty rectangle, and a
    scalar score via `metric` (see DEFAULT_METRIC). Returns the rectangle and free-cell
    count too so callers can visualise and log the reservation.
    """
    mask = free_space_mask(
        H_tray_after, floor_z=floor_z, tolerance_mm=tolerance_mm, clearance_cells=clearance_cells
    )
    rect = largest_empty_rectangle(mask)
    total_free = int(mask.sum())
    score = rect_score(rect, metric, longest_expected_part_cells)
    return ScoredPlacement(score=float(score), rect=rect, total_free_cells=total_free)
