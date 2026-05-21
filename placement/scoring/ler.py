"""Scoring: Largest Empty Rectangle on the post-placement free-space mask."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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
    H_tray: np.ndarray, floor_z: float = 0.0, tolerance_mm: float = 2.0
) -> np.ndarray:
    """Cells where the tray heightmap is within `tolerance_mm` of the floor."""
    return np.abs(H_tray - floor_z) <= tolerance_mm


def score_placement(
    H_tray_after: np.ndarray,
    floor_z: float = 0.0,
    tolerance_mm: float = 2.0,
    longest_expected_part_cells: int = 80,
) -> tuple[float, Rectangle]:
    """Score the post-placement tray. Higher is better.

    Score = LER_longest_dim * LER_area, with a saturation around the longest
    expected part dimension so further headroom isn't double-counted.
    """
    mask = free_space_mask(H_tray_after, floor_z=floor_z, tolerance_mm=tolerance_mm)
    rect = largest_empty_rectangle(mask)
    longest = min(rect.longest_dim, longest_expected_part_cells * 2)
    score = float(longest) * float(rect.area)
    return score, rect
