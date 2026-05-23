"""Tests for the Largest Empty Rectangle implementation."""
from __future__ import annotations

import numpy as np

from placement.scoring.ler import (
    Rectangle,
    largest_empty_rectangle,
    rect_score,
    rect_to_world_bounds,
    score_placement,
)


def test_empty_mask():
    mask = np.zeros((10, 10), dtype=bool)
    rect = largest_empty_rectangle(mask)
    assert rect.area == 0


def test_full_mask():
    mask = np.ones((10, 10), dtype=bool)
    rect = largest_empty_rectangle(mask)
    assert rect.area == 100
    assert rect.height == 10
    assert rect.width == 10


def test_rectangular_hole():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:8, 3:9] = True  # 6x6 rectangle
    rect = largest_empty_rectangle(mask)
    assert rect.area == 36
    assert rect.height == 6
    assert rect.width == 6


def test_l_shape_finds_larger_arm():
    mask = np.zeros((12, 12), dtype=bool)
    mask[0:10, 0:3] = True  # 10x3 arm
    mask[0:3, 0:10] = True  # 3x10 arm
    rect = largest_empty_rectangle(mask)
    assert rect.area == 30  # both arms are 10*3, so either is fine
    assert max(rect.height, rect.width) == 10


def test_fragmented_picks_largest_block():
    mask = np.zeros((20, 20), dtype=bool)
    mask[0:5, 0:5] = True
    mask[10:18, 10:19] = True  # 8x9 = 72
    mask[0:3, 15:20] = True
    rect = largest_empty_rectangle(mask)
    assert rect.area == 72


def test_score_invariants():
    mask = np.zeros((30, 40), dtype=bool)
    mask[5:25, 10:35] = True  # 20 x 25 = 500
    rect = largest_empty_rectangle(mask)
    assert rect.area == 500
    assert rect.longest_dim == 25
    assert rect.shortest_dim == 20
    assert rect.aspect == 25 / 20


def test_rect_to_world_bounds_full_tray():
    # Full-coverage rectangle maps to the tray's full inner extent.
    rect = Rectangle(row=0, col=0, height=380, width=295)
    x0, x1, y0, y1 = rect_to_world_bounds(rect, resolution=2.0, tray_x=760.0, tray_y=590.0)
    assert (x0, x1, y0, y1) == (-380.0, 380.0, -295.0, 295.0)


def test_rect_to_world_bounds_subrect():
    rect = Rectangle(row=10, col=20, height=5, width=7)
    x0, x1, y0, y1 = rect_to_world_bounds(rect, resolution=2.0, tray_x=760.0, tray_y=590.0)
    assert (x0, x1) == (-380.0 + 20.0, -380.0 + 30.0)
    assert (y0, y1) == (-295.0 + 40.0, -295.0 + 54.0)


def test_reserve_min_prefers_square_over_equal_area_strip():
    # Same area, different aspect. The reserve_min metric must rank the balanced
    # rectangle higher because its shorter side fits a wider range of next parts.
    square = Rectangle(0, 0, 80, 80)  # area 6400, short 80
    strip = Rectangle(0, 0, 20, 320)  # area 6400, short 20
    L = 1000  # large cap so saturation does not interfere
    assert rect_score(square, "reserve_min", L) > rect_score(strip, "reserve_min", L)


def test_longest_area_metric_has_thin_strip_bias():
    # Characterisation of the original v1 metric: it ranks the thin strip ABOVE the
    # square at equal area -- the bias this work replaces.
    square = Rectangle(0, 0, 80, 80)
    strip = Rectangle(0, 0, 20, 320)
    L = 1000
    assert rect_score(strip, "longest_area", L) > rect_score(square, "longest_area", L)


def test_reserve_min_rewards_more_area_at_equal_short_side():
    small = Rectangle(0, 0, 40, 100)  # short 40
    big = Rectangle(0, 0, 40, 200)  # short 40, double area
    L = 1000
    assert rect_score(big, "reserve_min", L) > rect_score(small, "reserve_min", L)


def test_score_placement_returns_rect_and_compactness():
    H = np.full((20, 20), 50.0, dtype=np.float32)  # all occupied
    H[2:12, 3:9] = 0.0  # one 10x6 free block at the floor
    scored = score_placement(H, floor_z=0.0, tolerance_mm=2.0, metric="reserve_min")
    assert scored.rect.area == 60
    assert scored.total_free_cells == 60
    assert scored.compactness == 1.0  # the free space is exactly one rectangle
