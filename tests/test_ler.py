"""Tests for the Largest Empty Rectangle implementation."""
from __future__ import annotations

import numpy as np

from placement.scoring.ler import Rectangle, largest_empty_rectangle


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
