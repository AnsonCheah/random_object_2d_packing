"""CPU/GPU backend equivalence test for the min-plus erosion."""
from __future__ import annotations

import numpy as np
import pytest

from placement.backends.cpu import CpuBackend


def _toy_heightmaps(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    H_tray = rng.uniform(0, 5, size=(40, 50)).astype(np.float32)
    n_orient = 3
    H_obj = rng.uniform(0, 10, size=(n_orient, 12, 14)).astype(np.float32)
    valid = rng.random(H_obj.shape) > 0.3
    H_obj[~valid] = 0.0
    return H_tray, H_obj, valid


def test_cpu_runs():
    rng = np.random.default_rng(0)
    H_tray, H_obj, valid = _toy_heightmaps(rng)
    cpu = CpuBackend()
    Z = cpu.tightest_z(H_tray, H_obj, valid)
    assert Z.shape == (3, 40 - 12 + 1, 50 - 14 + 1)
    assert np.all(np.isfinite(Z) | (Z == -np.inf))


def test_cpu_against_naive():
    rng = np.random.default_rng(1)
    H_tray, H_obj, valid = _toy_heightmaps(rng)
    cpu = CpuBackend()
    Z = cpu.tightest_z(H_tray, H_obj, valid)

    naive = np.full(Z.shape, -np.inf, dtype=np.float32)
    n_orient, h_o, w_o = H_obj.shape
    h_t, w_t = H_tray.shape
    for k in range(n_orient):
        if not valid[k].any():
            continue
        obj_min = float(H_obj[k][valid[k]].min())
        for x in range(h_t - h_o + 1):
            for y in range(w_t - w_o + 1):
                vals = []
                for i in range(h_o):
                    for j in range(w_o):
                        if valid[k, i, j]:
                            vals.append(H_tray[x + i, y + j] - (H_obj[k, i, j] - obj_min))
                if vals:
                    naive[k, x, y] = max(vals)

    assert np.allclose(Z, naive, atol=1e-4, equal_nan=True)


def test_gpu_matches_cpu():
    try:
        import torch
    except ImportError:
        pytest.skip("torch not installed")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    from placement.backends.gpu import GpuBackend

    rng = np.random.default_rng(2)
    H_tray, H_obj, valid = _toy_heightmaps(rng)

    cpu = CpuBackend()
    gpu = GpuBackend()
    Z_cpu = cpu.tightest_z(H_tray, H_obj, valid)
    Z_gpu = gpu.tightest_z(H_tray, H_obj, valid)

    assert np.allclose(Z_cpu, Z_gpu, atol=1e-3, equal_nan=True)
