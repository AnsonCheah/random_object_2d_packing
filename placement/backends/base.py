"""Backend protocol and selector for the min-plus erosion."""
from __future__ import annotations

import warnings
from typing import Protocol

import numpy as np


class PlacementBackend(Protocol):
    name: str

    def tightest_z(
        self,
        H_tray: np.ndarray,
        H_obj_stack: np.ndarray,
        valid_stack: np.ndarray,
        stride: int = 1,
    ) -> np.ndarray:
        """Return Z[n_orient, out_x, out_y] of tightest feasible placement heights."""
        ...


def select_backend(mode: str, prefer_gpu: bool) -> "PlacementBackend":
    """Return the appropriate backend for `mode`.

    Mode A / B use CPU. Mode C tries GPU first when prefer_gpu is True, falling back
    to CPU with a warning if CUDA isn't available.
    """
    if mode == "C" and prefer_gpu:
        try:
            import torch

            if torch.cuda.is_available():
                from placement.backends.gpu import GpuBackend

                return GpuBackend()
        except ImportError:
            pass
        warnings.warn(
            "CUDA unavailable - falling back to CPU for Mode C; expect slow runtime.",
            RuntimeWarning,
        )
    from placement.backends.cpu import CpuBackend

    return CpuBackend()
