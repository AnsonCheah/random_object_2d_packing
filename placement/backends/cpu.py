"""CPU backend for the min-plus erosion using numpy vectorisation."""
from __future__ import annotations

import numpy as np


class CpuBackend:
    name = "cpu"

    def tightest_z(
        self,
        H_tray: np.ndarray,
        H_obj_stack: np.ndarray,
        valid_stack: np.ndarray,
        stride: int = 1,
    ) -> np.ndarray:
        n_orient, h_o, w_o = H_obj_stack.shape
        h_t, w_t = H_tray.shape
        out_h = h_t - h_o + 1
        out_w = w_t - w_o + 1

        if out_h <= 0 or out_w <= 0:
            return np.full((n_orient, max(out_h, 0), max(out_w, 0)), np.inf, dtype=np.float32)

        Z = np.full((n_orient, out_h, out_w), -np.inf, dtype=np.float32)

        for k in range(n_orient):
            H_obj = H_obj_stack[k]
            valid = valid_stack[k]
            if not valid.any():
                continue
            obj_min = float(H_obj[valid].min())
            H_obj_rel = H_obj - obj_min
            ij = np.argwhere(valid)
            Z_k = Z[k]
            for i, j in ij:
                Z_k = np.maximum(Z_k, H_tray[i : i + out_h, j : j + out_w] - H_obj_rel[i, j])
            Z[k] = Z_k

        if stride > 1:
            Z = Z[:, ::stride, ::stride]

        return Z.astype(np.float32)
