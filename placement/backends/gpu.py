"""GPU backend (PyTorch) for the min-plus erosion. Lazily imports torch."""
from __future__ import annotations

import numpy as np


class GpuBackend:
    name = "gpu"

    def __init__(self) -> None:
        import torch

        self._torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; cannot construct GpuBackend.")
        self._device = torch.device("cuda")

    def tightest_z(
        self,
        H_tray: np.ndarray,
        H_obj_stack: np.ndarray,
        valid_stack: np.ndarray,
        stride: int = 1,
    ) -> np.ndarray:
        torch = self._torch

        n_orient, h_o, w_o = H_obj_stack.shape
        h_t, w_t = H_tray.shape
        out_h = h_t - h_o + 1
        out_w = w_t - w_o + 1

        if out_h <= 0 or out_w <= 0:
            return np.full((n_orient, max(out_h, 0), max(out_w, 0)), np.inf, dtype=np.float32)

        H_tray_t = torch.from_numpy(H_tray).to(self._device).float()
        H_obj_t = torch.from_numpy(H_obj_stack).to(self._device).float()
        valid_t = torch.from_numpy(valid_stack).to(self._device).bool()

        H_obj_masked = torch.where(
            valid_t, H_obj_t, torch.full_like(H_obj_t, float("inf"))
        )
        obj_min = H_obj_masked.view(n_orient, -1).min(dim=1).values
        H_obj_rel = torch.where(
            valid_t,
            H_obj_t - obj_min.view(n_orient, 1, 1),
            torch.full_like(H_obj_t, -float("inf")),
        )

        Z = torch.full(
            (n_orient, out_h, out_w),
            -float("inf"),
            device=self._device,
            dtype=torch.float32,
        )

        for i in range(h_o):
            for j in range(w_o):
                obj_vals = H_obj_rel[:, i, j]
                if not torch.isfinite(obj_vals).any():
                    continue
                tray_slice = H_tray_t[i : i + out_h, j : j + out_w]
                contribution = tray_slice.unsqueeze(0) - obj_vals.view(n_orient, 1, 1)
                contribution = torch.where(
                    torch.isfinite(obj_vals).view(n_orient, 1, 1),
                    contribution,
                    torch.full_like(contribution, -float("inf")),
                )
                Z = torch.maximum(Z, contribution)

        if stride > 1:
            Z = Z[:, ::stride, ::stride]

        return Z.cpu().numpy().astype(np.float32)
