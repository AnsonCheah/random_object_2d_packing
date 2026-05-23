"""A/B diagnosis of placement reservation quality across random seeds.

Compares the original v1 behaviour (lowest-Z pre-filter, no NMS, longest_area metric)
against the improved pipeline (diversified pre-filter, NMS, reserve_min metric) on
identical part streams. Reports, per config:

  placed        parts successfully placed (higher is better)
  final_area    largest empty rectangle remaining, cm^2 (higher is better)
  final_short   shorter side of that rectangle, mm (higher = fits more next parts)
  compact       fraction of free space inside that rectangle (higher = less fragmented)
  cand_nn_mm    mean nearest-neighbour distance between returned top-K poses, mm
                (low = near-duplicate candidates; high = genuinely distinct options)

Headless (no Open3D). Example:
    python scripts/diagnose.py --seeds 0 1 2 3 --parts 14 --mode A
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from placement.heightmap.render import HEIGHTMAP_RES_MM
from placement.pipeline import PipelineConfig, PlacementMode, PlacementPipeline
from placement.sim import simulate_packing

RES = HEIGHTMAP_RES_MM


def baseline_config(top_k: int) -> PipelineConfig:
    return PipelineConfig(
        top_k=top_k,
        prefer_gpu=False,
        pre_filter_n=50,
        diversify_prefilter=False,
        apply_nms=False,
        score_metric="longest_area",
    )


def improved_config(top_k: int) -> PipelineConfig:
    return PipelineConfig(top_k=top_k, prefer_gpu=False)


def _cand_nn_mm(candidates: list) -> float:
    """Mean nearest-neighbour XY distance (mm) among returned candidates."""
    if len(candidates) < 2:
        return 0.0
    xy = np.array([[c.x_mm, c.y_mm] for c in candidates])
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    np.fill_diagonal(d, np.inf)
    return float(np.mean(d.min(axis=1)))


def run_config(name: str, cfg: PipelineConfig, mode: PlacementMode, seed: int, parts: int) -> dict:
    rng = np.random.default_rng(seed)
    pipeline = PlacementPipeline(cfg)
    result = simulate_packing(pipeline, mode, rng, parts)
    final = result.final_reservation()
    nn = [
        _cand_nn_mm(s.candidates) for s in result.steps if len(s.candidates) >= 2
    ]
    return {
        "name": name,
        "seed": seed,
        "placed": result.n_placed,
        "final_area_cm2": final.rect.area * RES * RES / 1e3,
        "final_short_mm": final.rect.shortest_dim * RES,
        "compact": final.compactness,
        "cand_nn_mm": float(np.mean(nn)) if nn else 0.0,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--parts", type=int, default=14)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--mode", choices=[m.value for m in PlacementMode], default=PlacementMode.A.value)
    args = p.parse_args()
    mode = PlacementMode(args.mode)

    configs = [
        ("baseline", baseline_config(args.top_k)),
        ("improved", improved_config(args.top_k)),
    ]

    rows: list[dict] = []
    hdr = f"{'config':9s} {'seed':>4s} {'placed':>6s} {'area_cm2':>9s} {'short_mm':>8s} {'compact':>7s} {'cand_nn_mm':>10s}"
    print(hdr)
    print("-" * len(hdr))
    for seed in args.seeds:
        for name, cfg in configs:
            r = run_config(name, cfg, mode, seed, args.parts)
            rows.append(r)
            print(
                f"{r['name']:9s} {r['seed']:>4d} {r['placed']:>6d} {r['final_area_cm2']:>9.1f} "
                f"{r['final_short_mm']:>8.0f} {r['compact']:>7.2f} {r['cand_nn_mm']:>10.1f}",
                flush=True,
            )

    print("\n=== aggregate (mean over seeds) ===")
    print(hdr.replace(" seed", "     "))
    for name, _ in configs:
        sub = [r for r in rows if r["name"] == name]
        print(
            f"{name:9s} {'':>4s} {np.mean([r['placed'] for r in sub]):>6.1f} "
            f"{np.mean([r['final_area_cm2'] for r in sub]):>9.1f} "
            f"{np.mean([r['final_short_mm'] for r in sub]):>8.0f} "
            f"{np.mean([r['compact'] for r in sub]):>7.2f} "
            f"{np.mean([r['cand_nn_mm'] for r in sub]):>10.1f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
