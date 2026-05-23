"""Sequential placement demo with per-candidate visualisation and reservation logging.

Tray starts empty. On each iteration:
  1. A random part + random grasp offset is sampled.
  2. The current accumulated tray state is heightmapped.
  3. The placement pipeline returns top-K poses (diversified + NMS'd, single-layer).
  4. The reserved largest-empty-rectangle of every candidate is logged, along with the
     XY projection of the part AABB vs the reserved rectangle (overlap proof).
  5. (If --viz) the initial hovering state and then EACH candidate are shown in their
     own Open3D window, with that candidate's reserved rectangle overlaid on the floor.
  6. The top-1 placement is committed into the accumulated tray state.
At the end, a final summary window shows the accumulated tray and its remaining rectangle.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python scripts/run_demo.py` from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from placement.heightmap.render import HEIGHTMAP_RES_MM, tray_heightmap
from placement.geometry.tray import TRAY_X, TRAY_Y, make_tray_mesh
from placement.pipeline import (
    DEFAULT_METRIC,
    PipelineConfig,
    PlacementMode,
    PlacementPipeline,
)
from placement.scoring.ler import rect_to_world_bounds, score_placement
from placement.sim import StepResult, accumulate_scene, part_at_candidate, simulate_packing

RES = HEIGHTMAP_RES_MM


def _fmt_rect(rect) -> str:
    """One-line description of a reserved rectangle in cells and mm."""
    if rect is None or rect.area <= 0:
        return "rect=<none>"
    x0, x1, y0, y1 = rect_to_world_bounds(rect, RES, TRAY_X, TRAY_Y)
    return (
        f"rect={rect.height}x{rect.width}cell "
        f"({rect.height * RES:.0f}x{rect.width * RES:.0f}mm) "
        f"short={rect.shortest_dim * RES:.0f}mm long={rect.longest_dim * RES:.0f}mm "
        f"area={rect.area}cell ({rect.area * RES * RES / 1e3:.1f}cm2) "
        f"aspect={rect.aspect:.2f} "
        f"ctr=({(x0 + x1) / 2:.0f},{(y0 + y1) / 2:.0f})mm"
    )


def _xy_overlap_log(sr: StepResult, c) -> str:
    """Project the grasped part's AABB and the reserved (LER) rectangle to the XY plane
    and log the min/max corners of both, with an explicit 2-D overlap test.

    This is a pure 2-D (top-down) comparison: no camera, no perspective. If the two
    XY boxes do not overlap here, the part cannot intrude into the reserved rectangle.
    """
    placed = part_at_candidate(sr.part.mesh, sr.T_part_in_gripper, c)
    lo, hi = placed.bounds
    px0, px1, py0, py1 = lo[0], hi[0], lo[1], hi[1]
    if c.rect is None or c.rect.area <= 0:
        return f"AABB_XY x[{px0:.0f},{px1:.0f}] y[{py0:.0f},{py1:.0f}] | LER=<none>"
    rx0, rx1, ry0, ry1 = rect_to_world_bounds(c.rect, RES, TRAY_X, TRAY_Y)
    ox = min(px1, rx1) - max(px0, rx0)
    oy = min(py1, ry1) - max(py0, ry0)
    if ox > 0 and oy > 0:
        verdict = f"OVERLAP {ox:.0f}x{oy:.0f}mm"
    else:
        gap = max(-ox, -oy)  # separation along the non-overlapping axis
        verdict = f"clear (gap {gap:.0f}mm)"
    return (
        f"AABB_XY  x[{px0:7.1f},{px1:7.1f}] y[{py0:7.1f},{py1:7.1f}]  |  "
        f"LER_XY  x[{rx0:7.1f},{rx1:7.1f}] y[{ry0:7.1f},{ry1:7.1f}]  ->  {verdict}"
    )


def _reservation_before(step_result: StepResult, cfg: PipelineConfig, tray_mesh):
    """Largest empty rectangle on the tray as it stands before this step's placement."""
    scene = accumulate_scene(tray_mesh, step_result.accumulated_before)
    H = tray_heightmap(scene, TRAY_X, TRAY_Y)
    return score_placement(
        H,
        longest_expected_part_cells=cfg.longest_expected_part_cells,
        metric=cfg.score_metric,
        clearance_cells=int(round(cfg.clearance_mm / RES)),
    )


def log_step(sr: StepResult, cfg: PipelineConfig, tray_mesh) -> None:
    extents = tuple(round(float(e), 1) for e in sr.part.extents)
    if not sr.placed:
        print(
            f"  step {sr.step + 1}: NO feasible placement for {sr.part.name} "
            f"(extents={extents}); skipping."
        )
        return

    before = _reservation_before(sr, cfg, tray_mesh)
    d = sr.diagnostics
    top = sr.committed

    print(
        f"  step {sr.step + 1}: part={sr.part.name:8s} extents={extents} "
        f"K={len(sr.candidates)} wall={sr.wall_s:.2f}s metric={d.get('metric')}"
    )
    print(
        f"      diag: feasible={d.get('n_feasible')} z_tie_frac={d.get('z_tie_frac', 0):.2f} "
        f"scored={d.get('n_scored')} "
        f"spread=(x{np.std(d.get('scored_x_mm', [0])):.0f},y{np.std(d.get('scored_y_mm', [0])):.0f})mm "
        f"distinct_yaw={len(np.unique(d.get('scored_yaw_deg', [0])))}"
    )
    print(f"      before:  {_fmt_rect(before.rect)} compact={before.compactness:.2f}")
    print(f"      committed top-1: z={top.z_mm:.1f}mm yaw={np.rad2deg(top.yaw_rad):.0f}deg")
    for rank, c in enumerate(sr.candidates, start=1):
        tilt = (
            f" pitch={np.rad2deg(c.pitch_rad):.0f} roll={np.rad2deg(c.roll_rad):.0f}"
            if (abs(c.pitch_rad) + abs(c.roll_rad)) > 1e-6
            else ""
        )
        print(
            f"      cand[{rank:2d}] score={c.score:.3e} "
            f"xy=({c.x_mm:6.0f},{c.y_mm:6.0f}) yaw={np.rad2deg(c.yaw_rad):5.0f}{tilt} "
            f"compact={c.compactness:.2f} {_fmt_rect(c.rect)}"
        )
        print(f"              {_xy_overlap_log(sr, c)}")


def make_config(args: argparse.Namespace) -> PipelineConfig:
    cfg = PipelineConfig(
        top_k=args.top_k,
        prefer_gpu=args.prefer_gpu,
        mode_c_tilt_steps=args.tilt_steps,
        score_metric=args.metric,
        pre_filter_n=args.pre_filter_n,
        diversify_prefilter=args.diversify,
        apply_nms=args.nms,
        clearance_mm=args.clearance_mm,
    )
    if args.baseline:
        cfg.score_metric = "longest_area"
        cfg.diversify_prefilter = False
        cfg.apply_nms = False
        cfg.pre_filter_n = 50
    return cfg


def run(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)
    cfg = make_config(args)
    pipeline = PlacementPipeline(cfg)
    mode = PlacementMode(args.mode)
    tray_mesh = make_tray_mesh()

    print(
        f"=== Mode {mode.value} | seed {args.seed} | top-K {cfg.top_k} | metric {cfg.score_metric} "
        f"| diversify {cfg.diversify_prefilter} | nms {cfg.apply_nms} ==="
    )

    if args.viz:
        from placement.viz.scene import (
            show_candidate,
            show_final_summary,
            show_initial_state,
        )

    def before_step(sr: StepResult) -> None:
        log_step(sr, cfg, tray_mesh)
        if not args.viz:
            return
        show_initial_state(
            tray_mesh=tray_mesh,
            accumulated_parts=sr.accumulated_before,
            combined_mesh=sr.combined_mesh,
            title=f"[Step {sr.step + 1}/{args.parts}] Initial | part={sr.part.name}",
        )
        for rank, c in enumerate(sr.candidates, start=1):
            show_candidate(
                tray_mesh=tray_mesh,
                accumulated_parts=sr.accumulated_before,
                part_only_mesh=sr.part.mesh,
                candidate=c,
                title=(
                    f"[Step {sr.step + 1}/{args.parts}] cand {rank}/{len(sr.candidates)} "
                    f"| score={c.score:.2e} | "
                    f"rect {c.rect.height * RES:.0f}x{c.rect.width * RES:.0f}mm"
                ),
            )

    result = simulate_packing(pipeline, mode, rng, args.parts, before_step=before_step)

    final = result.final_reservation()
    print(f"=== completed {result.n_placed}/{args.parts} placements ===")
    print(f"    final reservation (ground-truth tray): {_fmt_rect(final.rect)} "
          f"compact={final.compactness:.2f} free_cells={final.total_free_cells}")

    if args.viz:
        show_final_summary(result.tray_mesh, result.placed_meshes, rect=final.rect)

    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=[m.value for m in PlacementMode], default=PlacementMode.A.value)
    p.add_argument("--viz", dest="viz", action="store_true")
    p.add_argument("--no-viz", dest="viz", action="store_false")
    p.set_defaults(viz=False)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--parts", type=int, default=5)
    p.add_argument("--tilt-steps", type=int, default=3, help="Mode C tilt grid steps per axis")
    p.add_argument("--metric", choices=["reserve_min", "longest_area"], default=DEFAULT_METRIC)
    p.add_argument("--clearance-mm", type=float, default=15.0, help="Min spacing between placed parts")
    p.add_argument("--pre-filter-n", type=int, default=256)
    p.add_argument("--diversify", dest="diversify", action="store_true")
    p.add_argument("--no-diversify", dest="diversify", action="store_false")
    p.set_defaults(diversify=True)
    p.add_argument("--nms", dest="nms", action="store_true")
    p.add_argument("--no-nms", dest="nms", action="store_false")
    p.set_defaults(nms=True)
    p.add_argument(
        "--baseline",
        action="store_true",
        help="Reproduce the original v1 behaviour (longest_area metric, no diversify/NMS, pre_filter_n=50).",
    )
    p.add_argument("--prefer-gpu", dest="prefer_gpu", action="store_true")
    p.add_argument("--no-prefer-gpu", dest="prefer_gpu", action="store_false")
    p.set_defaults(prefer_gpu=True)
    args = p.parse_args()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
