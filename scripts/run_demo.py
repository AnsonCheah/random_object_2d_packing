"""5-part sequential placement demo.

Tray starts empty. On each iteration:
  1. A random part + random grasp offset is sampled.
  2. The current accumulated tray state is heightmapped.
  3. The placement pipeline returns top-K poses.
  4. (If --viz) the initial hovering state and the top-K candidates are shown in Open3D.
  5. The top-1 placement is committed: the part is glued into the accumulated tray state.
At the end, a final summary window shows the accumulated tray.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow running as `python scripts/run_demo.py` from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import trimesh

from placement.geometry.gripper import combine_gripper_with_part
from placement.geometry.parts import Part, random_grasp_offset, random_part
from placement.geometry.tray import make_tray_mesh
from placement.pipeline import (
    Candidate,
    PipelineConfig,
    PlacementMode,
    PlacementPipeline,
)
from placement.viz.scene import show_final_summary, show_initial_state, show_top_k


def _accumulate_scene(tray_mesh: trimesh.Trimesh, placed_meshes: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    if not placed_meshes:
        return tray_mesh
    return trimesh.util.concatenate([tray_mesh, *placed_meshes])


def _part_at_candidate(
    part_mesh: trimesh.Trimesh,
    T_part_in_gripper: np.ndarray,
    candidate: Candidate,
) -> trimesh.Trimesh:
    """Transform the part-only mesh into world via the candidate's gripper pose."""
    pose = candidate.gripper_world_pose()
    out = part_mesh.copy()
    out.apply_transform(T_part_in_gripper)
    out.apply_transform(pose)
    return out


def run(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(args.seed)

    tray_mesh = make_tray_mesh()
    placed_meshes: list[trimesh.Trimesh] = []

    pipeline = PlacementPipeline(
        PipelineConfig(
            top_k=args.top_k,
            prefer_gpu=args.prefer_gpu,
            mode_c_tilt_steps=args.tilt_steps,
        )
    )
    mode = PlacementMode(args.mode)

    print(f"=== Mode {mode.value} | seed {args.seed} | top-K {args.top_k} ===")

    overall_start = time.perf_counter()
    for step in range(args.parts):
        part: Part = random_part(rng)
        T_part_in_gripper = random_grasp_offset(rng, part)
        combined = combine_gripper_with_part(part.mesh, T_part_in_gripper)

        scene_mesh = _accumulate_scene(tray_mesh, placed_meshes)

        if args.viz:
            show_initial_state(
                tray_mesh=tray_mesh,
                accumulated_parts=placed_meshes,
                combined_mesh=combined,
                title=f"[Step {step + 1}/{args.parts}] Initial state | part={part.name}",
            )

        t0 = time.perf_counter()
        candidates, timings = pipeline.compute_candidates(
            tray_mesh=scene_mesh,
            part_mesh=part.mesh,
            combined_mesh=combined,
            T_part_in_gripper=T_part_in_gripper,
            mode=mode,
        )
        wall = time.perf_counter() - t0

        if not candidates:
            print(
                f"  step {step + 1}: NO feasible placement found for {part.name} "
                f"(extents={tuple(round(float(e), 1) for e in part.extents)}); skipping."
            )
            continue

        print(
            f"  step {step + 1}: part={part.name:8s} "
            f"extents={tuple(round(float(e), 1) for e in part.extents)} "
            f"K_returned={len(candidates)} wall={wall:.2f}s "
            f"top_score={candidates[0].score:.2e} top_z={candidates[0].z_mm:.1f}mm"
        )
        for name, val in timings.items():
            print(f"      {name:30s} {val * 1000:7.1f} ms")

        if args.viz:
            show_top_k(
                tray_mesh=tray_mesh,
                accumulated_parts=placed_meshes,
                combined_mesh=combined,
                part_only_mesh=part.mesh,
                candidates=candidates,
                title=f"[Step {step + 1}/{args.parts}] Top-{len(candidates)} | part={part.name}",
            )

        top1 = candidates[0]
        placed = _part_at_candidate(part.mesh, T_part_in_gripper, top1)
        placed_meshes.append(placed)

    total = time.perf_counter() - overall_start
    print(f"=== completed {len(placed_meshes)}/{args.parts} placements in {total:.2f}s ===")

    if args.viz:
        show_final_summary(tray_mesh, placed_meshes)

    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=[m.value for m in PlacementMode],
        default=PlacementMode.A.value,
    )
    p.add_argument("--viz", dest="viz", action="store_true")
    p.add_argument("--no-viz", dest="viz", action="store_false")
    p.set_defaults(viz=False)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--parts", type=int, default=5)
    p.add_argument("--tilt-steps", type=int, default=3, help="Mode C tilt grid steps per axis")
    p.add_argument("--prefer-gpu", dest="prefer_gpu", action="store_true")
    p.add_argument("--no-prefer-gpu", dest="prefer_gpu", action="store_false")
    p.set_defaults(prefer_gpu=True)
    args = p.parse_args()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
