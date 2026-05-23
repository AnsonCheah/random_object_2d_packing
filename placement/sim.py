"""Headless sequential-packing driver shared by the demo, diagnostics, and tests.

`simulate_packing` runs the same accumulate-and-commit loop the demo uses, but with
no Open3D dependency, so it can be called from tests and offline diagnosis. The demo
injects visualisation through the `before_step` / `after_step` callbacks.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import trimesh

from placement.geometry.gripper import combine_gripper_with_part
from placement.geometry.parts import Part, random_grasp_offset, random_part
from placement.geometry.tray import TRAY_X, TRAY_Y, make_tray_mesh
from placement.heightmap.render import HEIGHTMAP_RES_MM, tray_heightmap
from placement.pipeline import Candidate, PipelineConfig, PlacementMode, PlacementPipeline
from placement.scoring.ler import ScoredPlacement, score_placement


def part_at_candidate(
    part_mesh: trimesh.Trimesh, T_part_in_gripper: np.ndarray, candidate: Candidate
) -> trimesh.Trimesh:
    """Transform the part-only mesh into world via the candidate's gripper pose."""
    pose = candidate.gripper_world_pose()
    out = part_mesh.copy()
    out.apply_transform(T_part_in_gripper)
    out.apply_transform(pose)
    return out


def accumulate_scene(
    tray_mesh: trimesh.Trimesh, placed_meshes: list[trimesh.Trimesh]
) -> trimesh.Trimesh:
    if not placed_meshes:
        return tray_mesh
    return trimesh.util.concatenate([tray_mesh, *placed_meshes])


@dataclass
class StepResult:
    step: int
    part: Part
    T_part_in_gripper: np.ndarray
    combined_mesh: trimesh.Trimesh
    accumulated_before: list[trimesh.Trimesh]  # placed meshes prior to this step
    candidates: list[Candidate]
    diagnostics: dict
    timings: dict
    wall_s: float
    committed: Candidate | None
    placed_mesh: trimesh.Trimesh | None

    @property
    def placed(self) -> bool:
        return self.committed is not None


@dataclass
class PackingResult:
    steps: list[StepResult]
    tray_mesh: trimesh.Trimesh
    placed_meshes: list[trimesh.Trimesh]
    config: PipelineConfig = field(default_factory=PipelineConfig)

    @property
    def n_placed(self) -> int:
        return len(self.placed_meshes)

    def final_reservation(self) -> ScoredPlacement:
        """Largest empty rectangle on the *actual* accumulated tray (ground truth)."""
        scene = accumulate_scene(self.tray_mesh, self.placed_meshes)
        H = tray_heightmap(scene, TRAY_X, TRAY_Y)
        clearance_cells = int(round(self.config.clearance_mm / HEIGHTMAP_RES_MM))
        return score_placement(
            H,
            longest_expected_part_cells=self.config.longest_expected_part_cells,
            metric=self.config.score_metric,
            clearance_cells=clearance_cells,
        )


def simulate_packing(
    pipeline: PlacementPipeline,
    mode: PlacementMode,
    rng: np.random.Generator,
    n_parts: int,
    before_step: Callable[[StepResult], None] | None = None,
    after_step: Callable[[StepResult], None] | None = None,
) -> PackingResult:
    """Run `n_parts` sequential placements, committing the top-1 candidate each step.

    `before_step` fires after candidates are computed but before commit (it receives a
    StepResult whose `committed`/`placed_mesh` are already populated). `after_step`
    fires once the placement has been glued into the accumulated scene. Both are for
    side effects (logging, visualisation) and may be None.
    """
    tray_mesh = make_tray_mesh()
    placed_meshes: list[trimesh.Trimesh] = []
    steps: list[StepResult] = []

    for step in range(n_parts):
        part = random_part(rng)
        T_part_in_gripper = random_grasp_offset(rng, part)
        combined = combine_gripper_with_part(part.mesh, T_part_in_gripper)
        scene_mesh = accumulate_scene(tray_mesh, placed_meshes)

        t0 = time.perf_counter()
        candidates, timings = pipeline.compute_candidates(
            tray_mesh=scene_mesh,
            part_mesh=part.mesh,
            combined_mesh=combined,
            T_part_in_gripper=T_part_in_gripper,
            mode=mode,
        )
        wall = time.perf_counter() - t0
        diagnostics = dict(pipeline.last_diagnostics)

        committed = candidates[0] if candidates else None
        placed_mesh = (
            part_at_candidate(part.mesh, T_part_in_gripper, committed)
            if committed is not None
            else None
        )

        result = StepResult(
            step=step,
            part=part,
            T_part_in_gripper=T_part_in_gripper,
            combined_mesh=combined,
            accumulated_before=list(placed_meshes),
            candidates=candidates,
            diagnostics=diagnostics,
            timings=timings,
            wall_s=wall,
            committed=committed,
            placed_mesh=placed_mesh,
        )

        if before_step is not None:
            before_step(result)
        if placed_mesh is not None:
            placed_meshes.append(placed_mesh)
        if after_step is not None:
            after_step(result)

        steps.append(result)

    return PackingResult(
        steps=steps,
        tray_mesh=tray_mesh,
        placed_meshes=placed_meshes,
        config=pipeline.config,
    )
