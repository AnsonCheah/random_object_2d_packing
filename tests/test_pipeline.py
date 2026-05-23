"""Pipeline behaviour tests: determinism, candidate diversity, and reservation sanity.

These run the real (CPU) pipeline on procedurally generated parts across several seeds
to assert correct behaviour, per the project's verification goal. Configs are kept small
so the suite stays fast.
"""
from __future__ import annotations

import numpy as np
import pytest

from placement.geometry.gripper import combine_gripper_with_part
from placement.geometry.parts import random_grasp_offset, random_part
from placement.geometry.tray import TRAY_X, TRAY_Y, make_tray_mesh
from placement.heightmap.render import HEIGHTMAP_RES_MM, tray_heightmap
from placement.pipeline import PipelineConfig, PlacementMode, PlacementPipeline
from placement.scoring.ler import rect_to_world_bounds, score_placement
from placement.sim import accumulate_scene, part_at_candidate, simulate_packing

RES = HEIGHTMAP_RES_MM
SEEDS = [0, 1, 2, 3, 4]


def _fast_cfg(**over) -> PipelineConfig:
    base = dict(yaw_steps=12, pre_filter_n=64, top_k=8, prefer_gpu=False)
    base.update(over)
    return PipelineConfig(**base)


def _first_part_candidates(seed: int, cfg: PipelineConfig):
    """Compute candidates for the first sampled part of `seed` on the empty tray."""
    rng = np.random.default_rng(seed)
    tray = make_tray_mesh()
    part = random_part(rng)
    T = random_grasp_offset(rng, part)
    combined = combine_gripper_with_part(part.mesh, T)
    pipe = PlacementPipeline(cfg)
    cands, _ = pipe.compute_candidates(
        tray_mesh=tray,
        part_mesh=part.mesh,
        combined_mesh=combined,
        T_part_in_gripper=T,
        mode=PlacementMode.A,
    )
    return cands, pipe, part, T


@pytest.mark.parametrize("seed", SEEDS)
def test_first_part_always_placeable(seed):
    cands, _, _, _ = _first_part_candidates(seed, _fast_cfg())
    assert len(cands) >= 1  # an empty tray must admit the first part


@pytest.mark.parametrize("seed", SEEDS)
def test_candidates_sorted_by_score(seed):
    cands, _, _, _ = _first_part_candidates(seed, _fast_cfg())
    scores = [c.score for c in cands]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("seed", SEEDS)
def test_determinism(seed):
    cfg = _fast_cfg()
    a, _, _, _ = _first_part_candidates(seed, cfg)
    b, _, _, _ = _first_part_candidates(seed, cfg)
    assert len(a) == len(b)
    for ca, cb in zip(a, b):
        assert ca.score == cb.score
        assert ca.x_mm == cb.x_mm and ca.y_mm == cb.y_mm
        assert ca.yaw_rad == cb.yaw_rad


@pytest.mark.parametrize("seed", SEEDS)
def test_reserved_rectangle_within_tray(seed):
    cands, _, _, _ = _first_part_candidates(seed, _fast_cfg())
    for c in cands:
        assert c.rect is not None
        x0, x1, y0, y1 = rect_to_world_bounds(c.rect, RES, TRAY_X, TRAY_Y)
        assert x0 >= -TRAY_X / 2 - 1e-6 and x1 <= TRAY_X / 2 + 1e-6
        assert y0 >= -TRAY_Y / 2 - 1e-6 and y1 <= TRAY_Y / 2 + 1e-6
        assert -TRAY_X / 2 <= c.x_mm <= TRAY_X / 2
        assert -TRAY_Y / 2 <= c.y_mm <= TRAY_Y / 2


@pytest.mark.parametrize("seed", SEEDS)
def test_returned_candidates_are_distinct_poses(seed):
    # The NMS step must return distinct poses, not one pose shifted by a cell.
    cands, _, _, _ = _first_part_candidates(seed, _fast_cfg())
    poses = {(round(c.x_mm, 1), round(c.y_mm, 1), round(np.rad2deg(c.yaw_rad), 1)) for c in cands}
    assert len(poses) == len(cands)


def test_diverse_prefilter_spreads_candidates():
    # On the empty tray every placement ties on Z; the diversified pre-filter must
    # still spread scored candidates across the tray, where the baseline collapses them.
    diverse = PlacementPipeline(_fast_cfg(diversify_prefilter=True))
    clustered = PlacementPipeline(_fast_cfg(diversify_prefilter=False, apply_nms=False))

    rng = np.random.default_rng(0)
    tray = make_tray_mesh()
    part = random_part(rng)
    T = random_grasp_offset(rng, part)
    combined = combine_gripper_with_part(part.mesh, T)
    kw = dict(tray_mesh=tray, part_mesh=part.mesh, combined_mesh=combined, T_part_in_gripper=T, mode=PlacementMode.A)

    diverse.compute_candidates(**kw)
    clustered.compute_candidates(**kw)

    d_spread = diverse.last_diagnostics["scored_x_mm"].std() + diverse.last_diagnostics["scored_y_mm"].std()
    c_spread = clustered.last_diagnostics["scored_x_mm"].std() + clustered.last_diagnostics["scored_y_mm"].std()
    assert d_spread > 100.0  # mm
    assert d_spread > 5 * c_spread


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_simulated_rect_matches_real_render(seed):
    # The rectangle stored on a candidate (from the silhouette-stamp simulation) must
    # agree with re-rendering the actual glued mesh -- otherwise the score is fiction.
    cfg = _fast_cfg(top_k=1)
    cands, _, part, T = _first_part_candidates(seed, cfg)
    top = cands[0]

    placed = part_at_candidate(part.mesh, T, top)
    scene = accumulate_scene(make_tray_mesh(), [placed])
    H = tray_heightmap(scene, TRAY_X, TRAY_Y)
    rendered = score_placement(
        H,
        longest_expected_part_cells=cfg.longest_expected_part_cells,
        metric=cfg.score_metric,
        clearance_cells=int(round(cfg.clearance_mm / RES)),
    )

    rel_err = abs(top.rect.area - rendered.rect.area) / max(1, rendered.rect.area)
    assert rel_err < 0.12  # within 12% of the ground-truth reservation


@pytest.mark.parametrize("seed", [0, 1])
def test_sequential_packing_runs_and_reserves_space(seed):
    pipe = PlacementPipeline(_fast_cfg())
    rng = np.random.default_rng(seed)
    result = simulate_packing(pipe, PlacementMode.A, rng, n_parts=4)
    assert result.n_placed >= 1
    final = result.final_reservation()
    # A handful of parts cannot fill a 760x590 tray: substantial space must remain.
    assert final.rect.area > 0
    assert final.rect.shortest_dim * RES <= TRAY_Y
    assert final.rect.longest_dim * RES <= TRAY_X


@pytest.mark.parametrize("seed", [0, 2])
def test_reserved_rect_does_not_overlap_parts(seed):
    # The reserved (clearance-aware) rectangle must be clear of every placed part --
    # no placed-part vertex may fall inside it.
    pipe = PlacementPipeline(_fast_cfg(top_k=4))
    rng = np.random.default_rng(seed)
    result = simulate_packing(pipe, PlacementMode.A, rng, n_parts=7)
    final = result.final_reservation()
    x0, x1, y0, y1 = rect_to_world_bounds(final.rect, RES, TRAY_X, TRAY_Y)
    for m in result.placed_meshes:
        v = m.vertices[:, :2]
        inside = (v[:, 0] > x0 + 1) & (v[:, 0] < x1 - 1) & (v[:, 1] > y0 + 1) & (v[:, 1] < y1 - 1)
        assert not inside.any()


@pytest.mark.parametrize("seed", [0, 2])
def test_no_stacking_single_layer(seed):
    # Single-layer constraint: EVERY returned candidate (not just the committed one)
    # must rest on the tray floor, never on top of an already-placed part. The
    # smallest part is ~25 mm tall, so a stacked part's bottom would clear 12 mm.
    pipe = PlacementPipeline(_fast_cfg(top_k=6))
    rng = np.random.default_rng(seed)
    result = simulate_packing(pipe, PlacementMode.A, rng, n_parts=8)
    for sr in result.steps:
        for c in sr.candidates:
            placed = part_at_candidate(sr.part.mesh, sr.T_part_in_gripper, c)
            assert float(placed.bounds[0, 2]) <= 12.0  # part bottom within 12 mm of floor
