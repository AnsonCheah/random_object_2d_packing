# Object Placement Fit Space

Brainstorm implementation of a placement-pose pipeline for an industrial bin-picking
/ kitting system. Given a captured tray scene and a part rigidly held by a gripper,
the pipeline returns top-K collision-free placement poses ranked by how much
contiguous space remains for future parts.

## Status

v1 — focused on the algorithm itself. Procedural primitive parts, simplified cuboid
gripper, mesh-derived heightmaps (no synthetic depth render yet).

## Modes

- **Mode A** — yaw-only search, gripper-Z aligned with tray-Z. Cheapest, CPU.
- **Mode B** — part's natural rest axis aligned with tray-Z; gripper inherits the
  induced tilt. CPU.
- **Mode C** — full pitch/roll grid on top of yaw. GPU-preferred with automatic
  CPU fallback.

## Layout

```
placement/
    geometry/         tray, gripper, procedural parts
    heightmap/        mesh -> heightmap rendering, min-plus erosion
    scoring/          largest-empty-rectangle scoring + reservation metric
    backends/         CPU and GPU compute backends
    viz/              Open3D scene builder (per-candidate + LER overlay)
    pipeline.py       mode dispatch + diversified top-K assembly
    sim.py            headless sequential-packing driver (shared by demo/tests)
scripts/
    run_demo.py       sequential demo with per-candidate viz + reservation logging
    diagnose.py       A/B reservation-quality benchmark across seeds
tests/
    test_backend_equivalence.py
    test_ler.py
    test_pipeline.py
```

## Running

```
pip install -r requirements.txt
python scripts/run_demo.py --mode A --seed 0 --viz
```

With `--viz`, each step opens an initial hovering view, then one window **per
candidate**. Each candidate window shows the placed part (green) with its floor-projected
footprint outline, the part's axis-aligned bounding box (yellow), the gripper as a true
oriented wireframe, and the reserved largest empty rectangle both as a red floor slab and
**extruded into a 3-D box** — so part-vs-reservation interference can be judged in 3-D
rather than mistaken from perspective parallax. A reservation table (including each
candidate's AABB corners and its XY overlap with the reserved rectangle) is logged every
step regardless of `--viz`.

CLI:

- `--mode {A,B,C}` — placement mode (default A)
- `--viz / --no-viz` — interactive Open3D windows (default off)
- `--top-k N` — number of placement candidates returned (default 10)
- `--seed N` — RNG seed
- `--parts N` — parts to place in sequence (default 5)
- `--metric {reserve_min,longest_area}` — reservation score (default `reserve_min`)
- `--clearance-mm MM` — minimum spacing enforced between placed parts (default 15)
- `--pre-filter-n N` — candidates scored per step (default 256)
- `--diversify / --no-diversify` — spread the scored set across the tray (default on)
- `--nms / --no-nms` — drop near-duplicate returned poses (default on)
- `--baseline` — reproduce the original v1 behaviour (no diversify/NMS, `longest_area`)
- `--prefer-gpu / --no-prefer-gpu` — Mode C GPU preference (default prefer GPU)

## Reservation scoring

The pipeline ranks a placement by the largest empty axis-aligned rectangle remaining
on the tray floor afterward. Free space is **clearance-aware**: a cell only counts as
free if it is at floor level *and* at least `clearance_mm` from any placed part, so the
reserved rectangle is space the next part can actually use (and never overlaps a
just-placed part). The default `reserve_min` metric is `min(short_side, L) * area`: the
*shorter* free side is the binding constraint for fitting an unknown next part, so this
rewards a large, balanced rectangle. The legacy `longest_area` metric (`longest_side *
area`) is kept for comparison but biases toward thin strips.

Two further steps keep the top-K useful: the candidate set is **diversified** across the
tray and orientations before scoring (otherwise, on an open tray every placement ties on
height and collapses into one corner of one yaw), and **NMS** drops near-duplicate poses
so the returned K are genuinely distinct options.

### Single-layer placement

Placements are **floor-resting only** — parts are placed beside each other, never stacked.
The min-plus erosion returns the tightest rest height of the whole gripper+part body, so
requiring that height to be ~0 (`PipelineConfig.max_rest_z_mm`) means the part lands on the
floor *and* the gripper has a collision-free vertical approach past already-placed parts.
The tray heightmap is what makes occupied regions infeasible. Without this, the reservation
score perversely favours stacking, since a part placed on top of another consumes no new
floor. When the floor can no longer fit a part, that step reports no feasible placement.

A **clearance margin** (`PipelineConfig.clearance_mm`, default 15 mm) is enforced by
dilating the obstacle heightmap before the feasibility erosion, so candidates are never
generated flush against — or overhanging — existing parts. This removes the near-touch
collisions that a purely 2.5D heightmap check would otherwise let through.

`scripts/diagnose.py` runs an A/B benchmark of these changes across seeds; on a 14-part
stream the improved pipeline reserves a ~3x larger, far less fragmented rectangle than
the original.

## Tray and gripper constants

| Quantity | Value |
|---|---|
| Tray inner | 760 x 590 x 80 mm |
| Tray frame | origin at center of inner floor, Z up |
| Gripper | single cuboid 200 (x) x 50 (y) x 500 (z) mm |
| Gripper frame | origin at TCP (center of bottom face) |
| Heightmap | 2 mm/cell -> 380 x 295 tray heightmap |
| Yaw discretisation | 36 steps (10 deg) |
| Mode C tilt | 5 x 5 over +/- 15 deg pitch/roll |
| Top-K default | 10 |
