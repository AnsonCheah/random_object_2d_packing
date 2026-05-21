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
    scoring/          largest-empty-rectangle scoring
    backends/         CPU and GPU compute backends
    viz/              Open3D scene builder
    pipeline.py       mode dispatch + top-K assembly
scripts/
    run_demo.py       5-part sequential demo
tests/
    test_backend_equivalence.py
    test_ler.py
```

## Running

```
pip install -r requirements.txt
python scripts/run_demo.py --mode A --seed 0 --viz
```

CLI:

- `--mode {A,B,C}` — placement mode (default A)
- `--viz / --no-viz` — interactive Open3D windows (default off)
- `--top-k N` — number of placement candidates returned (default 10)
- `--seed N` — RNG seed
- `--prefer-gpu / --no-prefer-gpu` — Mode C GPU preference (default prefer GPU)
- `--score-heatmap` — overlay per-cell score map on tray floor in top-K view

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
