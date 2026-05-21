"""Gripper modelled as a single cuboid. Frame origin = TCP at centre of bottom face."""
from __future__ import annotations

import numpy as np
import trimesh

GRIPPER_EXTENTS = np.array([200.0, 50.0, 500.0])


def make_gripper_mesh() -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=GRIPPER_EXTENTS.tolist())
    mesh.apply_translation([0, 0, GRIPPER_EXTENTS[2] / 2])
    return mesh


def combine_gripper_with_part(
    part_mesh: trimesh.Trimesh, T_part_in_gripper: np.ndarray
) -> trimesh.Trimesh:
    gripper = make_gripper_mesh()
    part = part_mesh.copy()
    part.apply_transform(T_part_in_gripper)
    return trimesh.util.concatenate([gripper, part])
