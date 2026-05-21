"""Procedural part generation using trimesh primitives.

The pool covers boxes, cylinders, capsules, L-shapes, and T-shapes with varied sizes
so the placement algorithm sees both elongated and compact parts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import trimesh


@dataclass
class Part:
    name: str
    mesh: trimesh.Trimesh

    @property
    def extents(self) -> np.ndarray:
        return self.mesh.extents


def _recenter(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh.apply_translation(-mesh.bounding_box.centroid)
    return mesh


def _box_part(rng: np.random.Generator) -> Part:
    x = rng.uniform(60, 180)
    y = rng.uniform(60, 180)
    z = rng.uniform(25, 80)
    return Part("box", _recenter(trimesh.creation.box(extents=[x, y, z])))


def _cylinder_part(rng: np.random.Generator) -> Part:
    radius = rng.uniform(25, 70)
    height = rng.uniform(50, 220)
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=32)
    return Part("cylinder", _recenter(mesh))


def _capsule_part(rng: np.random.Generator) -> Part:
    radius = rng.uniform(18, 40)
    height = rng.uniform(80, 240)
    mesh = trimesh.creation.capsule(radius=radius, height=height, count=[20, 20])
    return Part("capsule", _recenter(mesh))


def _l_shape_part(rng: np.random.Generator) -> Part:
    arm_a = rng.uniform(90, 180)
    arm_b = rng.uniform(90, 180)
    width = rng.uniform(35, 60)
    thickness = rng.uniform(25, 55)
    box_a = trimesh.creation.box(extents=[arm_a, width, thickness])
    box_a.apply_translation([arm_a / 2, width / 2, 0])
    box_b = trimesh.creation.box(extents=[width, arm_b, thickness])
    box_b.apply_translation([width / 2, arm_b / 2, 0])
    mesh = trimesh.util.concatenate([box_a, box_b])
    return Part("l_shape", _recenter(mesh))


def _t_shape_part(rng: np.random.Generator) -> Part:
    bar = rng.uniform(120, 220)
    stem = rng.uniform(70, 150)
    width = rng.uniform(35, 60)
    thickness = rng.uniform(25, 55)
    box_a = trimesh.creation.box(extents=[bar, width, thickness])
    box_a.apply_translation([0, 0, 0])
    box_b = trimesh.creation.box(extents=[width, stem, thickness])
    box_b.apply_translation([0, stem / 2 + width / 2, 0])
    mesh = trimesh.util.concatenate([box_a, box_b])
    return Part("t_shape", _recenter(mesh))


_GENERATORS: list[Callable[[np.random.Generator], Part]] = [
    _box_part,
    _cylinder_part,
    _capsule_part,
    _l_shape_part,
    _t_shape_part,
]


def random_part(rng: np.random.Generator) -> Part:
    idx = int(rng.integers(0, len(_GENERATORS)))
    return _GENERATORS[idx](rng)


def random_grasp_offset(
    rng: np.random.Generator,
    part: Part,
    translation_mm: float = 20.0,
    rotation_deg: float = 15.0,
) -> np.ndarray:
    """Return T_part_in_gripper: 4x4 transform placing the part below the gripper TCP.

    The default places the part's centroid at (0, 0, -part_z/2 - part_z*0.1) so the
    gripper "encloses" the upper portion. A small random translation and rotation are
    layered on top.
    """
    part_height = float(part.extents[2])
    base = np.eye(4)
    base[2, 3] = -part_height * 0.6  # part centre sits slightly below gripper bottom

    dx = rng.uniform(-translation_mm, translation_mm)
    dy = rng.uniform(-translation_mm, translation_mm)
    dz = rng.uniform(-translation_mm / 2, translation_mm / 2)

    rx = np.deg2rad(rng.uniform(-rotation_deg, rotation_deg))
    ry = np.deg2rad(rng.uniform(-rotation_deg, rotation_deg))
    rz = np.deg2rad(rng.uniform(-rotation_deg, rotation_deg))

    R = trimesh.transformations.euler_matrix(rx, ry, rz)
    R[:3, 3] = [dx, dy, dz]

    return base @ R
