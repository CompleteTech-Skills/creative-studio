"""Build editable, capped Model3D tree branches from ``botany_tree`` segments.

Every generated branch is a separate closed tube. Intersecting branches remain
overlapping shells; this representation does not fuse their interiors into a
single manifold solid. Crown clusters are separate low-poly octahedra.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from botany_tree import Segment, grow_tree
from model3d_primitives import editable_mesh
from rig_contracts import DEFAULT_LIMITS
from rig_errors import require
from rig_models import Geometry, validate_geometry


@dataclass(frozen=True)
class TreeAsset:
    """Editable geometry and the source branching identities that produced it."""

    segments: tuple[Segment, ...]
    geometry: Geometry
    branch_ids: tuple[str, ...]
    parents: tuple[int | None, ...]


def _integer(value, label, low, high):
    require(type(value) is int and low <= value <= high, 'MODEL3D_PARAMETER',
            f'{label} must be an integer in [{low}, {high}].')
    return value


def _tube(segment, sides):
    """Return two tapered rings and outward-facing side and cap polygons."""
    right, forward, _tangent = segment.frame
    start = np.asarray(segment.start, dtype=float)
    end = np.asarray(segment.end, dtype=float)
    positions = []
    for center, ring_radius in ((start, segment.radius), (end, segment.radius * 0.78)):
        for index in range(sides):
            angle = math.tau * index / sides
            offset = ring_radius * (math.cos(angle) * np.asarray(right)
                                    + math.sin(angle) * np.asarray(forward))
            positions.append(center + offset)
    faces = []
    for index in range(sides):
        following = (index + 1) % sides
        faces.append([index, following, sides + following, sides + index])
    faces.append(list(range(sides - 1, -1, -1)))
    faces.append(list(range(sides, 2 * sides)))
    return positions, faces


def _crown(center, radius):
    center = np.asarray(center, dtype=float)
    offsets = np.asarray(((radius, 0, 0), (-radius, 0, 0),
                          (0, radius, 0), (0, -radius, 0),
                          (0, 0, radius), (0, 0, -radius)), dtype=float)
    positions = center + offsets
    faces = []
    for a, b, c in ((2, 0, 4), (2, 4, 1), (2, 1, 5), (2, 5, 0),
                    (3, 4, 0), (3, 1, 4), (3, 5, 1), (3, 0, 5)):
        tri = [a, b, c]
        normal = np.cross(positions[b] - positions[a], positions[c] - positions[a])
        if np.dot(normal, positions[a] - center) < 0:
            tri.reverse()
        faces.append(tri)
    return positions.tolist(), faces


def build_tree_asset(*, seed, depth, branching, segment_budget, length, radius,
                     length_scale=0.7, variation=0.2, branch_angle=0.6,
                     radius_power=2.0, bias=(0.0, 1.0, 0.0), bias_strength=0.0,
                     radial_segments=8, max_vertices=None, max_faces=None):
    """Create capped bark tubes and a low-poly crown for the botany skeleton.

    Mesh vertex and face budgets are checked before any mesh arrays are
    allocated. ``parents`` retains generator parent indices, and branch meshes
    use stable ``branch-N`` identities.
    """
    sides = _integer(radial_segments, 'radial_segments', 3, 64)
    vertex_limit = DEFAULT_LIMITS['vertices'] if max_vertices is None else _integer(
        max_vertices, 'max_vertices', 1, DEFAULT_LIMITS['vertices'])
    face_limit = DEFAULT_LIMITS['triangles'] if max_faces is None else _integer(
        max_faces, 'max_faces', 1, DEFAULT_LIMITS['triangles'])
    segments = grow_tree(seed=seed, depth=depth, branching=branching,
                         segment_budget=segment_budget, length=length, radius=radius,
                         length_scale=length_scale, variation=variation,
                         branch_angle=branch_angle, radius_power=radius_power,
                         bias=bias, bias_strength=bias_strength)
    children = [False] * len(segments)
    for segment in segments[1:]:
        children[segment.parent] = True
    terminal_count = sum(not value for value in children)
    vertex_count = len(segments) * sides * 2 + terminal_count * 6
    face_count = len(segments) * (sides + 2) + terminal_count * 8
    require(vertex_count <= vertex_limit, 'RIG_LIMIT_VERTICES',
            'Tree mesh vertex budget exceeded before allocation.', observed=vertex_count)
    require(face_count <= face_limit, 'RIG_LIMIT_TRIANGLES',
            'Tree mesh face budget exceeded before allocation.', observed=face_count)

    materials = [
        dict(name='Bark', pbrMetallicRoughness=dict(
            baseColorFactor=[0.28, 0.12, 0.045, 1.0], metallicFactor=0.0, roughnessFactor=0.85)),
        dict(name='Crown', pbrMetallicRoughness=dict(
            baseColorFactor=[0.12, 0.42, 0.13, 1.0], metallicFactor=0.0, roughnessFactor=0.8)),
    ]
    meshes = []
    for index, segment in enumerate(segments):
        positions, faces = _tube(segment, sides)
        editable = editable_mesh(positions, faces, name=f'Branch {index}',
                                 mesh_id=f'branch-{index}', normal_mode='smooth')
        editable.mesh.material = 0
        meshes.append(editable.mesh)
    for index, (segment, has_children) in enumerate(zip(segments, children)):
        if has_children:
            continue
        span = math.dist(segment.start, segment.end)
        crown_radius = max(segment.radius * 2.4, span * 0.11)
        positions, faces = _crown(segment.end, crown_radius)
        editable = editable_mesh(positions, faces, name=f'Crown {index}',
                                 mesh_id=f'crown-{index}', normal_mode='smooth')
        editable.mesh.material = 1
        meshes.append(editable.mesh)
    geometry = Geometry(meshes, materials)
    validate_geometry(geometry)
    return TreeAsset(segments, geometry,
                     tuple(f'branch-{index}' for index in range(len(segments))),
                     tuple(segment.parent for segment in segments))
