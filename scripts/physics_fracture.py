"""Prepare deterministic, mass-balanced rigid fragments from convex geometry.

This module prepares physical inputs only. It does not activate fragments or
execute a solver, and authored velocities are not measured break evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence

import numpy as np

from rig_models import Mesh
from vfx_particle_mesh import MAX_SEEDS, fracture_convex

MAX_OUTPUT_FACES = 200_000
MAX_OUTPUT_VERTICES = 100_000
_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$')


def _positive_finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f'{name} must be a finite positive number.')
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f'{name} must be a finite positive number.')
    return result


def _volume_and_center(mesh):
    """Compute signed tetrahedral volume and centroid from closed triangles."""
    vertices = np.asarray(mesh.positions, dtype=np.float64)
    triangles = np.asarray(mesh.triangles, dtype=np.int64)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4
            or triangles.ndim != 2 or triangles.shape[1] != 3 or len(triangles) < 4
            or not np.isfinite(vertices).all() or triangles.min(initial=0) < 0
            or triangles.max(initial=-1) >= len(vertices)):
        raise ValueError('Fracture output is not a bounded closed triangle mesh.')
    # Use a nearby reference point to reduce cancellation for translated inputs.
    origin = vertices[0]
    a, b, c = (vertices[triangles[:, i]] - origin for i in range(3))
    six_volumes = np.einsum('ij,ij->i', a, np.cross(b, c))
    total6 = math.fsum(float(v) for v in six_volumes)
    scale = max(float(np.ptp(vertices, axis=0).max()), np.finfo(float).tiny)
    if not math.isfinite(total6) or total6 <= 1e-15 * scale**3:
        raise ValueError('Fracture output has degenerate or inward volume.')
    volume = total6 / 6.0
    relative_triangles = vertices[triangles] - origin
    weighted_offset = np.sum(six_volumes[:, None] * relative_triangles.sum(axis=1), axis=0)
    center = origin + weighted_offset / (4.0 * total6)
    if not math.isfinite(volume) or not np.isfinite(center).all():
        raise ValueError('Fracture output mass properties are not finite.')
    return volume, center


def _velocity_vector(value):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError('Initial velocities must be finite 3-vectors in meters per second.')
    return [float(x) for x in array]


def prepare_fracture(mesh: Mesh, seeds: Sequence, *, source_id: str, total_mass: float,
                     initial_velocities: Sequence | None = None, impulse: float = 0.0,
                     budgets: Mapping | None = None) -> dict:
    """Return mass-balanced prefractured rigid inputs, preserving seed order.

    Geometry and seeds use meters. ``initial_velocities`` are authored m/s
    values, independent of break evidence; omitted values use the helper's
    deterministic impulse-derived velocities. Optional budget keys are
    ``fragments``, ``vertices`` and ``triangles``.
    """
    if not isinstance(source_id, str) or not _ID.fullmatch(source_id):
        raise ValueError('source_id must be a portable physics identifier.')
    mass = _positive_finite(total_mass, 'total_mass')
    if (isinstance(impulse, bool) or not isinstance(impulse, (int, float, np.number))
            or not math.isfinite(float(impulse)) or float(impulse) < 0):
        raise ValueError('impulse must be a finite nonnegative number.')
    if budgets is not None and not isinstance(budgets, Mapping):
        raise ValueError('budgets must be a mapping.')
    if budgets is not None and 'fragments' in budgets:
        fragment_budget = budgets['fragments']
        if isinstance(fragment_budget, bool) or not isinstance(fragment_budget, int) or fragment_budget < 0:
            raise ValueError('budget fragments must be a nonnegative integer.')
        if fragment_budget == 0 or (isinstance(seeds, Sequence) and len(seeds) > fragment_budget):
            raise ValueError('Fracture exceeds the fragment budget.')
    pieces = fracture_convex(mesh, seeds, impulse=float(impulse))
    if not pieces:
        raise ValueError('At least one fragment is required.')
    if initial_velocities is None:
        velocities = [_velocity_vector(piece.velocity) for piece in pieces]
    else:
        if not isinstance(initial_velocities, Sequence) or len(initial_velocities) != len(pieces):
            raise ValueError('initial_velocities must contain one vector per seed.')
        velocities = [_velocity_vector(v) for v in initial_velocities]

    limits = {'fragments': MAX_SEEDS, 'vertices': MAX_OUTPUT_VERTICES, 'triangles': MAX_OUTPUT_FACES}
    if budgets:
        for key in limits:
            value = budgets.get(key, limits[key])
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f'budget {key} must be a nonnegative integer.')
            limits[key] = min(value, limits[key])
    if len(pieces) > limits['fragments']:
        raise ValueError('Fracture exceeds the fragment budget.')
    measured = [_volume_and_center(piece.mesh) for piece in pieces]
    total_volume = math.fsum(volume for volume, _ in measured)
    if not math.isfinite(total_volume) or total_volume <= 0:
        raise ValueError('Fracture produced no positive volume.')
    total_vertices = sum(len(piece.mesh.positions) for piece in pieces)
    total_triangles = sum(len(piece.mesh.triangles) for piece in pieces)
    if total_vertices > limits['vertices'] or total_triangles > limits['triangles']:
        raise ValueError('Fracture exceeds the geometry budget.')

    fragments = []
    for index, (piece, (volume, center)) in enumerate(zip(pieces, measured)):
        source_vertices = np.asarray(piece.mesh.positions, dtype=np.float64)
        source_triangles = np.asarray(piece.mesh.triangles, dtype=np.int64)
        local_positions = source_vertices - center
        local_mesh = Mesh(piece.mesh.id, local_positions, source_triangles.copy())
        payload = json.dumps({'source': source_id, 'seed_index': index,
                              'vertices': source_vertices.tolist(), 'triangles': source_triangles.tolist()},
                             separators=(',', ':'), sort_keys=True, allow_nan=False).encode('utf-8')
        source_key = hashlib.sha256(source_id.encode('utf-8')).hexdigest()[:16]
        fragment_id = f'fragment:{source_key}:{index}:{hashlib.sha256(payload).hexdigest()[:16]}'
        fragments.append({
            'id': fragment_id,
            'seed_index': index,
            'mesh': local_mesh,
            'placement_transform': {'translation': [float(x) for x in center],
                                    'rotation': [0.0, 0.0, 0.0, 1.0]},
            'volume': volume,
            'mass': mass * (volume / total_volume),
            'center_of_mass': [0.0, 0.0, 0.0],
            'source_center_of_mass': [float(x) for x in center],
            'initial_linear_velocity': velocities[index],
            'break_evidence': None,
            'collider': {'type': 'convex-hull', 'source': source_id,
                         'vertices': [[float(x) for x in row] for row in local_positions],
                         'triangles': [[int(x) for x in row] for row in source_triangles]},
        })
    fragments[-1]['mass'] = mass - math.fsum(fragment['mass'] for fragment in fragments[:-1])
    if any(not math.isfinite(fragment['mass']) or fragment['mass'] <= 0 for fragment in fragments):
        raise ValueError('Volume allocation produced a nonpositive or nonfinite fragment mass.')
    ids = [fragment['id'] for fragment in fragments]
    return {'source_id': source_id, 'fragments': fragments,
            'source_to_fragments': [{'source': source_id, 'fragments': ids}]}
