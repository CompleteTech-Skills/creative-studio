"""Bounded, additive position sculpting on a native fixed-topology mesh.

Deltas are local-coordinate distances, limited to 1000 per component; strengths
are in [-2, 2], matching native morph weights. Morph targets hold unscaled
layer deltas and their default weights are the layer strengths. Baked position
edits recompute existing normals and discard stale tangents. Morph targets are
position-only, so consumers must recompute shading for deformed surfaces.
"""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from rig_geometry import vertex_normals
from rig_models import Mesh

MAX_DELTA = 1000.0
MAX_LAYERS = 256


@dataclass
class SculptLayer:
    name: str
    deltas: object
    strength: float = 1.0


def _positions(mesh):
    if not isinstance(mesh, Mesh):
        raise ValueError('Expected a native Mesh.')
    positions = np.asarray(mesh.positions)
    if (positions.ndim != 2 or positions.shape[1:] != (3,) or not len(positions)
            or positions.dtype.kind not in 'fiu' or not np.isfinite(positions).all()):
        raise ValueError('Mesh positions must be finite XYZ vertices.')
    return positions


def _vector(value, name):
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(name + ' must be finite XYZ.') from exc
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(name + ' must be finite XYZ.')
    return result


def _validated(mesh, layers):
    positions = _positions(mesh)
    layers = list(layers)
    if len(layers) > MAX_LAYERS:
        raise ValueError('Too many sculpt layers.')
    seen = set()
    result = []
    for layer in layers:
        if (not isinstance(layer, SculptLayer) or not isinstance(layer.name, str)
                or not layer.name.strip() or len(layer.name) > 128 or layer.name in seen):
            raise ValueError('Layers require distinct, nonempty names of at most 128 characters.')
        seen.add(layer.name)
        try:
            strength = float(layer.strength)
            delta = np.asarray(layer.deltas, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('Invalid sculpt values.') from exc
        if (not np.isfinite(strength) or abs(strength) > 2 or delta.shape != positions.shape
                or not np.isfinite(delta).all() or np.any(np.abs(delta) > MAX_DELTA)):
            raise ValueError('Sculpt deltas or strength are outside their bounds or topology.')
        result.append((layer.name, delta, strength))
    return positions, result


def compose(mesh, layers):
    """Return independent composed positions; zero strengths preserve base bits."""
    positions, layers = _validated(mesh, layers)
    if all(strength == 0 for _, _, strength in layers):
        return positions.copy()
    result = positions.astype(float, copy=True)
    for _, delta, strength in layers:
        if strength:
            result += delta * strength
    if not np.isfinite(result).all():
        raise ValueError('Composition produced nonfinite positions.')
    return result


def bake_mesh(mesh, layers):
    """Return a deep copy with composed positions and updated normal shading."""
    positions = compose(mesh, layers)
    result = deepcopy(mesh)
    result.positions = positions
    if not np.array_equal(positions, mesh.positions):
        if 'NORMAL' in result.attributes:
            result.attributes['NORMAL'] = vertex_normals(positions, result.triangles)
        result.attributes.pop('TANGENT', None)
    return result


def bake_morphs(mesh, layers):
    """Return a deep copy with one position morph per layer; collisions fail."""
    _, layers = _validated(mesh, layers)
    if any(name in mesh.morphs or name in mesh.morph_defaults for name, _, _ in layers):
        raise ValueError('Sculpt layer collides with an existing morph name.')
    result = deepcopy(mesh)
    for name, delta, strength in layers:
        result.morphs[name] = {'POSITION': delta.copy()}
        result.morph_defaults[name] = strength
    return result


def grab(mesh, center, radius, displacement, *, mirror=False):
    """Return radial linear-falloff deltas evaluated on base positions.

    Mirroring reflects the center and X displacement. Where both strokes
    overlap, their contributions are averaged; elsewhere the single contribution
    is used. On the exact X=0 plane, X displacement is always zero in mirror
    mode, while the Y/Z contribution follows the same averaging rule.
    """
    positions = _positions(mesh).astype(float, copy=False)
    center = _vector(center, 'Center')
    displacement = _vector(displacement, 'Displacement')
    try:
        radius = float(radius)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Radius must be finite and positive.') from exc
    if (not np.isfinite(radius) or not 0 < radius <= MAX_DELTA
            or np.any(np.abs(displacement) > MAX_DELTA) or not isinstance(mirror, bool)):
        raise ValueError('Invalid brush radius, displacement or mirror setting.')
    def falloff(point):
        return np.maximum(0., 1. - np.linalg.norm(positions - point, axis=1) / radius)
    first = falloff(center)
    result = first[:, None] * displacement
    if mirror:
        reflection = np.array([-1., 1., 1.])
        second = falloff(center * reflection)
        result += second[:, None] * (displacement * reflection)
        result[(first > 0) & (second > 0)] *= .5
        result[positions[:, 0] == 0, 0] = 0.
    if not np.isfinite(result).all():
        raise ValueError('Brush produced nonfinite deltas.')
    return result
