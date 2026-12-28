"""Visualize paired native mesh displacement, not clearance or collision.

Inputs are single-mesh Geometry objects in meters with corresponding vertex
indices and identical ordered triangles. Reference normals are caller-supplied
unit vectors in the same frame. Colors interpolate in linear RGBA from blue
at -scale through explicit white at zero to red at +scale. Values outside the
fixed scale are clipped; reported saturation counts include only values beyond
it. A neutral unlit material displays the colors independently of the source
material; viewer support and color management can alter appearance. No sampling,
contact test, datum splitting, or CAD generation is performed.
"""
from copy import deepcopy
from fractions import Fraction
import math

import numpy as np

from rig_models import validate_geometry
from model3d_interchange import export_mesh


def _scale_float64(value):
    # A mixed NumPy integer/float comparison can round both operands.
    if isinstance(value, np.integer) and value.dtype.kind in 'iu':
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise ValueError('scale_m must be a finite positive number')
    try:
        scale = float(value)
    except OverflowError as exc:
        raise ValueError('scale_m exceeds float64 range') from exc
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('scale_m must be a finite positive number')
    if scale.as_integer_ratio() != value.as_integer_ratio():
        raise ValueError('scale_m loses precision in float64')
    return scale


def _positions_float64(positions):
    kind = positions.dtype.kind
    if kind not in 'iuf':
        raise ValueError('positions must contain real numeric coordinates')
    if kind in 'iu' and (np.any(positions > 2**53) or
                         (kind == 'i' and np.any(positions < -(2**53)))):
        raise ValueError('integer coordinates exceed exact float64 precision')
    converted = np.asarray(positions, dtype=np.float64)
    if kind == 'f' and positions.itemsize > converted.itemsize:
        if not np.array_equal(positions, converted.astype(positions.dtype)):
            raise ValueError('floating coordinates lose precision in float64')
    return converted


def _project_displacements(start, end, normals, scale):
    # Even exact float64 coordinates can lose the whole normal component
    # when large tangential terms cancel. Keep all three terms exact until
    # the final conversion, including the comparison with the scale.
    limit = Fraction(scale)
    signed = np.empty(len(start))
    t = np.empty(len(start))
    negative = positive = 0
    for i, (a, b, normal) in enumerate(zip(start, end, normals)):
        value = sum((Fraction(float(y)) - Fraction(float(x))) * Fraction(*n.as_integer_ratio())
                    for x, y, n in zip(a, b, normal) if n and x != y)
        try:
            signed[i] = float(value)
        except OverflowError as exc:
            raise ValueError('displacements must be finite') from exc
        if value and signed[i] == 0:
            raise ValueError('displacement would underflow float64')
        if value < -limit:
            negative += 1
            t[i] = -1
        elif value > limit:
            positive += 1
            t[i] = 1
        else:
            t[i] = float(value / limit)
    return signed, t, negative, positive


def visualize_deviation(nominal, perturbed, reference_normals, *, scale_m):
    """Return (independent colored Geometry, displacement report).

    The signed value is dot(perturbed - nominal, reference normal), in meters.
    Positions must be real and convertible to float64 without rounding.
    scale_m must be positive, finite and exactly representable as float64.
    Nonzero projections that round to zero in float64 are rejected.
    Both meshes must have zero default morph weights because we measure base positions.
    Normals must have integer or floating dtype and unit length within 1e-6.
    The caller is responsible for correspondence and the choice of normals.
    """
    scale = _scale_float64(scale_m)
    validate_geometry(nominal)
    validate_geometry(perturbed)
    if len(nominal.meshes) != 1 or len(perturbed.meshes) != 1:
        raise ValueError('exactly one mesh per geometry is required')
    a, b = nominal.meshes[0], perturbed.meshes[0]
    if any(a.morph_defaults.values()) or any(b.morph_defaults.values()):
        raise ValueError('both meshes must have zero default morph weights')
    if a.positions.shape != b.positions.shape or not np.array_equal(a.triangles, b.triangles):
        raise ValueError('vertex counts and ordered triangle connectivity must match')
    try:
        normals = np.asarray(reference_normals)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('reference normals must be finite unit vectors') from exc
    if normals.dtype.kind not in 'iuf':
        raise ValueError('reference normals must have a real numeric dtype')
    normals = normals.astype(np.result_type(normals.dtype, np.float64), copy=False)
    if normals.shape != a.positions.shape or not np.isfinite(normals).all():
        raise ValueError('reference normals must match vertices and be finite')
    with np.errstate(over='ignore', invalid='ignore'):
        lengths = np.linalg.norm(normals, axis=1)
    if not np.all(np.isfinite(lengths) & (np.abs(lengths - 1) <= 1e-6)):
        raise ValueError('reference normals must be unit vectors')
    signed, t, negative, positive = _project_displacements(
        _positions_float64(a.positions), _positions_float64(b.positions), normals, scale)
    colors = np.ones((len(t), 4), dtype=np.float64)
    colors[:, 0] = 1 + np.minimum(t, 0)
    colors[:, 1] = 1 - np.abs(t)
    colors[:, 2] = 1 - np.maximum(t, 0)
    result = deepcopy(perturbed)
    result.meshes[0].material = len(result.materials)
    result.materials.append({
        'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1],
                                 'metallicFactor': 0, 'roughnessFactor': 1},
        'extensions': {'KHR_materials_unlit': {}},
        'doubleSided': True,
    })
    result.meshes[0].attributes['COLOR_0'] = colors
    validate_geometry(result)
    return result, dict(minimum_m=float(np.min(signed)), maximum_m=float(np.max(signed)),
                        negative_saturated=negative, positive_saturated=positive, scale_m=scale)


def export_deviation(nominal, perturbed, reference_normals, destination, *, scale_m):
    """Publish a validated colored GLB in a new directory and return the report."""
    geometry, report = visualize_deviation(nominal, perturbed, reference_normals, scale_m=scale_m)
    export_mesh(geometry, destination, format='glb')
    return report
