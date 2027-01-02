"""Bounded single-mesh collision proxy generation for native model geometry.

The default is a deterministic enclosing axis-aligned box. SciPy's convex hull
is available only when selected explicitly. These helpers do not decompose
assemblies or run a physics simulation.
"""
from __future__ import annotations

import math

import numpy as np

from rig_contracts import merge_limits
from rig_models import Mesh
from physics_contracts import validate_contract
from opencad_manifold import solid_measure_report


MAX_INPUT_POINTS = 100_000
MAX_OUTPUT_VERTICES = 100_000
MAX_OUTPUT_TRIANGLES = 200_000


def _checked_points(mesh, limits):
    if not isinstance(mesh, Mesh):
        raise ValueError('Expected a native Mesh.')
    points = mesh.positions
    if (not isinstance(points, np.ndarray) or points.ndim != 2 or points.shape[1:] != (3,)
            or points.dtype.kind not in 'fiu'):
        raise ValueError('Native positions must be a numeric Nx3 array.')
    count = len(points)
    if count < 4 or count > MAX_INPUT_POINTS or count > limits['vertices']:
        raise ValueError('Input point count is outside the supported bounds.')
    # Check before conversion or construction of any point-sized working arrays.
    if count * (3 * (points.dtype.itemsize + 8) + 96) > limits['memory_bytes']:
        raise ValueError('Input point working set exceeds the memory budget.')
    if points.dtype.kind == 'f' and not np.isfinite(points).all():
        raise ValueError('Native positions must be finite.')
    try:
        converted = points.astype(np.float64, copy=False)
    except (OverflowError, ValueError) as exc:
        raise ValueError('Native positions must fit finite float64 coordinates.') from exc
    if not np.isfinite(converted).all():
        raise ValueError('Native positions must fit finite float64 coordinates.')
    if points.dtype.kind in 'iu' and not np.array_equal(converted.astype(points.dtype), points):
        raise ValueError('Integer positions cannot be represented exactly as float64.')
    return converted


def _orient(points, triangles):
    """Orient triangular faces away from the point-cloud centroid."""
    local = points - points[0]
    center = np.mean(local, axis=0)
    faces = np.asarray(triangles, dtype=np.int64).copy()
    for index, tri in enumerate(faces):
        a, b, c = local[tri]
        normal = np.cross(b - a, c - a)
        if float(np.dot(normal, (a + b + c) / 3 - center)) < 0:
            faces[index, 1], faces[index, 2] = faces[index, 2], faces[index, 1]
    return faces


def _inertia(points):
    low = np.min(points, axis=0)
    high = np.max(points, axis=0)
    size = high - low
    mass = 1.0
    # A clearly labeled uniform solid AABB approximation, independent of the
    # actual hull volume and excluded from the ColliderShape contract.
    diagonal = mass / 12.0 * np.array([size[1]**2 + size[2]**2,
                                      size[0]**2 + size[2]**2,
                                      size[0]**2 + size[1]**2])
    return dict(method='uniform-enclosing-box-approximation',
                assumption='Approximate inertia for a uniform enclosing box with unit mass (1 kg).',
                assumptions=dict(mass_kg=mass, density='uniform; mass normalized to 1 kg',
                                 geometry='axis-aligned enclosing box; approximate'),
                center_of_mass_m=((low + high) / 2).tolist(),
                inertia_tensor_kg_m2=np.diag(diagonal).tolist())


def build_convex_collider(mesh: Mesh, *, method='numpy', limits=None) -> dict:
    """Build one bounded enclosing collider and report its actual method.

    ``method='numpy'`` deterministically emits the enclosing AABB. The optional
    ``method='scipy'`` uses ``scipy.spatial.ConvexHull`` and never silently
    falls back. The result's volume and approximate inertia are measurements,
    kept outside the physics closed-shape schema.
    """
    if method not in ('numpy', 'scipy'):
        raise ValueError("method must be 'numpy' or 'scipy'.")
    limits = merge_limits(limits)
    points = _checked_points(mesh, limits)
    if method == 'numpy':
        low = np.min(points, axis=0)
        high = np.max(points, axis=0)
        if not np.all(high > low):
            raise ValueError('Point set is flat or has zero extent.')
        vertices = np.array([[low[0], low[1], low[2]], [high[0], low[1], low[2]],
                             [high[0], high[1], low[2]], [low[0], high[1], low[2]],
                             [low[0], low[1], high[2]], [high[0], low[1], high[2]],
                             [high[0], high[1], high[2]], [low[0], high[1], high[2]]], dtype=np.float64)
        triangles = np.array([[0, 1, 2], [0, 2, 3], [4, 7, 6], [4, 6, 5],
                              [0, 4, 5], [0, 5, 1], [3, 2, 6], [3, 6, 7],
                              [0, 3, 7], [0, 7, 4], [1, 5, 6], [1, 6, 2]], dtype=np.int64)
        actual_method = 'numpy-aabb'
    else:
        # A triangulated 3-D convex hull has at most 2n-4 faces. Admit only
        # point counts whose worst-case result fits both the schema and caller
        # limits before asking Qhull to allocate its result arrays.
        if 2 * len(points) - 4 > min(MAX_OUTPUT_TRIANGLES, limits['triangles']):
            raise ValueError('Potential convex hull output exceeds configured triangle bounds.')
        try:
            from scipy.spatial import ConvexHull, QhullError
        except ImportError as exc:
            raise ValueError('SciPy convex hull was selected but SciPy is unavailable.') from exc
        if len(points) * 3 * 8 * 12 > limits['memory_bytes']:
            raise ValueError('SciPy hull working set exceeds the memory budget.')
        local = points - points[0]
        scale = float(np.max(np.abs(local)))
        if not math.isfinite(scale) or scale == 0:
            raise ValueError('Point set is flat or has zero extent.')
        try:
            hull = ConvexHull(local / scale)
        except QhullError as exc:
            raise ValueError('Point set has no three-dimensional convex hull.') from exc
        vertex_ids = np.asarray(hull.vertices, dtype=np.int64)
        if len(vertex_ids) > MAX_OUTPUT_VERTICES or len(hull.simplices) > MAX_OUTPUT_TRIANGLES:
            raise ValueError('Convex hull output exceeds supported bounds.')
        vertices = points[vertex_ids].copy()
        remap = np.full(len(points), -1, dtype=np.int64)
        remap[vertex_ids] = np.arange(len(vertex_ids), dtype=np.int64)
        triangles = remap[np.asarray(hull.simplices, dtype=np.int64)]
        actual_method = 'scipy-convex-hull'
    if len(vertices) > MAX_OUTPUT_VERTICES or len(triangles) > MAX_OUTPUT_TRIANGLES:
        raise ValueError('Collider output exceeds supported bounds.')
    if len(vertices) > limits['vertices'] or len(triangles) > limits['triangles']:
        raise ValueError('Collider output exceeds configured geometry limits.')
    triangles = _orient(vertices, triangles)
    result_mesh = Mesh(mesh.id + '_col', vertices, triangles,
                       name=(mesh.name or mesh.id) + '_col')
    measured = solid_measure_report(result_mesh, limits=limits)
    volume = measured['signed_volume_m3']
    if volume is None or volume <= 0:
        raise ValueError('Generated collider is not a positive-volume closed solid.')
    shape = dict(type='convex-hull', source=mesh.id,
                 vertices=vertices.tolist(), triangles=triangles.tolist())
    validate_contract(shape, 'ColliderShape')
    return dict(mesh=result_mesh, shape=shape, method=actual_method,
                volume_m3=volume, inertia_approx=_inertia(vertices))

