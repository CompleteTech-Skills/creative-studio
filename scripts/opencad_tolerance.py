"""Sampled wall thickness for canonical indexed meshes in meters.

This estimator accepts one closed, consistently outward-wound shell with
positive signed volume. It assumes that shell bounds an embedded solid: the
manifold check does not detect self-intersections, nested cavities or overlaps.
Those geometries, and multiple shells, are not supported. One centroid per
triangle is cast inward; only the first surface hit with an opposing normal is
measured. Missing, tangent or non-opposing hits are unresolved. Floating-point
intersection tolerances can also leave very small features unresolved.

Samples are not a global minimum or a manufacturing certification.
"""
import math
import numbers
from decimal import Context, Decimal, localcontext
from fractions import Fraction

import numpy as np

from opencad_manifold import solid_measure_report
from rig_mesh_precision import exact_coordinates, exact_cross


_MAX_INTERSECTIONS = 1_000_000


def _hit_squared_mm(source, target):
    """Recompute the selected centroid-to-plane distance in input precision."""
    inward = [-x for x in exact_cross(source)]
    normal = exact_cross(target)
    projection = sum(a * b for a, b in zip(inward, normal))
    # Three times the displacement from the centroid to a target vertex.
    vertex, = exact_coordinates(target[:1])
    offset = [3 * x - sum(axis) for x, axis in zip(vertex, zip(*exact_coordinates(source)))]
    gap = sum(a * b for a, b in zip(offset, normal))
    if projection <= 0 or gap <= 0:
        return None
    # The ray uses an unnormalized normal. Squaring keeps its length exact.
    factor = Fraction(1000 * gap, 3 * projection)
    return factor**2 * sum(x * x for x in inward)


def _possible_contact(origin, contact, triangles, normals, eps):
    """Clip the whole segment against each supplied triangle within eps."""
    if not len(triangles):
        return False
    # A shallow crossing can occur anywhere before the first reliable hit.
    # Intersect the allowed segment fractions for the two sides of the
    # plane tolerance band and the three inward-facing edge half-spaces.
    lower = np.zeros(len(triangles))
    upper = np.ones(len(triangles))
    edges = np.roll(triangles, -1, axis=1) - triangles
    inward = np.cross(normals[:, None], edges)
    inward /= np.linalg.norm(inward, axis=2, keepdims=True)
    planes = [(triangles[:, 0], normals), (triangles[:, 0], -normals)]
    planes.extend((triangles[:, i], inward[:, i]) for i in range(3))
    for point, normal in planes:
        start = np.einsum('ij,ij->i', origin - point, normal) + eps
        end = np.einsum('ij,ij->i', contact - point, normal) + eps
        # Only divide for a change of side, where the fraction is in [0, 1].
        entering = (start < 0) & (end >= 0)
        leaving = (start >= 0) & (end < 0)
        fraction = np.divide(start, start - end, where=entering | leaving,
                             out=np.zeros_like(start))
        lower[(start < 0) & (end < 0)] = np.inf
        lower[entering] = np.maximum(lower[entering], fraction[entering])
        upper[leaving] = np.minimum(upper[leaving], fraction[leaving])
    return np.any(lower <= upper)


def wall_thickness_report(mesh, min_wall_mm=1.2, *, max_intersections=_MAX_INTERSECTIONS):
    """Measure one deterministic inward ray per face, returning millimeters.

    Face IDs index the original triangle array. A violation is a resolved
    sample strictly below min_wall_mm before rounding for display.
    Unresolved samples are listed separately.
    Neither an empty violations list nor a sampled minimum certifies a solid.
    The work budget counts every source-face/target-face intersection, including
    self pairs, and is checked before topology analysis or ray arrays are made.
    """
    if (isinstance(min_wall_mm, (bool, np.bool_)) or not isinstance(min_wall_mm, numbers.Real)
            or not math.isfinite(min_wall_mm) or min_wall_mm <= 0):
        raise ValueError('min_wall_mm must be finite and positive')
    if (isinstance(max_intersections, bool) or not isinstance(max_intersections, int)
            or not 0 < max_intersections <= _MAX_INTERSECTIONS):
        raise ValueError('invalid intersection work budget')
    try:
        count = len(mesh.triangles)
    except (AttributeError, TypeError):
        raise ValueError('expected an indexed mesh') from None
    if count * count > max_intersections:
        raise ValueError('intersection work budget exceeded')

    solid = solid_measure_report(mesh)
    parts = solid['components']
    if len(parts) != 1 or parts[0]['signed_volume_m3'] is None:
        raise ValueError('mesh is not a suitable single closed manifold shell')
    if parts[0]['signed_volume_m3'] <= 0:
        raise ValueError('shell must have outward winding and positive volume')

    # Normalize to a local unit box to make numerical tolerances scale-relative.
    vertex_ids, inverse = np.unique(mesh.triangles, return_inverse=True)
    positions = np.asarray(mesh.positions)[vertex_ids]
    # Python integers avoid overflow as well as rounding when subtracting
    # large signed or unsigned coordinates. Keep wider floats until after
    # subtraction, too.
    if np.issubdtype(positions.dtype, np.integer):
        positions = positions.astype(object)
    else:
        positions = positions.astype(np.result_type(positions.dtype, np.float64))
    local = np.asarray(positions - positions[0], dtype=np.float64)
    scale = float(np.max(np.abs(local)))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('mesh scale is not suitable for ray casting')
    points = (local / scale)[inverse.reshape(-1, 3)]
    edge1 = points[:, 1] - points[:, 0]
    edge2 = points[:, 2] - points[:, 0]
    normals = np.cross(edge1, edge2)
    lengths = np.linalg.norm(normals, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths == 0):
        raise ValueError('mesh faces are not suitable for ray casting')
    normals /= lengths[:, None]
    centers = points[:, 0] + (edge1 + edge2) / 3
    samples, unresolved, violations = [], [], []
    if isinstance(min_wall_mm, numbers.Integral):
        limit = int(min_wall_mm)
    elif hasattr(min_wall_mm, 'as_integer_ratio'):
        limit = Fraction(*min_wall_mm.as_integer_ratio())
    else:
        limit = Fraction(float(min_wall_mm))
    limit_squared = limit**2
    minimum = minimum_squared = None
    eps = 1e-12
    for source in range(count):
        direction = -normals[source]
        pvec = np.cross(direction, edge2)
        det = np.einsum('ij,ij->i', edge1, pvec)
        valid = np.abs(det) > eps * lengths
        inv = np.zeros(count)
        inv[valid] = 1 / det[valid]
        tvec = centers[source] - points[:, 0]
        u = np.einsum('ij,ij->i', tvec, pvec) * inv
        qvec = np.cross(tvec, edge1)
        v = np.einsum('j,ij->i', direction, qvec) * inv
        distance = np.einsum('ij,ij->i', edge2, qvec) * inv
        valid &= (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps) & (distance >= -eps)
        valid[source] = False
        near = np.flatnonzero(valid & (distance <= eps))
        if len(near):
            unresolved.append(dict(source_face=source, reason='ambiguous near-origin hit',
                                   hit_face=int(near[0])))
            continue
        candidates = np.flatnonzero(valid)
        if not len(candidates):
            unresolved.append(dict(source_face=source, reason='no forward hit'))
            continue
        hit = int(candidates[np.argmin(distance[candidates])])
        projections = normals @ normals[source]
        if projections[hit] >= -eps:
            unresolved.append(dict(source_face=source, reason='first hit is not opposing', hit_face=hit))
            continue
        # At a grazing edge, a shallow face amplifies spatial roundoff into
        # a much larger ray-distance error. Check the segment against every
        # non-opposing face, even if its ray intersection missed the edge.
        # Opposing faces on a coplanar seam still count as one crossing.
        # Extend only the ambiguity check by the plane tolerance projected
        # along the ray. The measured distance stays at the original hit.
        uncertainty = eps / abs(projections[hit])
        contact = centers[source] + (distance[hit] + uncertainty) * direction
        ambiguous = (projections >= -eps) | (np.abs(det) <= eps * lengths)
        ambiguous[source] = False
        if _possible_contact(centers[source], contact, points[ambiguous], normals[ambiguous], eps):
            unresolved.append(dict(source_face=source, reason='ambiguous first hit'))
            continue
        squared = _hit_squared_mm(mesh.positions[mesh.triangles[source]],
                                  mesh.positions[mesh.triangles[hit]])
        if squared is None:
            unresolved.append(dict(source_face=source, reason='ambiguous first hit', hit_face=hit))
            continue
        # Take the root before converting to float to avoid range loss.
        with localcontext(Context(prec=40)):
            thickness = float((Decimal(squared.numerator) / squared.denominator).sqrt())
        if not math.isfinite(thickness) or thickness == 0:
            unresolved.append(dict(source_face=source, reason='distance outside finite range', hit_face=hit))
            continue
        sample = dict(source_face=source, hit_face=hit, thickness_mm=thickness)
        samples.append(sample)
        if minimum_squared is None or squared < minimum_squared:
            minimum, minimum_squared = sample, squared
        if squared < limit_squared:
            violations.append(sample.copy())
    return dict(kind='opencad-sampled-wall-thickness', min_wall_mm=float(min_wall_mm),
                sampled_minimum_mm=minimum['thickness_mm'] if minimum else None,
                minimum_sample=minimum, samples=samples, unresolved_samples=unresolved,
                violations=violations, global_minimum_certified=False)
