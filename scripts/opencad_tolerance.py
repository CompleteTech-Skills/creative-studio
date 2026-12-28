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
from rig_mesh_precision import exact_coordinates


_MAX_INTERSECTIONS = 1_000_000


def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def _exact_faces(positions, indices):
    # Binary floating-point denominators are powers of two. A shared grid
    # lets all ray predicates use Python integers, even for translated meshes.
    coords = exact_coordinates(positions)
    units = max(x.denominator for row in coords for x in row)
    vertices = [tuple(int(x * units) for x in row) for row in coords]
    faces = []
    for i, j, k in indices:
        a, b, c = vertices[i], vertices[j], vertices[k]
        ab = tuple(y - x for x, y in zip(a, b))
        ac = tuple(z - x for x, z in zip(a, c))
        faces.append((a, ab, ac, _cross(ab, ac)))
    return vertices, faces, units


def _first_hit(source, faces):
    """Find the nearest forward triangle using exact barycentric signs."""
    a, ab, ac, normal = faces[source]
    # Scale offsets by three to keep the source centroid integral.
    origin = tuple(3*x + y + z for x, y, z in zip(a, ab, ac))
    inward = tuple(-x for x in normal)
    hit = nearest = None
    for index, (vertex, edge1, edge2, target_normal) in enumerate(faces):
        projection = _dot(inward, target_normal)
        if index == source or not projection:
            continue
        offset = (3*vertex[0] - origin[0], 3*vertex[1] - origin[1], 3*vertex[2] - origin[2])
        gap = _dot(offset, target_normal)
        if gap and (gap < 0) != (projection < 0):
            continue
        # The signed areas opposite B and C share denominator 3*projection.
        # Include exact edge contacts so a coplanar seam remains measurable.
        area = _cross(inward, offset)
        u, v = -_dot(area, edge2), _dot(area, edge1)
        w = 3*projection - u - v
        if min(u, v, w) < 0 < max(u, v, w):
            continue
        factor = Fraction(gap, 3*projection)
        if nearest is None or factor < nearest:
            nearest, hit = factor, index
    if hit is None:
        return None, None
    return hit, nearest**2 * _dot(inward, inward)


def _unit_direction(vector):
    # Scale each nonzero integer vector independently before taking its norm.
    scale = max(map(abs, vector))
    scaled = [x / scale for x in vector]
    length = math.hypot(*scaled)
    return [x / length for x in scaled]


def _contact_normals(faces):
    """Build face and inward edge normals on the exact grid before rounding."""
    normals, inward = [], []
    for _, ab, ac, normal in faces:
        bc = tuple(c - b for b, c in zip(ab, ac))
        ca = tuple(-x for x in ac)
        normals.append(_unit_direction(normal))
        inward.append([_unit_direction(_cross(normal, edge)) for edge in (ab, bc, ca)])
    return np.array(normals), np.array(inward)


def _possible_contact(origin, contact, triangles, normals, inward, eps):
    """Clip the whole segment against each supplied triangle within eps."""
    if not len(triangles):
        return False
    # A shallow crossing can occur anywhere before the first reliable hit.
    # Intersect the allowed segment fractions for the two sides of the
    # plane tolerance band and the three inward-facing edge half-spaces.
    lower = np.zeros(len(triangles))
    upper = np.ones(len(triangles))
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
    indices = inverse.reshape(-1, 3)
    vertices, faces, units = _exact_faces(positions, indices)
    # Use the same exact differences and normals for the floating-point
    # contact check. Scale before conversion so large offsets cancel first.
    local = [tuple(x - y for x, y in zip(row, vertices[0])) for row in vertices]
    extent = max(abs(x) for row in local for x in row)
    points = np.array([[x / extent for x in row] for row in local])[indices]
    normals, inward = _contact_normals(faces)
    centers = points.mean(axis=1)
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
    mm_per_unit_squared = Fraction(1000, units)**2
    for source in range(count):
        hit, grid_squared = _first_hit(source, faces)
        if hit is None:
            unresolved.append(dict(source_face=source, reason='no forward hit'))
            continue
        distance = math.sqrt(grid_squared / extent**2)
        if distance <= eps:
            unresolved.append(dict(source_face=source, reason='ambiguous near-origin hit', hit_face=hit))
            continue
        direction = -normals[source]
        projections = normals @ normals[source]
        if abs(projections[hit]) <= eps:
            unresolved.append(dict(source_face=source, reason='ambiguous first hit'))
            continue
        if projections[hit] > 0:
            unresolved.append(dict(source_face=source, reason='first hit is not opposing', hit_face=hit))
            continue
        # At a grazing edge, a shallow face amplifies spatial roundoff into
        # a much larger ray-distance error. Check the segment against every
        # non-opposing face, even if its ray intersection missed the edge.
        # Opposing faces on a coplanar seam still count as one crossing.
        # Extend only the ambiguity check by the plane tolerance projected
        # along the ray. The measured distance stays at the original hit.
        uncertainty = eps / abs(projections[hit])
        contact = centers[source] + (distance + uncertainty) * direction
        ambiguous = projections >= -eps
        ambiguous[source] = False
        if _possible_contact(centers[source], contact, points[ambiguous],
                             normals[ambiguous], inward[ambiguous], eps):
            unresolved.append(dict(source_face=source, reason='ambiguous first hit'))
            continue
        squared = grid_squared * mm_per_unit_squared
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
