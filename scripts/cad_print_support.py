"""Bounded, conservative support-site analysis for indexed Y-up triangle meshes.

Coordinates, gap and radius share the mesh's units (normally millimetres).
One candidate is sampled at each overhang face centroid. A cylindrical
footprint is checked against every triangle using its XZ projection and its
vertical range. The range test is conservative for sloping faces: an obstruction
may be reported even when the actual surface does not cross the pillar. This is
site selection only, not a collision-certified support mesh or slicer.
"""
import math
from collections import defaultdict
from fractions import Fraction
from numbers import Integral, Real


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    return float(value)


def _limit(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _near_projection(point, triangle, radius):
    """Whether a disk intersects a triangle's XZ projection, including edges."""
    p = (point[0], point[2])
    q = [(v[0], v[2]) for v in triangle]
    signs = []
    best = math.inf
    for a, b in zip(q, q[1:] + q[:1]):
        dx, dz = b[0] - a[0], b[1] - a[1]
        signs.append(dx * (p[1] - a[1]) - dz * (p[0] - a[0]))
        length2 = dx * dx + dz * dz
        t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / length2)) if length2 else 0.0
        best = min(best, (p[0] - a[0] - t * dx) ** 2 + (p[1] - a[1] - t * dz) ** 2)
    area = (q[1][0]-q[0][0])*(q[2][1]-q[0][1]) - (q[1][1]-q[0][1])*(q[2][0]-q[0][0])
    inside = area != 0 and (all(s >= 0 for s in signs) or all(s <= 0 for s in signs))
    return inside or best <= radius * radius


def select_support_sites(vertices, triangles, *, overhang_deg=45, buildplate_y=None,
                         tip_gap=0.0, pillar_radius=0.0, max_triangles=10000,
                         max_samples=1000, max_checks=1000000, max_vertices=30000):
    """Return connected overhang clusters, plate contacts, and candidate sites.

    Faces must be consistently wound; downward means dot(normal, -Y) strictly
    exceeds cos(overhang_deg). Connectivity uses shared indexed edges. The plate
    defaults to the minimum vertex Y. Faces touching it are reported separately
    and never sampled. Each remaining face contributes one centroid candidate;
    exceeding a work limit, including max_vertices, raises ValueError instead
    of silently truncating.
    Clearance is the distance from the tip down to the highest potentially
    intersecting surface (or the buildplate), conservatively bounded by triangle
    vertex heights. ``blocking_faces`` identifies all possible intersections.
    """
    max_triangles = _limit(max_triangles, 'max_triangles')
    max_samples = _limit(max_samples, 'max_samples')
    max_checks = _limit(max_checks, 'max_checks')
    max_vertices = _limit(max_vertices, 'max_vertices')
    angle = _number(overhang_deg, 'overhang_deg')
    gap = _number(tip_gap, 'tip_gap')
    radius = _number(pillar_radius, 'pillar_radius')
    if not 0 <= angle <= 90 or gap < 0 or radius < 0:
        raise ValueError('angle must be in [0, 90], gap and radius nonnegative')
    points = []
    for v in vertices:
        if len(points) >= max_vertices:
            raise ValueError('vertex limit exceeded')
        if len(v) != 3:
            raise ValueError('vertices must have three coordinates')
        points.append(tuple(_number(x, 'coordinate') for x in v))
    if not points:
        raise ValueError('mesh has no vertices')
    plate = min(p[1] for p in points) if buildplate_y is None else _number(buildplate_y, 'buildplate_y')
    if any(p[1] < plate for p in points):
        raise ValueError('mesh extends below buildplate')
    faces = []
    for face in triangles:
        if len(faces) >= max_triangles:
            raise ValueError('triangle limit exceeded')
        if len(face) != 3 or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 or i >= len(points) for i in face):
            raise ValueError('invalid triangle indices')
        faces.append(tuple(int(i) for i in face))
    threshold = math.cos(math.radians(angle))
    selected = []
    contacts = []
    edges = defaultdict(list)
    for idx, face in enumerate(faces):
        a, b, c = (points[i] for i in face)
        u = tuple(b[i] - a[i] for i in range(3))
        v = tuple(c[i] - a[i] for i in range(3))
        n = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
        length = math.hypot(*n)
        if not length:
            raise ValueError('degenerate triangle')
        dot = -n[1] / length
        if dot > threshold:
            selected.append(idx)
            if min(a[1], b[1], c[1]) <= plate:
                contacts.append(idx)
            for x, y in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                edges[tuple(sorted((x, y)))].append(idx)
    neighbors = defaultdict(set)
    for members in edges.values():
        for left, right in zip(members, members[1:]):
            neighbors[left].add(right)
            neighbors[right].add(left)
    remaining = set(selected)
    clusters = []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        stack, cluster = [start], []
        while stack:
            current = stack.pop()
            cluster.append(current)
            found = neighbors[current] & remaining
            remaining.difference_update(found)
            stack.extend(found)
        clusters.append(sorted(cluster))
    contact_set = set(contacts)
    candidates = [i for i in selected if i not in contact_set]
    if len(candidates) > max_samples or len(candidates) * len(faces) > max_checks:
        raise ValueError('sampling work limit exceeded')
    sites = []
    for idx in candidates:
        tri = [points[i] for i in faces[idx]]
        # Exact height arithmetic preserves flat faces and lets the comparison
        # round upward, so a touching surface cannot be skipped by rounding.
        height = sum((Fraction.from_float(p[1]) for p in tri), Fraction()) / 3
        center = (sum(p[0] for p in tri) / 3, float(height),
                  sum(p[2] for p in tri) / 3)
        exact_tip = height - Fraction.from_float(gap)
        try:
            tip = float(exact_tip)
        except OverflowError:
            tip = -math.inf  # A finite height minus a nonnegative gap.
        tip_upper = tip
        if math.isfinite(tip) and Fraction.from_float(tip) < exact_tip:
            tip_upper = math.nextafter(tip, math.inf)
        blockers = []
        highest = plate
        if tip > plate:
            for other, face in enumerate(faces):
                triangle = [points[i] for i in face]
                low, high = min(p[1] for p in triangle), max(p[1] for p in triangle)
                if high > plate and low <= tip_upper and _near_projection(center, triangle, radius):
                    blockers.append(other)
                    highest = max(highest, min(high, tip))
        status = 'insufficient_clearance' if tip <= plate else ('obstructed' if blockers else 'clear')
        sites.append({'face': idx, 'position': center, 'tip_y': tip,
                      'clearance': max(0.0, tip - highest), 'status': status,
                      'blocking_faces': blockers})
    return {'clusters': clusters, 'buildplate_faces': contacts, 'sites': sites}
