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
    # Preserve integer offsets beyond the precision of a binary64 float.
    return int(value) if isinstance(value, Integral) else float(value)


def _limit(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _integer_grid(points, radius):
    """Use one exact scale for face normals, centroids and disk comparisons."""
    # Float denominators are powers of two. A further factor of three
    # makes every triangle centroid integral in the same units.
    denominator = radius.as_integer_ratio()[1]
    for point in points:
        for value in point:
            denominator = max(denominator, value.as_integer_ratio()[1])
    scale = 3 * denominator

    def units(value):
        numerator, divisor = value.as_integer_ratio()
        return numerator * (scale // divisor)

    return [(units(x), units(y), units(z)) for x, y, z in points], units(radius), scale


def _near_projection(point, triangle, radius):
    """Test a closed disk against a projected triangle on the integer grid."""
    x, z = point
    radius2 = radius * radius
    signs = []
    for (ax, az), (bx, bz) in zip(triangle, triangle[1:] + triangle[:1]):
        dx, dz = bx - ax, bz - az
        px, pz = x - ax, z - az
        # Each vertex is visited once, including collapsed edge endpoints.
        if px * px + pz * pz <= radius2:
            return True
        cross = dx * pz - dz * px
        signs.append(cross)
        length2 = dx * dx + dz * dz
        if 0 < px * dx + pz * dz < length2 and cross * cross <= radius2 * length2:
            return True
    # Boundary contacts were handled above. Strict signs exclude projections
    # that collapse to a line or point.
    return min(signs) > 0 or max(signs) < 0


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
    grid, grid_radius, scale = _integer_grid(points, radius)
    # Compare squared slopes on the integer grid. Use the complementary
    # angle near vertical so the cosine reaches zero exactly at 90 degrees.
    if angle == 45:
        # The cutoff is exactly unit slope, even if sin and cos round differently.
        sine = cosine = 1
    elif angle < 45:
        radians = math.radians(angle)
        sine, cosine = math.sin(radians), math.cos(radians)
        if radians < math.ulp(1.0):
            # Even conversion to radians can underflow for tiny angles.
            sine = Fraction(angle) * Fraction(math.pi) / 180
    else:
        radians = math.radians(90 - angle)
        sine, cosine = math.cos(radians), math.sin(radians)
    sn, sd = sine.as_integer_ratio()
    cn, cd = cosine.as_integer_ratio()
    sin2, cos2 = (sn * cd) ** 2, (cn * sd) ** 2
    selected = []
    contacts = []
    edges = defaultdict(list)
    for idx, face in enumerate(faces):
        a, b, c = (grid[i] for i in face)
        u = tuple(b[i] - a[i] for i in range(3))
        v = tuple(c[i] - a[i] for i in range(3))
        n = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
        if not any(n):
            raise ValueError('degenerate triangle')
        nx, ny, nz = n
        if ny < 0 and (nx * nx + nz * nz) * cos2 < ny * ny * sin2:
            selected.append(idx)
            if min(points[i][1] for i in face) <= plate:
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
    projected = [(x, z) for x, _, z in grid]
    sites = []
    for idx in candidates:
        # Exact height arithmetic preserves flat faces and lets the comparison
        # round upward, so a touching surface cannot be skipped by rounding.
        height = Fraction(sum(grid[i][1] for i in faces[idx]), 3 * scale)
        xz = tuple(sum(projected[i][axis] for i in faces[idx]) // 3 for axis in (0, 1))
        center = (xz[0] / scale, float(height), xz[1] / scale)
        exact_tip = height - Fraction(gap)
        try:
            tip = float(exact_tip)
        except OverflowError:
            tip = -math.inf  # A finite height minus a nonnegative gap.
        tip_upper = tip
        if math.isfinite(tip) and Fraction.from_float(tip) < exact_tip:
            tip_upper = math.nextafter(tip, math.inf)
        blockers = []
        highest = plate
        above_plate = exact_tip > plate
        if above_plate:
            for other, face in enumerate(faces):
                heights = [points[i][1] for i in face]
                high = max(heights)
                if high <= plate or min(heights) > tip_upper:
                    continue
                if _near_projection(xz, [projected[i] for i in face], grid_radius):
                    blockers.append(other)
                    highest = max(highest, high)
        status = 'insufficient_clearance' if not above_plate else ('obstructed' if blockers else 'clear')
        try:
            clearance = float(max(0, exact_tip - Fraction(highest)))
        except OverflowError:
            clearance = math.inf  # Opposite finite heights can span more than a float.
        sites.append({'face': idx, 'position': center, 'tip_y': tip,
                      'clearance': clearance, 'status': status,
                      'blocking_faces': blockers})
    return {'clusters': clusters, 'buildplate_faces': contacts, 'sites': sites}
