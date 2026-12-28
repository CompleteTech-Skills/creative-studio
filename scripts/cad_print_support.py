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
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from numbers import Integral, Rational


_MAX_GRID_BITS = 256 * 1024 * 1024
_MAX_SCALE_BITS = 16384
_MAX_ANGLE_DENOMINATOR_BITS = 4096
_MAX_HEIGHT_DENOMINATOR_BITS = 4096
_MAX_SLOPE_DIGITS = 4096


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (Rational, float)):
        raise ValueError(f'{name} must be a finite rational or float')
    if isinstance(value, Integral):
        value = int(value)
    elif isinstance(value, Rational):
        # Fraction(value) can retain fixed-width integers that overflow later.
        value = Fraction(int(value.numerator), int(value.denominator))
    else:
        value = float(value)
    try:
        if not math.isfinite(value):
            raise ValueError(f'{name} must be finite')
    except OverflowError as exc:
        raise ValueError(f'{name} exceeds float range') from exc
    return value


def _height_parameter(value, name):
    # Explicit heights bypass the grid and recur in exact clearance checks.
    value = _number(value, name)
    if value.as_integer_ratio()[1].bit_length() > _MAX_HEIGHT_DENOMINATOR_BITS:
        raise ValueError(f'{name} precision limit exceeded')
    return value


def _limit(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _extend_grid_denominator(denominator, value, count):
    """Check the common scale against the current grid size before retaining it."""
    # Every magnitude is below 2**1024. Reserve that much headroom for
    # each scaled coordinate and the radius before building any grid rows.
    scale_bits = min(_MAX_SCALE_BITS, _MAX_GRID_BITS // (3 * count + 1) - 1024)
    divisor = value.as_integer_ratio()[1]
    if divisor.bit_length() > scale_bits:
        raise ValueError('grid bit limit exceeded')
    combined = math.lcm(denominator, divisor)
    if (3 * combined).bit_length() > scale_bits:
        raise ValueError('grid bit limit exceeded')
    return combined

def _integer_grid(points, radius, denominator):
    """Use one exact scale for face normals, centroids and disk comparisons."""
    # The factor of three makes every triangle centroid integral.
    scale = 3 * denominator

    def units(value):
        numerator, divisor = value.as_integer_ratio()
        return numerator * (scale // divisor)

    return [(units(x), units(y), units(z)) for x, y, z in points], units(radius), scale


def _atan_inverse(n):
    """Evaluate atan(1/n) by its alternating series at the active precision."""
    term = total = Decimal(1) / n
    k = 1
    while True:
        term /= -n * n
        k += 2
        updated = total + term / k
        if updated == total:
            return total
        total = updated


def _slope_bounds(angle, digits):
    """Bracket tan² with guard digits, evaluating only angles up to pi/4."""
    if digits > _MAX_SLOPE_DIGITS:
        raise ValueError('angle precision limit exceeded')
    with localcontext(Context(prec=digits + 16)):
        # Machin's formula lets pi track the precision needed by the mesh.
        pi = 16 * _atan_inverse(5) - 4 * _atan_inverse(239)
        small = min(angle, 90 - angle)
        x = pi * small.numerator / (180 * small.denominator)
        factor = -x * x
        sine = s = x
        cosine = c = Decimal(1)
        k = 2
        while True:
            s *= factor / (k * (k + 1))
            c *= factor / (k * (k - 1))
            if sine + s == sine and cosine + c == cosine:
                break
            sine += s
            cosine += c
            k += 2
        slope = (sine / cosine if angle < 45 else cosine / sine) ** 2
        margin = slope.scaleb(-digits)
        return Fraction(slope - margin), Fraction(slope + margin)


def _slope_test(angle):
    """Build one strict squared-slope comparison shared by all faces."""
    exact = {0: (0, 1), 30: (1, 3), 45: (1, 1), 60: (3, 1), 90: (1, 0)}
    if angle in exact:
        numerator, denominator = exact[angle]
        return lambda rise, run: rise * denominator < run * numerator

    angle = Fraction(angle)
    digits = 32
    lower, upper = _slope_bounds(angle, digits)

    def below(rise, run):
        nonlocal digits, lower, upper
        # For rational degrees the only rational squared tangents are
        # handled above (cos(2a) = (1 - tan²(a)) / (1 + tan²(a))).
        while True:
            if rise * lower.denominator < run * lower.numerator:
                return True
            if rise * upper.denominator >= run * upper.numerator:
                return False
            digits *= 2
            lower, upper = _slope_bounds(angle, digits)

    return below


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

    Coordinates, angles, gaps and radii accept finite floats and rationals
    within float range. Rational inputs retain their exact values.
    The common grid scale is limited to 16384 bits. The grid budget is
    2**28 bits, charging the scale bit length plus 1024 bits per coordinate
    and radius. The denominators of overhang_deg, tip_gap and an explicit
    buildplate_y may each use up to 4096 bits. Slope comparisons may refine
    to 4096 decimal digits before raising ValueError.
    Faces must be consistently wound; downward means dot(normal, -Y) strictly
    exceeds cos(overhang_deg). Connectivity uses shared indexed edges. The plate
    defaults to the minimum vertex Y. Faces touching it are reported separately
    and never sampled. Each remaining face contributes one centroid candidate;
    exceeding a work limit, including max_vertices, raises ValueError instead
    of silently truncating.
    Each site's ``position`` is the exact centroid as three Fraction values.
    Keep X and Z exact when placing a pillar, since rounding can move it
    into contact with an obstruction. ``tip_y`` and ``clearance`` are float
    approximations. Clearance is the distance from the tip down to the highest
    potentially intersecting surface (or the buildplate), conservatively bounded
    by triangle vertex heights. ``blocking_faces`` identifies all possible intersections.
    """
    max_triangles = _limit(max_triangles, 'max_triangles')
    max_samples = _limit(max_samples, 'max_samples')
    max_checks = _limit(max_checks, 'max_checks')
    max_vertices = _limit(max_vertices, 'max_vertices')
    angle = _number(overhang_deg, 'overhang_deg')
    # Bound the exponent of both tan² and cot² even near the endpoints.
    if angle.as_integer_ratio()[1].bit_length() > _MAX_ANGLE_DENOMINATOR_BITS:
        raise ValueError('angle precision limit exceeded')
    gap = _height_parameter(tip_gap, 'tip_gap')
    plate = None if buildplate_y is None else _height_parameter(buildplate_y, 'buildplate_y')
    radius = _number(pillar_radius, 'pillar_radius')
    if not 0 <= angle <= 90 or gap < 0 or radius < 0:
        raise ValueError('angle must be in [0, 90], gap and radius nonnegative')
    points = []
    denominator = _extend_grid_denominator(1, radius, 0)
    for v in vertices:
        if len(points) >= max_vertices:
            raise ValueError('vertex limit exceeded')
        if len(v) != 3:
            raise ValueError('vertices must have three coordinates')
        row = []
        for x in v:
            value = _number(x, 'coordinate')
            denominator = _extend_grid_denominator(denominator, value, len(points) + 1)
            row.append(value)
        points.append(tuple(row))
    if not points:
        raise ValueError('mesh has no vertices')
    if plate is None:
        plate = min(p[1] for p in points)
    if any(p[1] < plate for p in points):
        raise ValueError('mesh extends below buildplate')
    faces = []
    for face in triangles:
        if len(faces) >= max_triangles:
            raise ValueError('triangle limit exceeded')
        if len(face) != 3 or any(isinstance(i, bool) or not isinstance(i, Integral) or i < 0 or i >= len(points) for i in face):
            raise ValueError('invalid triangle indices')
        faces.append(tuple(int(i) for i in face))
    grid, grid_radius, scale = _integer_grid(points, radius, denominator)
    below_cutoff = _slope_test(angle)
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
        if ny < 0 and below_cutoff(nx * nx + nz * nz, ny * ny):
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
        center = (Fraction(xz[0], scale), height, Fraction(xz[1], scale))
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
