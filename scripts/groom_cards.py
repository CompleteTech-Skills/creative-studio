"""Generate unrigged hair-card geometry in canonical +Y-up meters.

``generate_geometry`` accepts a mapping with ``spline`` (``cubic`` or
``catmull-rom``), ``control_points``, ``width_profile``, ``twist_rad``,
``cross_section`` and ``segments``. Cubic is a single four-control Bezier;
Catmull-Rom is uniform, interpolates every control, and duplicates endpoints
for evaluation. Width samples are linearly interpolated at equally spaced
root-to-tip parameters; widths are full ribbon width or tube diameter.
Twist is the total radians applied linearly from root to tip. Sampling is
uniform in spline parameter, not arc length. Tube seams duplicate vertices.
Ribbons allow up to half a turn per segment. For tubes, twist per segment
must be less than one cross-section side angle. Increase segments when a
guide requires finer twist sampling. Float32 intersection checks cover
each strip and its immediate neighbors. Across the entire mesh,
coplanar float32 triangles may share edges or vertices but no surface area.
"""
from __future__ import annotations

import math
import numpy as np

from rig_models import Geometry, Mesh, validate_geometry

MAX_SEGMENTS = 16384
MAX_VERTICES = 1000000


def _unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length <= 1e-12:
        raise ValueError('Guide has an unusable tangent or degenerate geometry')
    return vector / length


def _exact_point(point):
    # Every finite float32 is an integer multiple of 2**-149. Use exact
    # integers for candidate intersections so even tiny skew offsets survive.
    return tuple(int(float(x) * 2.0**149) for x in point)


def _difference(p, q):
    return tuple(x - y for x, y in zip(p, q))


def _cross(u, v):
    x, y, z = u
    i, j, k = v
    return y*k - z*j, z*i - x*k, x*j - y*i


def _dot(u, v):
    return sum(x*y for x, y in zip(u, v))


def _segments_intersect(a, b, c, d):
    """Check corresponding float32 segments AB and CD for any intersection."""
    lower = np.maximum(np.minimum(a, b), np.minimum(c, d))
    upper = np.minimum(np.maximum(a, b), np.maximum(c, d))
    for row in np.flatnonzero(np.all(lower <= upper, axis=1)):
        p, q, r, s = (_exact_point(points[row]) for points in (a, b, c, d))
        u, v, offset = _difference(q, p), _difference(s, r), _difference(r, p)
        normal = _cross(u, v)
        if not any(normal):
            # Collinear segments with overlapping bounding boxes meet.
            if not any(_cross(offset, u)) and not any(_cross(offset, v)):
                return True
            continue
        if _dot(normal, offset):
            continue  # Skew lines.
        # Solve p + t*u = r + w*v in a nondegenerate projection.
        # Compare both numerators to the shared denominator without division.
        axis = next(i for i, value in enumerate(normal) if value)
        low, high = sorted((0, normal[axis]))
        if (low <= _cross(offset, v)[axis] <= high
                and low <= _cross(offset, u)[axis] <= high):
            return True
    return False


def _check_tube_perimeters(near, far, diagonal_step):
    """Check each near ring against the edges connecting it to the far ring."""
    sides = near.shape[1]  # Rings omit the duplicate seam column.
    for a in range(sides):
        b = (a + 1) % sides
        for c in range(sides):
            if c in (a, b):
                continue  # The connecting edge shares a perimeter vertex.
            for d in (c, (c + diagonal_step) % sides):
                if _segments_intersect(near[:, a], near[:, b], near[:, c], far[:, d]):
                    raise ValueError('Guide produces a crossing at a float32 tube perimeter')


def _coplanar_overlap(first, second, normal, *, include_contact):
    """Test coplanar triangles or a segment and triangle for a separating axis."""
    for shape in (first, second):
        for u, v in zip(shape, shape[1:] + shape[:1]):
            axis = _cross(normal, _difference(v, u))
            left = [_dot(axis, p) for p in first]
            right = [_dot(axis, p) for p in second]
            low = max(min(left), min(right))
            high = min(max(left), max(right))
            if low > high or (low == high and not include_contact):
                return False
    return True


def _segment_hits_triangle(p, q, a, b, c):
    """Test an exact segment against a triangle, including endpoint contact."""
    normal = _cross(_difference(b, a), _difference(c, a))
    h = _dot(normal, _difference(p, a))
    k = _dot(normal, _difference(q, a))
    if h * k > 0:
        return False  # Both endpoints strictly on the same side of the plane.

    edges = ((a, b), (b, c), (c, a))
    if h or k:
        # Viewed along PQ, the triangle's oriented edges must all put the
        # line on the same side. These signed volumes need no division.
        direction = _difference(q, p)
        signs = [_dot(direction, _cross(_difference(u, p), _difference(v, p)))
                 for u, v in edges]
        return min(signs) >= 0 or max(signs) <= 0

    return _coplanar_overlap((a, b, c), (p, q), normal, include_contact=True)


def _check_edge_faces(strips, edges, faces):
    """Check nonincident edges and faces in each window of rounded rows."""
    for face in faces:
        a, b, c = (strips[:, i] for i in face)
        low = np.minimum(np.minimum(a, b), c)
        high = np.maximum(np.maximum(a, b), c)
        for u, v in edges:
            if u in face or v in face:
                continue
            p, q = strips[:, u], strips[:, v]
            lower = np.maximum(low, np.minimum(p, q))
            upper = np.minimum(high, np.maximum(p, q))
            for row in np.flatnonzero(np.all(lower <= upper, axis=1)):
                if _segment_hits_triangle(*(_exact_point(x[row]) for x in (p, q, a, b, c))):
                    raise ValueError('A float32 edge intersects a nonincident triangle')


def _check_strip_triangles(rows, triangles):
    """Check rounded triangles within strips and across each shared row."""
    stride = rows.shape[1]
    sides = stride - 1
    # All strips repeat the same topology. Weld only the duplicate tube seam.
    faces = [tuple(i - sides if sides > 1 and i % stride == sides else i for i in face)
             for face in triangles[:2*sides].tolist()]
    edges = {tuple(sorted((u, v))) for face in faces
             for u, v in zip(face, face[1:] + face[:1])}
    strips = np.concatenate((rows[:-1], rows[1:]), axis=1)
    if sides > 1:
        _check_edge_faces(strips, edges, faces)
    if len(strips) < 2:
        return

    # Triangles incident to a shared row edge intersect beyond it exactly
    # when both opposite vertices lie in the same open half-plane.
    for col in range(sides):
        for a, b, p, q in zip(rows[1:-1, col], rows[1:-1, col+1],
                              rows[:-2, col+1], rows[2:, col]):
            a, b, p, q = map(_exact_point, (a, b, p, q))
            edge = _difference(b, a)
            normal = _cross(edge, _difference(p, a))
            other = _difference(q, a)
            if _dot(normal, other) == 0 and _dot(normal, _cross(edge, other)) > 0:
                raise ValueError('Adjacent float32 strips overlap at their shared row')

    # Test each strip's edges against its neighbor's faces in both directions.
    # The shared perimeter was already checked within each strip.
    pairs = np.concatenate((strips[:-1], rows[2:]), axis=1)
    next_faces = [tuple(i + stride for i in face) for face in faces]
    _check_edge_faces(pairs, [(u, v) for u, v in edges if u < stride], next_faces)
    _check_edge_faces(pairs, [(u + stride, v + stride) for u, v in edges if v >= stride], faces)


def _overlapping_bounds(faces, normal):
    """Sweep coplanar face bounds in the direction across successive rows."""
    # Align the boxes to a row edge so even diagonal straight guides have
    # narrow intervals along the sweep. Exact projections need no unit axes.
    across = _difference(faces[0][1], faces[0][0])
    along = _cross(normal, across)
    bounds = []
    for i, face in enumerate(faces):
        x = [_dot(along, p) for p in face]
        y = [_dot(across, p) for p in face]
        bounds.append((min(x), max(x), min(y), max(y), i))

    active = []
    for start, end, low, high, i in sorted(bounds):
        active = [box for box in active if box[0] > start]
        for _, bottom, top, j in active:
            if low < top and bottom < high:
                yield faces[i], faces[j]
        active.append((end, low, high, i))


def _check_coplanar_overlap(positions, face_ids):
    # A split return can cover a face without repeating any of its corners.
    # Group by exact plane, independent of triangle winding and area.
    points = [_exact_point(p) for p in positions]
    planes = {}
    for i, (a, b, c) in enumerate(face_ids):
        if i % 2:
            # Rotate the second triangle of each quad to put its row edge first.
            a, b, c = b, c, a
        p, q, r = points[a], points[b], points[c]
        normal = _cross(_difference(q, p), _difference(r, p))
        divisor = math.gcd(*normal)
        if not divisor:
            raise ValueError('Guide produces degenerate geometry')
        if normal < (0, 0, 0):
            divisor = -divisor
        normal = tuple(x // divisor for x in normal)
        planes.setdefault((normal, _dot(normal, p)), []).append((p, q, r))

    for (normal, _), faces in planes.items():
        if len(faces) < 2:
            continue
        for first, second in _overlapping_bounds(faces, normal):
            if _coplanar_overlap(first, second, normal, include_contact=False):
                raise ValueError('Coplanar float32 triangles overlap')


def _check_duplicate_faces(portable, triangles):
    # Give equal exported positions the same index, including at tube seams.
    positions, position_ids = np.unique(portable, axis=0, return_inverse=True)
    face_ids = position_ids[triangles]
    face_keys = np.sort(face_ids, axis=1)
    if len(np.unique(face_keys, axis=0)) != len(triangles):
        raise ValueError('Guide produces a duplicate float32 triangle')

    # Each pair (a, b, c), (b, d, c) covers the same surface with either
    # diagonal only if all four corners are coplanar. Test repeated sets exactly.
    quads = np.column_stack((face_ids[::2], face_ids[1::2, 1]))
    keys, counts = np.unique(np.sort(quads, axis=1), axis=0, return_counts=True)
    for key in keys[counts > 1]:
        a, b, c, d = map(_exact_point, positions[key])
        normal = _cross(_difference(b, a), _difference(c, a))
        if _dot(normal, _difference(d, a)) == 0:
            raise ValueError('Guide produces a duplicate float32 quad')
    _check_coplanar_overlap(positions, face_ids)


def _scaled_values(values):
    # Binary floats have power-of-two denominators, so the largest one
    # gives exact integer units for all the values in this coordinate.
    ratios = [x.as_integer_ratio() for x in values]
    scale = max(d for _, d in ratios)
    return [n * (scale // d) for n, d in ratios], scale


def _exact_face_crosses(positions, triangles):
    # A steep taper can lose its narrow row in an edge subtraction. Keep
    # both edge differences and cross products in integer coordinate units.
    axes = [_scaled_values(axis) for axis in positions.T]
    points = list(zip(*(values for values, _ in axes)))
    (_, sx), (_, sy), (_, sz) = axes
    scales = sy * sz, sz * sx, sx * sy
    crosses = []
    for a, b, c in triangles:
        p, q, r = points[a], points[b], points[c]
        crosses.append(_cross(_difference(q, p), _difference(r, p)))
    return crosses, scales


def _unscale_normals(crosses, scales):
    sx, sy, sz = scales
    return np.array([(x / sx, y / sy, z / sz) for x, y, z in crosses])


def _sample_width(widths, row, segments):
    i, remainder = divmod(row * (len(widths) - 1), segments)
    if remainder == 0:
        return widths[i]
    (a, b), scale = _scaled_values(widths[i:i+2])
    return ((segments - remainder)*a + remainder*b) / (segments*scale)


def _sample(points, spline, row, segments):
    if spline == 'cubic':
        controls, t = points, row
    else:
        last = len(points) - 1
        i, t = divmod(row * last, segments)
        p0, p1 = points[max(i-1, 0)], points[i]
        p2 = points[min(i+1, last)]
        if t == 0:
            return p1, .5*(p2 - p0)
        controls = (p0, p1, p2, points[min(i+2, last)])

    # The local parameter is t/n. Keep the cubic and its derivative in
    # integer units until after cancellation, even when t/n is inexact.
    n = segments
    center, derivative = np.empty(3), np.empty(3)
    for axis, values in enumerate(zip(*controls)):
        (p0, p1, p2, p3), scale = _scaled_values(values)
        if spline == 'cubic':
            s = n - t
            position = s**3*p0 + 3*s*s*t*p1 + 3*s*t*t*p2 + t**3*p3
            slope = 3*(s*s*(p1-p0) + 2*s*t*(p2-p1) + t*t*(p3-p2))
        else:
            a, b = 2*p1, p2-p0
            c, d = 2*p0-5*p1+4*p2-p3, -p0+3*p1-3*p2+p3
            position = a*n**3 + b*t*n*n + c*t*t*n + d*t**3
            slope = b*n*n + 2*c*t*n + 3*d*t*t
            scale *= 2
        try:
            center[axis] = position / (scale * n**3)
            derivative[axis] = slope / (scale * n**2)
        except OverflowError as exc:
            raise ValueError('Guide sample exceeds floating-point range') from exc
    return center, derivative


def generate_geometry(guide):
    """Return a validated Geometry; reject invalid or collapsed guide meshes."""
    if not isinstance(guide, dict):
        raise ValueError('Guide must be a mapping')
    section = guide.get('cross_section')
    sides = {'ribbon': 1, 'tube4': 4, 'tube6': 6}.get(section)
    spline = guide.get('spline')
    segments = guide.get('segments')
    if sides is None or spline not in ('cubic', 'catmull-rom'):
        raise ValueError('Unsupported spline or cross section')
    if type(segments) is not int or not 1 <= segments <= MAX_SEGMENTS:
        raise ValueError('Invalid segment budget')
    stride = sides + 1
    if (segments + 1) * stride > MAX_VERTICES:
        raise ValueError('Vertex budget exceeded')
    try:
        points = np.asarray(guide['control_points'], dtype=float)
        widths = np.asarray(guide['width_profile'], dtype=float)
        twist = float(guide['twist_rad'])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Invalid guide data') from exc
    if (points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 2
            or len(points) > MAX_SEGMENTS + 1 or spline == 'cubic' and len(points) != 4
            or not np.isfinite(points).all() or not np.isfinite(twist)
            or widths.ndim != 1 or not 2 <= len(widths) <= MAX_SEGMENTS + 1
            or not np.isfinite(widths).all() or np.any(widths <= 0)):
        raise ValueError('Invalid controls, widths or twist')
    if np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) <= 1e-12):
        raise ValueError('Repeated controls are unusable')
    if sides == 1 and abs(twist) > math.pi * segments:
        raise ValueError('Ribbon twist exceeds half a turn per segment. Please increase segments.')
    side_angle = math.tau / sides
    if sides > 1 and abs(twist) >= segments * side_angle:
        raise ValueError('Tube twist requires more segments')

    positions = []
    uv = []
    tangents = []
    previous_tangent = frame = None
    previous_angle = 0.0
    for row in range(segments + 1):
        t = row / segments
        angle = twist * t
        # Rounding sampled angles can push an individual step over its limit.
        if sides == 1 and abs(angle - previous_angle) > math.pi:
            raise ValueError('Ribbon twist exceeds half a turn per segment. Please increase segments.')
        if sides > 1 and abs(angle - previous_angle) >= side_angle:
            raise ValueError('Tube twist requires more segments')
        previous_angle = angle
        center, derivative = _sample(points, spline, row, segments)
        tangent = _unit(derivative)
        tangents.append(tangent)
        if frame is None:
            axis = np.eye(3)[np.argmin(np.abs(tangent))]
            frame = _unit(np.cross(tangent, axis))
        else:
            axis = np.cross(previous_tangent, tangent)
            cosine = float(np.clip(np.dot(previous_tangent, tangent), -1, 1))
            if cosine < -1 + 1e-10:
                raise ValueError('Guide reverses tangent direction')
            # Minimal rotation, including the near-parallel case.
            frame = frame + np.cross(axis, frame) + np.cross(axis, np.cross(axis, frame))/(1 + cosine)
            frame = _unit(frame - tangent*np.dot(frame, tangent))
        previous_tangent = tangent
        other = np.cross(tangent, frame)
        rotated = math.cos(angle)*frame + math.sin(angle)*other
        other = np.cross(tangent, rotated)
        width = _sample_width(widths, row, segments)
        for col in range(stride):
            u = col / sides
            if sides == 1:
                offset = rotated * ((u - .5) * width)
            else:
                theta = 2*math.pi*(0 if col == sides else u)
                offset = .5*width*(math.cos(theta)*rotated + math.sin(theta)*other)
            positions.append(center + offset)
            uv.append((u, t))
    positions = np.asarray(positions)
    triangles = []
    for row in range(segments):
        for col in range(sides):
            a = row*stride+col
            b, c, d = a+1, a+stride, a+stride+1
            triangles.extend(((a, b, c), (b, d, c)))
    triangles = np.asarray(triangles, dtype=np.uint32)
    # Check the actual float32 output as well as native positions: GLB uses float32.
    with np.errstate(over='ignore', invalid='ignore'):
        portable = positions.astype(np.float32).astype(float)
    if not np.isfinite(portable).all():
        raise ValueError('Geometry cannot be represented in glTF')
    rows = portable.reshape(segments + 1, stride, 3)
    # Exclude the duplicate tube seam, but keep both ends of each ribbon row.
    rings = rows[:, :sides] if sides > 1 else rows
    tangents = np.asarray(tangents)
    # Twist or taper can leave nonzero faces even if the guide loses its length.
    centers = rings.mean(axis=1)
    direction = tangents[:-1] + tangents[1:]
    if np.any(np.sum(np.diff(centers, axis=0) * direction, axis=1) <= 0):
        raise ValueError('Guide loses length in float32')
    # Opposite edges can cross even when both triangles retain their winding.
    # Use rows so the last tube edge ends at the duplicated seam vertex.
    for a in range(sides):
        for b in range(sides):
            if _segments_intersect(rows[:-1, a], rows[:-1, a+1], rows[1:, b], rows[1:, b+1]):
                raise ValueError('Guide produces crossing float32 perimeter edges')
    if sides == 1:
        if _segments_intersect(rows[:-1, 0], rows[1:, 0], rows[:-1, 1], rows[1:, 1]):
            raise ValueError('Guide produces crossing float32 ribbon edges')
    else:
        for a in range(sides):
            for b in range(a + 1, sides):
                if np.any(np.all(rings[:, a] == rings[:, b], axis=1)):
                    raise ValueError('Guide produces collapsed float32 tube ring')
                # Each quad diagonal runs from column j+1 to j on the next ring.
                if _segments_intersect(rows[:-1, a+1], rows[1:, a], rows[:-1, b+1], rows[1:, b]):
                    raise ValueError('Guide produces pinched float32 tube diagonals')
                if _segments_intersect(rows[:-1, a], rows[1:, a], rows[:-1, b], rows[1:, b]):
                    raise ValueError('Guide produces crossing float32 tube edges')
            for b in range(sides):
                # The seam duplicates column zero. Skip both incident diagonals.
                if a == b or a == (b + 1) % sides:
                    continue
                if _segments_intersect(rows[:-1, a], rows[1:, a], rows[:-1, b+1], rows[1:, b]):
                    raise ValueError("Guide produces crossing float32 tube edge and diagonal")
        # A diagonal steps back one column toward the tip and forward one toward the root.
        _check_tube_perimeters(rings[:-1], rings[1:], -1)
        _check_tube_perimeters(rings[1:], rings[:-1], 1)
        # Translate before taking cross products to avoid cancellation at large coordinates.
        relative = rings - rings[:, :1]
        area = np.cross(relative, np.roll(relative, -1, axis=1)).sum(axis=1)
        edges = np.roll(rings, -1, axis=1) - rings
        turns = np.cross(edges, np.roll(edges, -1, axis=1))
        if (np.any(np.sum(area * tangents, axis=1) <= 0)
                or np.any(np.sum(turns * tangents[:, None, :], axis=2) < 0)):
            raise ValueError('Guide produces collapsed or inverted float32 tube ring')
    crosses, scales = _exact_face_crosses(positions, triangles)
    face_normals = _unscale_normals(crosses, scales)
    portable_normals = _unscale_normals(*_exact_face_crosses(portable, triangles))
    if (not np.isfinite(face_normals).all() or np.any(np.linalg.norm(face_normals, axis=1) <= 1e-12)
            or not np.isfinite(portable_normals).all()
            or np.any(np.linalg.norm(portable_normals, axis=1) <= 1e-12)
            or np.any(np.sum(face_normals * portable_normals, axis=1) <= 0)):
        raise ValueError('Guide produces degenerate geometry')
    _check_strip_triangles(rows, triangles)
    _check_duplicate_faces(portable, triangles)
    # A small face can contribute the only surviving component after adjacent
    # large faces cancel. Accumulate area weights before converting to float.
    sums = [[0, 0, 0] for _ in positions]
    for triangle, cross in zip(triangles, crosses):
        for vertex in triangle:
            total = sums[vertex]
            for axis, value in enumerate(cross):
                total[axis] += value
    if sides > 1:
        for a in range(0, len(positions), stride):
            b = a + sides
            sums[a] = sums[b] = [u + v for u, v in zip(sums[a], sums[b])]
    normals = _unscale_normals(sums, scales)
    lengths = np.linalg.norm(normals, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 1e-12):
        raise ValueError('Guide produces unusable normals')
    normals /= lengths[:, None]
    # Rounding can preserve winding yet turn a face away from its shading
    # normal. Check the centroid in both native and exported precision.
    portable_vertex_normals = normals.astype(np.float32).astype(float)
    for geometric, shading in ((face_normals, normals), (portable_normals, portable_vertex_normals)):
        centroid_normals = shading[triangles].mean(axis=1)
        if np.any(np.sum(geometric * centroid_normals, axis=1) <= 0):
            raise ValueError('Guide produces folded or inconsistent geometry')
    geometry = Geometry([Mesh('hair', positions, triangles, attributes={
        'NORMAL': normals, 'TEXCOORD_0': np.asarray(uv)})], materials=[{'doubleSided': sides == 1}])
    validate_geometry(geometry)
    return geometry
