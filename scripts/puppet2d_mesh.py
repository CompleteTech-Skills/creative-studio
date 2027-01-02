"""Deterministic alpha-constrained sprite grids and inverse-distance bindings.

Coordinates are pixel-edge image coordinates, with the origin at the top left.
Alpha greater than zero counts as foreground, including translucent pixels.
Full grid cells become two triangles; mixed cells are subdivided into pixels,
so their foreground is covered exactly and transparent pixels remain empty.
Coarse cells adjacent to subdivided cells can have hanging edge vertices; this
mesh does not promise a conforming deformation surface across such edges.
"""
from dataclasses import dataclass
from fractions import Fraction
import math

MAX_PIXELS = 1024 * 1024
MAX_TRIANGLES = 100000
MAX_BONES = 256
MAX_COORDINATE = MAX_PIXELS


@dataclass(frozen=True)
class Mesh:
    vertices: tuple
    triangles: tuple


def build_mesh(image, triangle_size_px=8, *, max_triangles=MAX_TRIANGLES):
    """Create a bounded grid from an RGBA Pillow image; reject empty masks.

    Each pixel is the unit square [x,x+1] by [y,y+1]. Triangles share
    identical coordinate indices. A cap violation raises rather than returning
    a partial mesh. No numerical package is needed or imported.
    """
    if getattr(image, 'mode', None) != 'RGBA':
        raise ValueError('image must be RGBA')
    width, height = image.size
    if width <= 0 or height <= 0 or width * height > MAX_PIXELS:
        raise ValueError('image size exceeds the pixel bound')
    if type(triangle_size_px) is not int or triangle_size_px < 1:
        raise ValueError('triangle_size_px must be a positive integer')
    if type(max_triangles) is not int or not 2 <= max_triangles <= MAX_TRIANGLES:
        raise ValueError('invalid triangle cap')
    alpha = image.getchannel('A').tobytes()
    vertices, triangles, indices = [], [], {}

    def vertex(point):
        if point not in indices:
            indices[point] = len(vertices)
            vertices.append(point)
        return indices[point]

    def rectangle(x0, y0, x1, y1):
        if len(triangles) + 2 > max_triangles:
            raise ValueError('triangle cap exceeded')
        a, b, c, d = (vertex(p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
        triangles.extend(((a, b, c), (a, c, d)))

    step = triangle_size_px
    for y0 in range(0, height, step):
        y1 = min(y0 + step, height)
        for x0 in range(0, width, step):
            x1 = min(x0 + step, width)
            count = sum(bool(alpha[y * width + x]) for y in range(y0, y1) for x in range(x0, x1))
            if count == (x1 - x0) * (y1 - y0):
                rectangle(x0, y0, x1, y1)
            elif count:
                for y in range(y0, y1):
                    for x in range(x0, x1):
                        if alpha[y * width + x]:
                            rectangle(x, y, x + 1, y + 1)
    if not triangles:
        raise ValueError('image has no foreground')
    return Mesh(tuple(vertices), tuple(triangles))


def _point(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 2 or
            any(type(n) not in (int, float) or abs(n) > MAX_COORDINATE or
                not math.isfinite(n) for n in value)):
        raise ValueError('coordinates must be finite and bounded')
    # Keep integer pixels cheap and preserve each supplied float exactly.
    return tuple(n if type(n) is int else Fraction(n) for n in value)


def _distance_squared(x, y, head, tail):
    hx, hy = head
    tx, ty = tail
    dx, dy = tx - hx, ty - hy
    px, py = x - hx, y - hy
    projection = px * dx + py * dy
    if projection <= 0:  # Includes zero-length segments.
        return px * px + py * py
    length2 = dx * dx + dy * dy
    if projection >= length2:
        return (x - tx) ** 2 + (y - ty) ** 2
    cross = px * dy - py * dx
    return Fraction(cross * cross, length2)


def _relative_weight(nearest2, distance2):
    # Rescale before taking the square root so a representable weight
    # survives even when its square is too small for a float.
    ratio = Fraction(nearest2, distance2)
    shift = (ratio.denominator.bit_length() - ratio.numerator.bit_length()) // 2
    return math.ldexp(math.sqrt((ratio.numerator << (2 * shift)) / ratio.denominator), -shift)


def bind_vertices(vertices, bones):
    """Return up to four (bone index, normalized weight) pairs per vertex.

    Distances are to finite line segments, including zero-length segments. Ties
    use input bone order. Exact hits share all weight among up to four hits;
    other influences use inverse distance scaled by the closest distance.
    """
    if not isinstance(bones, (tuple, list)) or not 1 <= len(bones) <= MAX_BONES:
        raise ValueError('a bounded nonempty list of bones is required')
    segments = []
    for bone in bones:
        if not isinstance(bone, (tuple, list)) or len(bone) != 2:
            raise ValueError('each bone needs a head and tail')
        segments.append((_point(bone[0]), _point(bone[1])))
    result = []
    for value in vertices:
        x, y = _point(value)
        distances = [(_distance_squared(x, y, head, tail), index)
                     for index, (head, tail) in enumerate(segments)]
        closest = sorted(distances)[:4]
        if closest[0][0] == 0:
            hits = [index for distance, index in closest if distance == 0]
            result.append(tuple((index, 1.0 / len(hits)) for index in hits))
        else:
            scale = closest[0][0]
            raw = [(index, _relative_weight(scale, distance)) for distance, index in closest]
            total = sum(weight for _, weight in raw)
            result.append(tuple((index, weight / total) for index, weight in raw))
    return tuple(result)

MAX_REFINED_VERTICES = 200000
MAX_REFINED_TRIANGLES = 400000
MAX_REFINEMENT_EDGE_TESTS = 20000000


def _bones(value, name):
    if not isinstance(value, (tuple, list)) or not 1 <= len(value) <= MAX_BONES:
        raise ValueError(f'{name} must be a bounded nonempty list of bones')
    result = []
    for bone in value:
        if not isinstance(bone, (tuple, list)) or len(bone) != 2:
            raise ValueError(f'{name} bones need a head and tail')
        result.append((_point(bone[0]), _point(bone[1])))
    return tuple(result)


def _validated_influences(influences, vertex_count, bone_count):
    if not isinstance(influences, (tuple, list)) or len(influences) != vertex_count:
        raise ValueError('one influence list is required per mesh vertex')
    checked = []
    for row in influences:
        if not isinstance(row, (tuple, list)) or not row or len(row) > 4:
            raise ValueError('each vertex needs one to four influences')
        normalized, seen = [], set()
        for item in row:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError('influences must be (bone index, weight) pairs')
            index, weight = item
            if type(index) is not int or not 0 <= index < bone_count or index in seen:
                raise ValueError('influence bone index is invalid or repeated')
            if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
                raise ValueError('influence weights must be finite and nonnegative')
            seen.add(index)
            normalized.append((index, float(weight)))
        total = sum(weight for _, weight in normalized)
        if not math.isfinite(total) or total <= 0:
            raise ValueError('influence weights must have a positive finite sum')
        checked.append(tuple((index, weight / total) for index, weight in normalized))
    return tuple(checked)


def deform_mesh(mesh, influences, rest_bones, posed_bones):
    """Apply rest-relative 2D bone similarity transforms with linear blending.

    Bone segments are (head, tail) pairs in image coordinates. Each bone maps
    its rest head/tail frame to the posed head/tail frame, including rotation,
    uniform scale and translation. Influences are normalized defensively.
    The triangle index topology and vertex order are retained.
    """
    _validate_triangles(mesh)
    rest, posed = _bones(rest_bones, 'rest_bones'), _bones(posed_bones, 'posed_bones')
    if len(rest) != len(posed):
        raise ValueError('rest and posed bone counts must match')
    checked = _validated_influences(influences, len(mesh.vertices), len(rest))
    transforms = []
    for (rh, rt), (ph, pt) in zip(rest, posed):
        rdx, rdy = rt[0] - rh[0], rt[1] - rh[1]
        pdx, pdy = pt[0] - ph[0], pt[1] - ph[1]
        rlen2 = rdx * rdx + rdy * rdy
        plen2 = pdx * pdx + pdy * pdy
        if not rlen2 or not plen2:
            raise ValueError('rest and posed bones must have nonzero length')
        if rlen2:
            # Complex multiplier (pdx+i*pdy)/(rdx+i*rdy).
            scale_x = (pdx * rdx + pdy * rdy) / rlen2
            scale_y = (pdy * rdx - pdx * rdy) / rlen2
        else:
            scale_x = scale_y = 0
        transforms.append((rh, ph, scale_x, scale_y))
    vertices = []
    for point, row in zip(mesh.vertices, checked):
        x, y = _point(point)
        out_x = out_y = 0.0
        for index, weight in row:
            rh, ph, a, b = transforms[index]
            dx, dy = x-rh[0], y-rh[1]
            out_x += weight * (float(ph[0]) + float(a*dx - b*dy))
            out_y += weight * (float(ph[1]) + float(b*dx + a*dy))
        if not (math.isfinite(out_x) and math.isfinite(out_y)) or max(abs(out_x), abs(out_y)) > MAX_COORDINATE:
            raise ValueError('deformed coordinates exceed the coordinate bound')
        vertices.append((out_x, out_y))
    return Mesh(tuple(vertices), tuple(tuple(t) for t in mesh.triangles))


def _validate_triangles(mesh):
    if not isinstance(mesh, Mesh) or not isinstance(mesh.vertices, (tuple, list)) or not isinstance(mesh.triangles, (tuple, list)):
        raise ValueError('mesh must contain vertices and triangles')
    for triangle in mesh.triangles:
        if not isinstance(triangle, (tuple, list)) or len(triangle) != 3:
            raise ValueError('each triangle needs three vertex indices')
        if any(type(i) is not int or i < 0 or i >= len(mesh.vertices) for i in triangle):
            raise ValueError('triangle vertex index is invalid')


def inspect_triangles(mesh, reference_mesh=None, *, epsilon=1e-12):
    """Return (degenerate, flipped) triangle positions for mesh geometry.

    Degeneracy is measured by absolute signed double-area. Flips are measured
    against the matching triangle in reference_mesh; without a reference, this
    list is empty because orientation alone has no rest pose to compare against.
    """
    _validate_triangles(mesh)
    if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError('epsilon must be finite and nonnegative')
    if reference_mesh is not None:
        _validate_triangles(reference_mesh)
        if len(reference_mesh.triangles) != len(mesh.triangles):
            raise ValueError('reference mesh topology must match')
        if any(tuple(a) != tuple(b) for a, b in zip(mesh.triangles, reference_mesh.triangles)):
            raise ValueError('reference mesh topology must match')
    degenerate, flipped = [], []
    for position, triangle in enumerate(mesh.triangles):
        points = [_point(mesh.vertices[i]) for i in triangle]
        area2 = (points[1][0]-points[0][0])*(points[2][1]-points[0][1]) - (points[1][1]-points[0][1])*(points[2][0]-points[0][0])
        if abs(area2) <= epsilon:
            degenerate.append(position)
        if reference_mesh is not None:
            ref = [_point(reference_mesh.vertices[i]) for i in triangle]
            ref_area2 = (ref[1][0]-ref[0][0])*(ref[2][1]-ref[0][1]) - (ref[1][1]-ref[0][1])*(ref[2][0]-ref[0][0])
            if area2 * ref_area2 < 0:
                flipped.append(position)
    return tuple(degenerate), tuple(flipped)


def prepare_conforming_mesh(mesh, *, max_vertices=MAX_REFINED_VERTICES,
                            max_triangles=MAX_REFINED_TRIANGLES):
    """Split triangle edges at existing collinear vertices to remove T-junctions.

    The input mesh is not modified. Refinement is bounded and raises before
    returning a partial result when either requested cap would be exceeded.
    """
    _validate_triangles(mesh)
    if (type(max_vertices) is not int or max_vertices < len(mesh.vertices) or
            type(max_triangles) is not int or max_triangles < len(mesh.triangles)):
        raise ValueError('refinement caps must fit the input mesh')
    points = tuple(_point(p) for p in mesh.vertices)
    original_points = points
    edge_tests = 0
    output = []
    for tri in mesh.triangles:
        a, b, c = tri
        boundary = []
        for start, end in ((a, b), (b, c), (c, a)):
            p, q = points[start], points[end]
            dx, dy = q[0]-p[0], q[1]-p[1]
            length2 = dx*dx + dy*dy
            hits = []
            edge_tests += len(original_points)
            if edge_tests > MAX_REFINEMENT_EDGE_TESTS:
                raise ValueError('refinement work cap exceeded')
            for index, candidate in enumerate(original_points):
                if index == start or index == end or not length2:
                    continue
                vx, vy = candidate[0]-p[0], candidate[1]-p[1]
                projection = vx*dx + vy*dy
                if 0 < projection < length2 and vx*dy-vy*dx == 0:
                    hits.append((projection, index))
            boundary.append([start] + [index for _, index in sorted(hits)] + [end])
        perimeter = boundary[0][:-1] + boundary[1][:-1] + boundary[2][:-1]
        if len(perimeter) == 3:
            output.append(tuple(tri))
        else:
            center = tuple(sum(points[i][axis] for i in tri) / 3 for axis in (0, 1))
            if len(points) >= max_vertices:
                raise ValueError('refinement vertex cap exceeded')
            center_index = len(points)
            points += (center,)
            output.extend((perimeter[i], perimeter[(i+1) % len(perimeter)], center_index)
                          for i in range(len(perimeter)))
            if len(output) > max_triangles:
                raise ValueError('refinement triangle cap exceeded')
    if len(points) > max_vertices or len(output) > max_triangles:
        raise ValueError('refinement cap exceeded')
    return Mesh(tuple(points), tuple(output))
