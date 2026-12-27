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
