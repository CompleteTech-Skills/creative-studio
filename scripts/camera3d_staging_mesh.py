"""Bounded, two-sided triangle queries in evaluated world coordinates."""
from collections.abc import Mapping
import math


class MeshBudget:
    """Reserve worst-case work from array lengths before reading any vertices."""

    def __init__(self):
        self.vertices = 0
        self.triangles = 0
        self.tests = 0

    def reserve(self, obstacles, sightlines):
        if not isinstance(obstacles, Mapping):
            raise ValueError('obstacles must map explicit IDs to world bounds')
        has_mesh = False
        for identifier, bounds in obstacles.items():
            if not isinstance(bounds, Mapping) or 'mesh' not in bounds:
                continue
            has_mesh = True
            mesh = bounds['mesh']
            if (not isinstance(mesh, Mapping) or len(mesh) != 2
                    or any(not isinstance(mesh.get(key), (list, tuple)) or not mesh[key]
                           for key in ('vertices', 'triangles'))):
                raise ValueError(f'obstacle {identifier!r} mesh needs nonempty vertices and triangles')
            count = len(mesh['triangles'])
            self.vertices += len(mesh['vertices'])
            self.triangles += count
            self.tests += sightlines * count
            if self.vertices > 100_000 or self.triangles > 100_000:
                raise ValueError(f'obstacle {identifier!r} exceeds mesh geometry budget')
            if self.tests > 4_000_000:
                raise ValueError(f'obstacle {identifier!r} exceeds mesh sightline test budget')
        return has_mesh


def world_vector(value, label):
    try:
        if (not isinstance(value, (list, tuple)) or len(value) != 3
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) for v in value)):
            raise ValueError(f'{label} must be three finite world coordinates')
        return [float(v) for v in value]
    except OverflowError as exc:
        raise ValueError(f'{label} exceeds finite world coordinates') from exc


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def validated_mesh(mesh, bounds, label):
    """Copy a reserved mesh and ensure its broad-phase bounds are conservative."""
    vertices = []
    for i, value in enumerate(mesh['vertices']):
        vertex = world_vector(value, f'{label} mesh vertex {i}')
        if any(not low <= x <= high for low, x, high in
               zip(bounds['minimum'], vertex, bounds['maximum'])):
            raise ValueError(f'{label} mesh vertex {i} is outside world bounds')
        vertices.append(vertex)

    triangles = []
    for i, face in enumerate(mesh['triangles']):
        if (not isinstance(face, (list, tuple)) or len(face) != 3
                or any(type(index) is not int or not 0 <= index < len(vertices)
                       for index in face)):
            raise ValueError(f'{label} mesh triangle {i} needs three in-range integer indices')
        a, b, c = (vertices[index] for index in face)
        normal = _cross(_sub(b, a), _sub(c, a))
        if not 0 < _dot(normal, normal) < math.inf:
            raise ValueError(f'{label} mesh triangle {i} is degenerate or out of numeric range')
        triangles.append(list(face))
    return {'vertices': vertices, 'triangles': triangles}


def _closest_t(offset, delta):
    """Minimize |offset + t * delta| on [0, 1], preferring the earliest tie."""
    length_sq = _dot(delta, delta)
    if length_sq == 0:
        return 0.0
    return min(1.0, max(0.0, -_dot(offset, delta) / length_sq))


def _at(offset, delta, t):
    return (offset[0] + t*delta[0], offset[1] + t*delta[1], offset[2] + t*delta[2])


def segment_triangle_distance_sq(start, end, a, b, c):
    """Return squared distance and sightline parameter of the closest pair."""
    delta = _sub(end, start)
    normal = _cross(_sub(b, a), _sub(c, a))
    # The closest point to the infinite plane covers every face-interior
    # minimum. In the parallel case use the start, then test entry via edges.
    first = _dot(normal, _sub(start, a))
    last = _dot(normal, _sub(end, a))
    t = 0.0 if first == last else min(1.0, max(0.0, first / (first - last)))
    edges = ((a, b), (b, c), (c, a))
    if all(_dot(normal, _cross(_sub(q, p), _at(_sub(start, p), delta, t))) >= 0
           for p, q in edges):
        gap = first if t == 0 else last if t == 1 else 0.0
        return gap * gap / _dot(normal, normal), t

    best = (math.inf, 1.0)
    for p, q in edges:
        offset, edge = _sub(start, p), _sub(q, p)
        # First minimize distance to the infinite edge line. If its foot
        # falls outside the edge, a constrained minimum is at a vertex.
        t = _closest_t(_cross(offset, edge), _cross(delta, edge))
        point = _at(offset, delta, t)
        along = _dot(point, edge)
        length_sq = _dot(edge, edge)
        if 0 <= along <= length_sq:
            gap = _at(point, edge, -along / length_sq)
            best = min(best, (_dot(gap, gap), t))
        # Each vertex is the start of exactly one edge. This also handles
        # parallel projected intervals whose first contact is a vertex.
        t = _closest_t(offset, delta)
        gap = _at(offset, delta, t)
        best = min(best, (_dot(gap, gap), t))
    return best


def mesh_blocks(start, end, mesh, limit_sq):
    vertices = mesh['vertices']
    for i, j, k in mesh['triangles']:
        distance_sq, t = segment_triangle_distance_sq(
            start, end, vertices[i], vertices[j], vertices[k])
        if t < 1.0 and distance_sq <= limit_sq:
            return True
    return False
