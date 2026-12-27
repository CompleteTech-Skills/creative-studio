"""Static hydrostatics for a consistently oriented, closed triangular hull.

Coordinates are in metres, with z vertical and water occupying z <= water_level.
Density is in kg/m³ and gravity in m/s². Faces index the supplied vertices;
all faces must share a consistent winding (either inward or outward). The
result gives volume in m³, force in newtons and torque about center_of_mass in
newton-metres. This calculation assumes a non-self-intersecting hull.
"""

from collections import defaultdict
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Hydrostatics:
    volume: float
    center_of_buoyancy: tuple[float, float, float] | None
    force: tuple[float, float, float]
    torque: tuple[float, float, float]


def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0])


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _clip(triangle, level):
    """Clip an oriented face against the water plane, preserving winding."""
    output = []
    previous = triangle[-1]
    for current in triangle:
        pin, cin = previous[2] <= level, current[2] <= level
        if pin != cin:
            wet, dry = (previous, current) if pin else (current, previous)
            t = (level - wet[2]) / (dry[2] - wet[2])
            output.append((wet[0] + t*(dry[0]-wet[0]),
                           wet[1] + t*(dry[1]-wet[1]), level))
        if cin:
            output.append(current)
        previous = current
    return output


def hydrostatics(vertices, faces, water_level, density, center_of_mass, gravity=9.81):
    """Integrate submerged volume, buoyancy and torque for a closed hull.

    A dry or merely touching hull has zero volume, force and torque, and a
    None center of buoyancy. Invalid or open meshes raise ValueError. A single
    connected, consistently wound shell is required; self-intersection is not
    detected. Density and gravity must be finite and nonnegative.
    """
    try:
        vertices = [tuple(float(v) for v in p) for p in vertices]
        faces = [tuple(f) for f in faces]
        center = tuple(float(v) for v in center_of_mass)
        level, density, gravity = float(water_level), float(density), float(gravity)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid hydrostatics input') from exc
    if (not vertices or not faces or len(center) != 3 or
            any(len(v) != 3 or not all(math.isfinite(x) for x in v) for v in vertices) or
            not all(math.isfinite(x) for x in (*center, level, density, gravity)) or
            density < 0 or gravity < 0):
        raise ValueError('invalid hydrostatics input')
    edges = defaultdict(list)
    for i, face in enumerate(faces):
        if (len(face) != 3 or any(not isinstance(v, int) or isinstance(v, bool)
                                  or v < 0 or v >= len(vertices) for v in face)
                or len(set(face)) != 3):
            raise ValueError('invalid triangle')
        a, b, c = (vertices[v] for v in face)
        if _cross(_sub(b, a), _sub(c, a)) == (0, 0, 0):
            raise ValueError('degenerate triangle')
        for u, v in zip(face, (face[1], face[2], face[0])):
            edges[tuple(sorted((u, v)))].append((i, u, v))
    neighbors = [[] for _ in faces]
    for pair in edges.values():
        if len(pair) != 2 or pair[0][1:] != pair[1][1:][::-1]:
            raise ValueError('mesh must be closed and consistently wound')
        a, b = pair[0][0], pair[1][0]
        neighbors[a].append(b)
        neighbors[b].append(a)
    seen, pending = {0}, [0]
    while pending:
        for n in neighbors[pending.pop()]:
            if n not in seen:
                seen.add(n)
                pending.append(n)
    if len(seen) != len(faces):
        raise ValueError('mesh must have a single connected shell')

    # A partial hull needs a reference on the water plane so the omitted cap
    # contributes zero. Keep it above a low hull vertex to avoid cancellation
    # for shallow cuts. For a fully submerged hull keep it on the hull itself.
    anchor = min((vertices[i] for face in faces for i in face), key=lambda p: p[2])
    fully_submerged = all(vertices[i][2] <= level for face in faces for i in face)
    ref = anchor if fully_submerged else (anchor[0], anchor[1], level)
    # Translate before clipping so small intersections survive large offsets.
    local_vertices = [_sub(p, ref) for p in vertices]
    volumes = []
    moments = [[], [], []]
    for face in faces:
        poly = [local_vertices[i] for i in face]
        if not fully_submerged:
            poly = _clip(poly, 0.0)
        for i in range(1, len(poly)-1):
            a, b, c = poly[0], poly[i], poly[i+1]
            cross = _cross(b, c)
            volume = sum(x*y for x, y in zip(a, cross)) / 6
            volumes.append(volume)
            for axis in range(3):
                moments[axis].append(volume * (a[axis] + b[axis] + c[axis]) / 4)
    signed = math.fsum(volumes)
    if signed == 0:
        return Hydrostatics(0.0, None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    volume = abs(signed)
    local_cob = tuple(math.fsum(axis) / signed for axis in moments)
    arm = _sub(local_cob, _sub(center, ref))
    cob = tuple(r + x for r, x in zip(ref, local_cob))
    force = (0.0, 0.0, density * gravity * volume)
    return Hydrostatics(volume, cob, force, _cross(arm, force))
