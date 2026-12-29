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


def _component(neighbors, start):
    seen, pending = {start}, [start]
    while pending:
        for n in neighbors[pending.pop()]:
            if n not in seen:
                seen.add(n)
                pending.append(n)
    return seen


def _integrate_patch(vertices, faces, ref, fully_submerged):
    # Translate before clipping so small intersections survive large offsets.
    volumes = []
    moments = [[], [], []]
    for face in faces:
        poly = [_sub(vertices[i], ref) for i in face]
        if not fully_submerged:
            poly = _clip(poly, 0.0)
        for i in range(1, len(poly)-1):
            a, b, c = poly[0], poly[i], poly[i+1]
            cross = _cross(b, c)
            volume = sum(x*y for x, y in zip(a, cross)) / 6
            volumes.append(volume)
            for axis in range(3):
                moments[axis].append(volume * (a[axis] + b[axis] + c[axis]) / 4)
    return math.fsum(volumes), tuple(math.fsum(axis) for axis in moments)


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
    if len(_component(neighbors, 0)) != len(faces):
        raise ValueError('mesh must have a single connected shell')

    fully_submerged = all(vertices[i][2] <= level for face in faces for i in face)
    if not fully_submerged:
        # Only an edge with a strictly submerged segment joins wet faces.
        # Faces meeting just on the water plane can be capped independently.
        neighbors = [[] for _ in faces]
        for (a, u, v), (b, _, _) in edges.values():
            if min(vertices[u][2], vertices[v][2]) < level:
                neighbors[a].append(b)
                neighbors[b].append(a)

    volumes = []
    moments = [[], [], []]
    ref = None
    seen = set()
    for start, face in enumerate(faces):
        if start in seen or not neighbors[start]:
            continue
        patch = _component(neighbors, start)
        seen.update(patch)
        anchor = min((vertices[i] for f in patch for i in faces[f]), key=lambda p: p[2])
        # A waterline origin makes the missing cap contribute zero. Keep it
        # near this patch so distant tips cannot spoil small determinants.
        origin = anchor if fully_submerged else (anchor[0], anchor[1], level)
        if ref is None:
            ref = origin
        volume, moment = _integrate_patch(
            vertices, (faces[f] for f in patch), origin, fully_submerged)
        volumes.append(volume)
        # Shift signed first moments to the first patch's local frame.
        for axis, offset in enumerate(_sub(origin, ref)):
            moments[axis].extend((moment[axis], volume * offset))
    signed = math.fsum(volumes)
    if signed == 0:
        return Hydrostatics(0.0, None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    volume = abs(signed)
    local_cob = tuple(math.fsum(axis) / signed for axis in moments)
    arm = _sub(local_cob, _sub(center, ref))
    cob = tuple(r + x for r, x in zip(ref, local_cob))
    force = (0.0, 0.0, density * gravity * volume)
    return Hydrostatics(volume, cob, force, _cross(arm, force))
