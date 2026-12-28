"""Deterministic surface-following paths on an oriented triangle mesh.

``grow_vines`` returns branches of (position, outward unit normal) pairs. Mesh
winding defines outward; callers must supply a consistently oriented surface.
Coordinates use metres with +Y up and X and Z horizontal.
No geometry or assets are generated.
"""

import math
import random
from fractions import Fraction


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _mul(a, s):
    return tuple(x * s for x in a)


def _offset(point, direction, distance):
    result = _add(point, _mul(direction, distance))
    if not all(math.isfinite(x) for x in result):
        raise ValueError('vine offset produced a non-finite coordinate')
    return result


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _unit(a):
    length = math.sqrt(_dot(a, a))
    return _mul(a, 1 / length) if length > 1e-12 else None


def _closest_edge(p, a, b):
    edge = _sub(b, a)
    return _add(a, _mul(edge, _dot(_sub(p, a), edge) / _dot(edge, edge)))


def _closest(p, a, b, c):
    # Closest point on a triangle, including its edges and vertices.
    ab, ac, ap = _sub(b, a), _sub(c, a), _sub(p, a)
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return a
    bp = _sub(p, b)
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1*d4 - d3*d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return _closest_edge(p, a, b)
    cp = _sub(p, c)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5*d2 - d1*d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return _closest_edge(p, a, c)
    va = d3*d6 - d5*d4
    if va <= 0 and d4-d3 >= 0 and d5-d6 >= 0:
        return _closest_edge(p, b, c)
    denom = 1 / (va + vb + vc)
    return _add(a, _add(_mul(ab, vb*denom), _mul(ac, vc*denom)))


class _Surface:
    def __init__(self, triangles, cell):
        self.cell = Fraction(cell)
        self.faces = []
        self.cells = {}
        entries = 0
        for triangle in triangles:
            if len(triangle) != 3 or any(len(v) != 3 or not all(math.isfinite(x) for x in v) for v in triangle):
                raise ValueError('triangles must contain finite 3D vertices')
            a, b, c = (tuple(map(Fraction, v)) for v in triangle)
            cross = _cross(_sub(b, a), _sub(c, a))
            scale = max(map(abs, cross))
            if not scale:
                continue
            # Scaling in exact arithmetic prevents underflow or overflow when
            # converting the cross product to a floating-point unit normal.
            scaled = tuple(float(component / scale) for component in cross)
            normal = _mul(scaled, 1 / math.hypot(*scaled))
            # Exact floors keep hits within one cell of the query even at
            # indices too large to represent as consecutive floats.
            lo = [min(axis) // self.cell for axis in zip(a, b, c)]
            hi = [max(axis) // self.cell for axis in zip(a, b, c)]
            entries += math.prod(hi[i]-lo[i]+1 for i in range(3))
            if entries > 1000000:
                raise ValueError('surface exceeds spatial hash capacity; increase search_radius_m')
            index = len(self.faces)
            self.faces.append((a, b, c, normal))
            for x in range(lo[0], hi[0]+1):
                for y in range(lo[1], hi[1]+1):
                    for z in range(lo[2], hi[2]+1):
                        self.cells.setdefault((x, y, z), []).append(index)

    def project(self, point):
        p = tuple(map(Fraction, point))
        center = [v // self.cell for v in p]
        candidates = set()
        for x in range(center[0]-1, center[0]+2):
            for y in range(center[1]-1, center[1]+2):
                for z in range(center[2]-1, center[2]+2):
                    candidates.update(self.cells.get((x, y, z), ()))
        # Thin faces can lose most of the significant digits in the
        # barycentric products, even for interior hits. Keep the projection
        # and distance exact until the winning point is known.
        limit = self.cell**2
        result = None
        for index in sorted(candidates):
            a, b, c, normal = self.faces[index]
            nearest = _closest(p, a, b, c)
            delta = _sub(p, nearest)
            distance = _dot(delta, delta)
            # Include the radius boundary and retain the first face on ties.
            if distance < limit or (distance == limit and result is None):
                limit = distance
                result = nearest, normal
        if result is not None:
            nearest, normal = result
            return tuple(map(float, nearest)), normal
        return None


def grow_vines(triangles, roots, *, standoff_m=0.05, step_m=0.15,
               steps=50, seed=0, branch_probability=0.1, min_spacing_m=0.1,
               max_branches=16, search_radius_m=None, upward_bias=0.8):
    """Grow bounded, seeded paths; terminate when projection or spacing fails.

    Roots are read only until max_branches have been accepted.
    Search is limited to ``search_radius_m`` (default based on step/standoff).
    Branch origins share their parent's node; other nodes obey minimum spacing,
    except consecutive nodes on the same branch. Ties use input triangle order.
    A step or standoff that produces a non-finite coordinate raises ValueError.
    """
    if search_radius_m is None:
        search_radius_m = max(step_m * 2, standoff_m * 3, 0.25)
    values = (standoff_m, step_m, min_spacing_m, search_radius_m, branch_probability, upward_bias)
    if (not all(math.isfinite(v) for v in values) or standoff_m < 0 or step_m <= 0
            or min_spacing_m < 0 or search_radius_m <= 0 or not 0 <= branch_probability <= 1
            or not 0 <= upward_bias <= 1 or not isinstance(steps, int) or steps < 0
            or not isinstance(max_branches, int) or max_branches < 0):
        raise ValueError('invalid growth parameters')
    surface = _Surface(triangles, search_radius_m)
    rng = random.Random(seed)
    if max_branches == 0:
        return []
    branches, occupied, queue = [], [], []
    for root in roots:
        if len(root) != 3 or not all(math.isfinite(x) for x in root):
            raise ValueError('roots must contain finite 3D points')
        hit = surface.project(root)
        if hit is None:
            continue
        point, normal = hit
        point = _offset(point, normal, standoff_m)
        if any(math.dist(point, p) < min_spacing_m for p in occupied):
            continue
        occupied.append(point)
        queue.append((point, normal, None))
        if len(queue) >= max_branches:
            break
    while queue and len(branches) < max_branches:
        point, normal, direction = queue.pop(0)
        branch = [(point, normal)]
        branches.append(branch)
        for _ in range(steps):
            up = _sub((0, 1, 0), _mul(normal, normal[1]))
            up = _unit(up)
            if direction is None:
                direction = up or _unit(_cross(normal, (1, 0, 0))) or _unit(_cross(normal, (0, 1, 0)))
            tangent = _unit(_sub(direction, _mul(normal, _dot(direction, normal))))
            if tangent is None:
                tangent = up
            if tangent is None:
                break
            if up is not None:
                tangent = _unit(_add(tangent, _mul(up, upward_bias * 0.25))) or tangent
            hit = surface.project(_offset(point, tangent, step_m))
            if hit is None:
                break
            projected, new_normal = hit
            new_point = _offset(projected, new_normal, standoff_m)
            if new_point == point:
                break
            # Ignore only the current node for the normal forward step.
            if any(p != point and math.dist(new_point, p) < min_spacing_m for p in occupied):
                break
            point, normal, direction = new_point, new_normal, tangent
            branch.append((point, normal))
            occupied.append(point)
            if len(branches) + len(queue) < max_branches and rng.random() < branch_probability:
                side = _unit(_cross(normal, tangent))
                if side is not None:
                    queue.append((point, normal, _mul(side, rng.choice((-1, 1)))))
    return branches
