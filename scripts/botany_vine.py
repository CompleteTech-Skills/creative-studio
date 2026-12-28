"""Deterministic surface-following paths on an oriented triangle mesh.

``grow_vines`` returns branches of (position, outward unit normal) pairs. Mesh
winding defines outward; callers must supply a consistently oriented surface.
Distances and coordinates are in metres. No geometry or assets are generated.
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


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _unit(a):
    length = math.sqrt(_dot(a, a))
    return _mul(a, 1 / length) if length > 1e-12 else None


def _closest_edge(p, a, b):
    # Shared edges must produce identical points regardless of face winding.
    if b < a:
        a, b = b, a
    edge = _sub(b, a)
    return _add(a, _mul(edge, _dot(_sub(p, a), edge) / _dot(edge, edge)))


def _edge_roundoff(*dots):
    if isinstance(dots[0], Fraction):
        return 0
    # The edge predicates subtract products of dot products. Allow for
    # rounding in both the dot products and their subsequent multiplication.
    return 16 * math.ulp(1.0) * max(map(abs, dots)) ** 2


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
    if vc <= _edge_roundoff(d1, d2, d3, d4) and d1 >= 0 and d3 <= 0:
        return _closest_edge(p, a, b)
    cp = _sub(p, c)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5*d2 - d1*d6
    if vb <= _edge_roundoff(d1, d2, d5, d6) and d2 >= 0 and d6 <= 0:
        return _closest_edge(p, a, c)
    va = d3*d6 - d5*d4
    if va <= _edge_roundoff(d3, d4, d5, d6) and d4-d3 >= 0 and d5-d6 >= 0:
        return _closest_edge(p, b, c)
    denom = 1 / (va + vb + vc)
    return _add(a, _add(_mul(ab, vb*denom), _mul(ac, vc*denom)))


def _exact_distance2(point, face):
    # Reproject from the original coordinates. Converting a rounded nearest
    # point to fractions would preserve the very error we need to resolve.
    p, a, b, c = (tuple(map(Fraction, v)) for v in (point, *face[:3]))
    delta = _sub(p, _closest(p, a, b, c))
    return _dot(delta, delta)


class _Surface:
    def __init__(self, triangles, cell):
        self.cell = cell
        self.faces = []
        self.cells = {}
        entries = 0
        for triangle in triangles:
            if len(triangle) != 3 or any(len(v) != 3 or not all(math.isfinite(x) for x in v) for v in triangle):
                raise ValueError('triangles must contain finite 3D vertices')
            a, b, c = (tuple(v) for v in triangle)
            normal = _unit(_cross(_sub(b, a), _sub(c, a)))
            if normal is None:
                continue
            lo = [math.floor(min(v[i] for v in (a, b, c)) / cell) for i in range(3)]
            hi = [math.floor(max(v[i] for v in (a, b, c)) / cell) for i in range(3)]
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
        center = [math.floor(v / self.cell) for v in point]
        candidates = set()
        for x in range(center[0]-1, center[0]+2):
            for y in range(center[1]-1, center[1]+2):
                for z in range(center[2]-1, center[2]+2):
                    candidates.update(self.cells.get((x, y, z), ()))
        result = None
        best = None
        limit = self.cell**2
        limit_exact = None
        best_scale = self.cell
        for index in sorted(candidates):
            a, b, c, normal = self.faces[index]
            nearest = _closest(point, a, b, c)
            delta = _sub(point, nearest)
            distance = _dot(delta, delta)
            # Projection can lose precision even near zero on large faces.
            # Use the coordinate scale to trigger exact comparison, never
            # to declare a tie. The initial radius limit is inclusive.
            scale = max(abs(x) for v in (point, a, b, c) for x in v)
            error = 64 * math.ulp(max(scale, best_scale))
            exact = None
            if math.isclose(distance, limit, abs_tol=error * (math.sqrt(limit) + error)):
                if limit_exact is None:
                    limit_exact = (Fraction(self.cell)**2 if best is None else
                                   _exact_distance2(point, self.faces[best]))
                exact = _exact_distance2(point, self.faces[index])
                if exact > limit_exact or (exact == limit_exact and best is not None):
                    continue
            elif distance > limit:
                continue
            best = index
            best_scale = scale
            limit, limit_exact = distance, exact
            result = nearest, normal
        return result


def grow_vines(triangles, roots, *, standoff_m=0.05, step_m=0.15,
               steps=50, seed=0, branch_probability=0.1, min_spacing_m=0.1,
               max_branches=16, search_radius_m=None, upward_bias=0.8):
    """Grow bounded, seeded paths; terminate when projection or spacing fails.

    Search is limited to ``search_radius_m`` (default based on step/standoff).
    Branch origins share their parent's node; other nodes obey minimum spacing,
    except consecutive nodes on the same branch. Ties use input triangle order.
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
    branches, occupied, queue = [], [], []
    spacing2 = min_spacing_m ** 2
    for root in roots:
        if len(root) != 3 or not all(math.isfinite(x) for x in root):
            raise ValueError('roots must contain finite 3D points')
        hit = surface.project(root)
        if hit is None:
            continue
        point, normal = hit
        point = _add(point, _mul(normal, standoff_m))
        if any(_dot(_sub(point, p), _sub(point, p)) < spacing2 for p in occupied):
            continue
        if len(queue) >= max_branches:
            break
        occupied.append(point)
        queue.append((point, normal, None))
    while queue and len(branches) < max_branches:
        point, normal, direction = queue.pop(0)
        branch = [(point, normal)]
        branches.append(branch)
        for _ in range(steps):
            up = _sub((0, 0, 1), _mul(normal, normal[2]))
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
            hit = surface.project(_add(point, _mul(tangent, step_m)))
            if hit is None:
                break
            projected, new_normal = hit
            new_point = _add(projected, _mul(new_normal, standoff_m))
            if _dot(_sub(new_point, point), _sub(new_point, point)) < 1e-16:
                break
            # Ignore only the current node for the normal forward step.
            if any(p != point and _dot(_sub(new_point, p), _sub(new_point, p)) < spacing2 for p in occupied):
                break
            point, normal, direction = new_point, new_normal, tangent
            branch.append((point, normal))
            occupied.append(point)
            if len(branches) + len(queue) < max_branches and rng.random() < branch_probability:
                side = _unit(_cross(normal, tangent))
                if side is not None:
                    queue.append((point, normal, _mul(side, rng.choice((-1, 1)))))
    return branches
