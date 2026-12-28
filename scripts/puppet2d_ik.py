"""Planar pixel-space IK without a mesh or external dependencies.

Joints are ordered root to tip. Results contain world-space (x, y) tuples and
an endpoint-to-target residual in pixels. The positive bend sign places the
elbow to the left of the root-to-target vector in the supplied coordinates.
FABRIK limits are signed turns from one segment to the next, in radians, in
[-pi, pi]; there is no absolute root orientation limit. A previous result
can be passed as joints with a new root to seed a moving-root world pin.
Both solvers raise ValueError if world-coordinate precision cannot preserve
a segment length to within 1e-8 relative error. The two-link solver also
raises ValueError if rounding loses a reflected pin's bend. FABRIK raises
ValueError if a returned turn would miss its limits by more than 1e-12 radians.
Constrained FABRIK is iterative and may stop at a local minimum; its residual
is authoritative even when the iteration budget is exhausted.
"""
from dataclasses import dataclass
from fractions import Fraction
import math


@dataclass(frozen=True)
class IKResult:
    joints: tuple
    residual: float
    iterations: int


def _point(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 2 or
            any(type(x) not in (int, float) or not math.isfinite(x) for x in value)):
        raise ValueError('points must contain two finite coordinates')
    return (float(value[0]), float(value[1]))


def _input(joints, target, root):
    if not isinstance(joints, (tuple, list)) or len(joints) < 3:
        raise ValueError('a chain needs at least two segments')
    points = tuple(_point(p) for p in joints)
    target = _point(target)
    root = points[0] if root is None else _point(root)
    lengths = [math.dist(a, b) for a, b in zip(points, points[1:])]
    if any(not math.isfinite(length) or length <= 0 for length in lengths):
        raise ValueError('segment lengths must be finite and positive')
    if not math.isfinite(sum(lengths)):
        raise ValueError('chain length must be finite')
    return points, target, root, lengths


def _unit(dx, dy, fallback=(1.0, 0.0)):
    length = math.hypot(dx, dy)
    return (dx / length, dy / length) if length else fallback


def _turn(angle, previous):
    return math.remainder(angle - previous, math.tau)


def _project_turn(turn, bounds):
    lo, hi = bounds
    if lo <= turn <= hi:
        return turn
    return min(bounds, key=lambda bound: abs(_turn(turn, bound)))


def _within_limits(points, limits):
    # Compare measured headings modulo a full revolution so that both
    # representations of a folded joint satisfy the same half-turn limit.
    previous = math.atan2(points[1][1]-points[0][1], points[1][0]-points[0][0])
    for a, b, bounds in zip(points[1:], points[2:], limits):
        angle = math.atan2(b[1]-a[1], b[0]-a[0])
        turn = _turn(angle, previous)
        if abs(_turn(turn, _project_turn(turn, bounds))) > 1e-12:
            return False
        previous = angle
    return True


def _preserves_lengths(points, lengths):
    return all(math.isclose(math.dist(a, b), length, rel_tol=1e-8)
               for a, b, length in zip(points, points[1:], lengths))


def _sqrt_fraction(value):
    # Scale before conversion so the square need not fit in a float.
    exponent = (value.numerator.bit_length() - value.denominator.bit_length()) // 2
    scaled = value / (Fraction(2) ** (2 * exponent))
    return math.ldexp(math.sqrt(float(scaled)), exponent)


def _result(points, target, iterations, lengths, limits=None):
    # A pinned tip can still hide a link lost to world-space rounding.
    if not _preserves_lengths(points, lengths):
        raise ValueError("insufficient world-coordinate precision to preserve segment length")
    if limits is not None and not _within_limits(points, limits):
        raise ValueError("insufficient world-coordinate precision to preserve joint turn limits")
    return IKResult(tuple(points), math.dist(points[-1], target), iterations)


def solve_two_link(joints, target, *, bend_sign=1, root=None):
    """Solve two links analytically, clamping targets outside their reach."""
    points, target, root, lengths = _input(joints, target, root)
    if len(lengths) != 2 or type(bend_sign) is not int or bend_sign not in (-1, 1):
        raise ValueError('two links and a bend sign of +1 or -1 are required')
    if root == points[0] and target == points[-1]:
        # Test the supplied bend exactly so a nearly straight pin cannot
        # round to the wrong side. A collinear pin admits either sign.
        (rx, ry), (ex, ey), (tx, ty) = (map(Fraction, p) for p in points)
        dx, dy = tx-rx, ty-ry
        cross = dx*(ey-ry) - dy*(ex-rx)
        if bend_sign * cross >= 0:
            return _result(points, target, 1, lengths)

        # Rounded lengths can describe a straight chain. Reflect the elbow
        # by subtracting twice its exact projection onto the normal (-dy, dx).
        scale = 2*cross / (dx*dx + dy*dy)
        try:
            elbow = (float(ex + scale*dy), float(ey - scale*dx))
        except OverflowError as exc:
            raise ValueError("insufficient world-coordinate precision to reflect elbow") from exc
        x, y = map(Fraction, elbow)
        if bend_sign * (dx*(y-ry) - dy*(x-rx)) <= 0:
            raise ValueError("insufficient world-coordinate precision to preserve bend")
        return _result((root, elbow, target), target, 1, lengths)

    a, b = lengths
    dx, dy = target[0] - root[0], target[1] - root[1]
    distance = math.hypot(dx, dy)
    direction = _unit(dx, dy, _unit(points[1][0]-points[0][0], points[1][1]-points[0][1]))
    short, long = sorted(lengths)
    offset = distance - long
    # Subtract the two larger sides first so a tiny third side survives.
    inner_gap = distance - (long-short) if distance < long/2 else offset + short
    tip = target
    exact_bend = None
    if distance and min(abs(inner_gap), abs(offset-short)) <= 8 * math.ulp(long):
        def squared(p, q):
            return sum((Fraction(x)-Fraction(y))**2 for x, y in zip(p, q))

        first = squared(points[0], points[1])
        second = squared(points[1], points[2])
        short_sq, long_sq = (first, second) if a <= b else (second, first)
        distance_sq = squared(root, target)
        area_sq = 4*short_sq*distance_sq - (short_sq + distance_sq - long_sq)**2
        if area_sq > 0:
            exact_bend = (float((short_sq + distance_sq - long_sq) /
                                (2 * Fraction(distance))),
                          _sqrt_fraction(area_sq / (4*distance_sq)))
    if exact_bend is not None:
        projection, height = exact_bend
    elif inner_gap <= 0 or offset >= short:
        projection = -short if inner_gap <= 0 else short
        height = 0.0
        if inner_gap < 0 or offset > short:
            reach = long + projection
            # Recover the part of the short link lost in the sum. It can
            # be significant again when the root cancels most of the reach.
            correction = projection - (reach - long)
            tip = tuple((coord + reach*u) + correction*u
                        for coord, u in zip(root, direction))
    else:
        # Factor the cosine rule around the nearly equal sides. Near the
        # root those are the links, otherwise use the target and long link.
        if distance < long/2:
            projection = distance/2 + ((short-long)/distance) * (short/2+long/2)
        else:
            projection = offset + ((short-offset)/distance) * (short/2+offset/2)
        projection = max(-short, min(short, projection))
        height = math.sqrt(short-projection) * math.sqrt(short+projection)
    # Apply the short link's whole offset before rounding to world coordinates.
    anchor, along = (root, projection) if a <= b else (tip, -projection)
    height *= bend_sign
    elbow = (anchor[0] + (along*direction[0] - height*direction[1]),
             anchor[1] + (along*direction[1] + height*direction[0]))
    return _result((root, elbow, tip), target, 1, lengths)


def solve_fabrik(joints, target, *, root=None, limits=None, tolerance=1e-5, max_iterations=1000):
    """Solve a chain using bounded FABRIK, projecting relative joint limits.

    ``limits`` has one (minimum, maximum) pair per internal joint; omitted
    limits allow all turns. ``root`` translates the seed pose before solving.
    The returned pose always obeys lengths and limits, even if unreachable.
    """
    points, target, root, lengths = _input(joints, target, root)
    if (type(max_iterations) is not int or max_iterations < 1 or
            type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance <= 0):
        raise ValueError('iteration count and tolerance must be positive')
    if limits is None:
        limits = [(-math.pi, math.pi)] * (len(lengths)-1)
    if not isinstance(limits, (list, tuple)) or len(limits) != len(lengths)-1:
        raise ValueError('one limit pair is required per internal joint')
    checked = []
    for limit in limits:
        lo, hi = _point(limit)
        if not -math.pi <= lo <= hi <= math.pi:
            raise ValueError('limits must be ordered within [-pi, pi]')
        checked.append((lo, hi))
    if root == points[0]:
        points = list(points)
    else:
        x, y = points[0]
        # Keep low bits of the local offset until the new root is added.
        try:
            points = [(math.fsum((px, -x, root[0])), math.fsum((py, -y, root[1])))
                      for px, py in points]
        except OverflowError as exc:
            raise ValueError("insufficient world-coordinate precision to translate pose") from exc

    def forward(candidate):
        result = [root]
        previous_angle = None
        for i, length in enumerate(lengths):
            dx = candidate[i+1][0]-result[i][0]
            dy = candidate[i+1][1]-result[i][1]
            if dx == dy == 0:
                dx = points[i+1][0]-points[i][0]
                dy = points[i+1][1]-points[i][1]
            angle = math.atan2(dy, dx)
            if previous_angle is not None:
                turn = _turn(angle, previous_angle)
                angle = previous_angle + _project_turn(turn, checked[i-1])
            result.append((result[-1][0]+length*math.cos(angle),
                           result[-1][1]+length*math.sin(angle)))
            previous_angle = angle
        return result

    # Reconstructing an already valid pin with sin/cos can displace a
    # short link by more than its length near the origin.
    if (math.dist(points[-1], target) <= tolerance and
            _preserves_lengths(points, lengths) and
            _within_limits(points, checked)):
        return _result(points, target, 0, lengths, checked)
    best = forward(points)
    best_error = math.dist(best[-1], target)
    if best_error <= tolerance:
        return _result(best, target, 0, lengths, checked)

    # The backward pass replaces the tip, so only the remaining joints
    # determine whether the chain starts at a collinear fixed point.
    dx, dy = target[0]-root[0], target[1]-root[1]
    first = _unit(points[1][0]-root[0], points[1][1]-root[1])
    ux, uy = _unit(dx, dy, first)

    def lateral_offset(p):
        return (p[1]-root[1])*ux - (p[0]-root[0])*uy

    def lateral_roundoff(p):
        # Subtraction of world coordinates and the two products in the cross
        # product can each contribute rounding at their respective scales.
        return 4 * sum(math.ulp(v) for v in
                       (p[0], p[1], root[0], root[1],
                        p[0]-root[0], p[1]-root[1]))

    if all(abs(lateral_offset(p)) <= lateral_roundoff(p) for p in points[1:-1]):
        # Keep the last joint on its previous side of the root-to-tip line.
        # When the tip lands on that joint, the backward fallback already
        # preserves the old link direction if it points off axis.
        tip_offset = lateral_offset(points[-1])
        scale = sum(lengths)*0.01
        tip_roundoff = lateral_roundoff(points[-1])
        if tip_offset > tip_roundoff:
            scale = -scale
        if target == points[-2] and abs(tip_offset) > tip_roundoff:
            scale = 0.0
        points = [p if i in (0, len(points)-1) else
                  (p[0]-uy*scale*math.sin(math.pi*i/len(lengths)),
                   p[1]+ux*scale*math.sin(math.pi*i/len(lengths)))
                  for i, p in enumerate(points)]
    candidate = forward(points)
    error = math.dist(candidate[-1], target)
    if error < best_error:
        best, best_error = candidate, error
    for iteration in range(1, max_iterations+1):
        previous_child = points[-1]
        points[-1] = target
        for i in range(len(lengths)-1, -1, -1):
            parent, child = points[i], points[i+1]
            # If the moved child lands on its parent, keep the old bend.
            reference = previous_child if parent == child else child
            ux, uy = _unit(parent[0]-reference[0], parent[1]-reference[1])
            previous_child = parent
            points[i] = (points[i+1][0]+lengths[i]*ux, points[i+1][1]+lengths[i]*uy)
        points = forward(points)
        error = math.dist(points[-1], target)
        if error < best_error:
            best, best_error = points[:], error
        if best_error <= tolerance:
            break
    return _result(best, target, iteration, lengths, checked)
