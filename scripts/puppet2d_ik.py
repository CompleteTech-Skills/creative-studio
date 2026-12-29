"""Planar pixel-space IK without a mesh or external dependencies.

Joints are ordered root to tip. Results contain world-space (x, y) tuples and
an endpoint-to-target residual in pixels. The positive bend sign places the
elbow to the left of the root-to-target vector in the supplied coordinates.
FABRIK limits are signed turns from one segment to the next, in radians, in
[-pi, pi]; there is no absolute root orientation limit. A previous result
can be passed as joints with a new root to seed a moving-root world pin.
Integer coordinates must be exactly representable as finite floats.
Both solvers raise ValueError if world-coordinate precision cannot preserve
a segment length to within 1e-8 relative error. The two-link solver also
raises ValueError if rounding loses or reverses a required bend. FABRIK raises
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
            any(type(x) not in (int, float) for x in value)):
        raise ValueError('points must contain two finite coordinates')
    message = 'coordinates must be exactly representable as finite floats'
    try:
        point = (float(value[0]), float(value[1]))
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not all(map(math.isfinite, point)) or point != tuple(value):
        raise ValueError(message)
    return point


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
    if math.isinf(dx) or math.isinf(dy):
        dx = math.copysign(1.0, dx) if math.isinf(dx) else 0.0
        dy = math.copysign(1.0, dy) if math.isinf(dy) else 0.0
    length = math.hypot(dx, dy)
    if math.isinf(length) and math.isfinite(dx) and math.isfinite(dy):
        dx, dy = dx/2, dy/2
        length = math.hypot(dx, dy)
    return (dx / length, dy / length) if length else fallback


def _distance_key(a, b):
    # Compare exact unscaled distances when finite and scaled distances on overflow.
    if not (all(map(math.isfinite, a)) and all(map(math.isfinite, b))):
        return (2, 0.0)
    distance = math.dist(a, b)
    if math.isfinite(distance):
        return (0, distance)
    return (1, math.hypot(a[0]*0.25 - b[0]*0.25, a[1]*0.25 - b[1]*0.25))


def _direction_delta(point, origin):
    # A common scale preserves heading when a coordinate difference overflows.
    dx, dy = point[0]-origin[0], point[1]-origin[1]
    if math.isinf(dx) or math.isinf(dy):
        return point[0]/2-origin[0]/2, point[1]/2-origin[1]/2
    return dx, dy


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
    rx, ry = map(Fraction, root)
    tx, ty = map(Fraction, target)
    dx, dy = tx-rx, ty-ry
    distance_sq = dx*dx + dy*dy

    def bent_result(elbow):
        # Check the rounded world coordinates, even when both lengths pass.
        x, y = map(Fraction, elbow)
        if bend_sign * (dx*(y-ry) - dy*(x-rx)) <= 0:
            raise ValueError("insufficient world-coordinate precision to preserve bend")
        return _result((root, elbow, target), target, 1, lengths)

    if root == points[0] and target == points[-1]:
        # A collinear pin admits either sign.
        ex, ey = map(Fraction, points[1])
        cross = dx*(ey-ry) - dy*(ex-rx)
        if bend_sign * cross >= 0:
            return _result(points, target, 1, lengths)

        # Rounded lengths can describe a straight chain. Reflect the elbow
        # by subtracting twice its exact projection onto the normal (-dy, dx).
        scale = 2*cross / distance_sq
        try:
            elbow = (float(ex + scale*dy), float(ey - scale*dx))
        except OverflowError as exc:
            raise ValueError("insufficient world-coordinate precision to reflect elbow") from exc
        return bent_result(elbow)

    def squared(p, q):
        return sum((Fraction(x)-Fraction(y))**2 for x, y in zip(p, q))

    # Keep the signed projection and the reach test exact. Even the order
    # of the links can be lost when their lengths round to the same float.
    first = squared(points[0], points[1])
    second = squared(points[1], points[2])
    twice_dot = first + distance_sq - second
    area_sq = 4*first*distance_sq - twice_dot**2
    if distance_sq:
        # The exact displacement can exceed the float range before normalization.
        scale = max(abs(dx), abs(dy))
        direction = _unit(float(dx/scale), float(dy/scale))
    else:
        direction = _unit(*_direction_delta(points[1], points[0]))
    if distance_sq and area_sq >= 0:
        scale = twice_dot / (2*distance_sq)
        px, py = rx + scale*dx, ry + scale*dy
        height = bend_sign * _sqrt_fraction(area_sq / (4*distance_sq))
        try:
            elbow = (float(px - Fraction(height*direction[1])),
                     float(py + Fraction(height*direction[0])))
        except OverflowError as exc:
            raise ValueError("insufficient world-coordinate precision to place elbow") from exc
        if area_sq:
            return bent_result(elbow)
        return _result((root, elbow, target), target, 1, lengths)

    # Outside reach, or at the root with no target direction, the links
    # are collinear. Use the original heading for the latter case.
    short, long = sorted(lengths)
    folded = distance_sq < first + second
    projection = -short if folded else short
    if folded and short > long/2:
        # Rationalize the small inner radius instead of subtracting two
        # nearly equal rounded lengths.
        reach = float(abs(first - second) / Fraction(long + short))
        correction = 0.0
    else:
        reach = long + projection
        # Recover the part of the short link lost in the sum. It can
        # be significant again when the root cancels most of the reach.
        correction = projection - (reach - long)
    tip = tuple((coord + reach*u) + correction*u for coord, u in zip(root, direction))
    anchor, along = (root, projection) if first <= second else (tip, -projection)
    elbow = tuple(coord + along*u for coord, u in zip(anchor, direction))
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

    constrained = any(bounds != (-math.pi, math.pi) for bounds in checked)
    dx, dy = _direction_delta(target, root)
    target_angle = math.atan2(dy, dx)

    def valid_pose(pose):
        return _preserves_lengths(pose, lengths) and _within_limits(pose, checked)

    def align_tip(pose, angles):
        # Projection can undo the same backward correction on every pass.
        # Rotating about the free root preserves all relative turns.
        tip = pose[-1]
        if target == root or tip == root or math.dist(tip, target) <= tolerance:
            return pose
        if all(map(math.isfinite, tip)):
            tip_dx, tip_dy = _direction_delta(tip, root)
        else:
            # Sum local link offsets so an overflowed tip keeps its heading.
            tip_dx = math.fsum(length*math.cos(angle) for angle, length in zip(angles, lengths))
            tip_dy = math.fsum(length*math.sin(angle) for angle, length in zip(angles, lengths))
            if tip_dx == tip_dy == 0:
                return pose
        rotation = target_angle - math.atan2(tip_dy, tip_dx)
        rotated = [root]
        for angle, length in zip(angles, lengths):
            rotated.append((rotated[-1][0]+length*math.cos(angle+rotation),
                            rotated[-1][1]+length*math.sin(angle+rotation)))
        # World-space rounding can spoil an otherwise valid rotation.
        if (_distance_key(rotated[-1], target) < _distance_key(tip, target) and
                (valid_pose(rotated) or not valid_pose(pose))):
            return rotated
        return pose

    def forward(candidate, root_angle=None):
        result = [root]
        angles = []
        for i, length in enumerate(lengths):
            dx, dy = _direction_delta(candidate[i+1], result[i])
            if dx == dy == 0:
                dx, dy = _direction_delta(points[i+1], points[i])
            angle = math.atan2(dy, dx)
            if i == 0 and root_angle is not None:
                angle = root_angle
            elif angles:
                turn = _turn(angle, angles[-1])
                angle = angles[-1] + _project_turn(turn, checked[i-1])
            result.append((result[-1][0]+length*math.cos(angle),
                           result[-1][1]+length*math.sin(angle)))
            angles.append(angle)
        return align_tip(result, angles) if constrained else result

    # Reconstructing an already valid pin with sin/cos can displace a
    # short link by more than its length near the origin.
    if math.dist(points[-1], target) <= tolerance and valid_pose(points):
        return _result(points, target, 0, lengths, checked)
    best = forward(points)
    best_error = _distance_key(best[-1], target)
    if best_error <= (0, tolerance):
        return _result(best, target, 0, lengths, checked)

    # The backward pass replaces the tip, so only the remaining joints
    # determine whether the chain starts at a collinear fixed point.
    first = _unit(*_direction_delta(points[1], root))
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
        if scale:
            def perturb(step):
                return [p if i in (0, len(points)-1) else
                        (p[0]-uy*step*math.sin(math.pi*i/len(lengths)),
                         p[1]+ux*step*math.sin(math.pi*i/len(lengths)))
                        for i, p in enumerate(points)]

            min_step = min(lateral_roundoff(p) for p in points[1:-1])
            step = scale
            while abs(step) > min_step or step == scale:
                for signed in (step, -step):
                    perturbed = perturb(signed)
                    if (all(math.isfinite(c) for p in perturbed for c in p) and
                            (step == scale or
                             any(abs(lateral_offset(p)) > lateral_roundoff(p)
                                 for p in perturbed[1:-1]))):
                        points = perturbed
                        step = 0.0
                        break
                if not step:
                    break
                step *= 0.5
    candidate = forward(points)
    error = _distance_key(candidate[-1], target)
    if error < best_error:
        best, best_error = candidate, error
    for iteration in range(1, max_iterations+1):
        previous_child = points[-1]
        points[-1] = target
        child_angle = None
        for i in range(len(lengths)-1, -1, -1):
            parent, child = points[i], points[i+1]
            # If the moved child lands on its parent, keep the old bend.
            reference = previous_child if parent == child else child
            vx, vy = _unit(*_direction_delta(parent, reference))
            if constrained:
                # Both headings point towards the tip. The child is fixed
                # on this pass, so subtract the bounded turn from its angle.
                angle = math.atan2(-vy, -vx)
                if child_angle is not None:
                    turn = _turn(child_angle, angle)
                    angle = child_angle - _project_turn(turn, checked[i])
                    vx, vy = -math.cos(angle), -math.sin(angle)
                child_angle = angle
            previous_child = parent
            points[i] = (points[i+1][0]+lengths[i]*vx, points[i+1][1]+lengths[i]*vy)
        points = forward(points, child_angle)
        error = _distance_key(points[-1], target)
        if error < best_error:
            best, best_error = points[:], error
        if best_error <= (0, tolerance):
            break
    return _result(best, target, iteration, lengths, checked)
