"""Analytical planar four-bar linkage geometry, independent of rig backends."""

from dataclasses import dataclass
import math
import sys


class FourBarError(ValueError):
    """A linkage configuration has no unique, regular intersection.

    ``code`` is one of ``unreachable``, ``singular``, or
    ``coincident_centers``. All diagnostics are finite text.
    """

    def __init__(self, code):
        self.code = code
        super().__init__(f"four-bar configuration: {code}")


@dataclass(frozen=True)
class FourBarResult:
    input_pivot: tuple[float, float]
    output_pivot: tuple[float, float]
    input_angle: float
    coupler_angle: float
    output_angle: float


def _scaled_gap(end, start, displacement, scale):
    # Sum before scaling so cancellation preserves the direction of short gaps.
    try:
        return math.fsum((end, -start, -displacement)) / scale
    except OverflowError:
        # A power-of-two reduction leaves room for all three terms.
        return math.fsum((end / 4, -start / 4, -displacement / 4)) / (scale / 4)


def solve_four_bar(fixed_input, fixed_output, input_length, coupler_length,
                   output_length, input_angle, branch):
    """Solve a four-bar in the XY plane, with angles measured from +X.

    The input link runs from fixed_input to input_pivot, the coupler from
    input_pivot to output_pivot, and the output link from fixed_output to
    output_pivot. ``elbow_up`` chooses the intersection left of the directed
    line from input_pivot to fixed_output; ``elbow_down`` chooses its right.
    Tangencies are singular and coincident centers have no unique branch.
    Lengths must be positive; all inputs and resulting coordinates must be
    finite. Near-degenerate configurations within floating-point tolerance
    are reported as singular or coincident instead of selecting a branch.
    If the returned links cannot preserve their requested lengths and local
    directions to relative precision 2e-12, a ValueError is raised.
    """
    try:
        a = tuple(float(v) for v in fixed_input)
        d = tuple(float(v) for v in fixed_output)
        crank, coupler, rocker = (float(input_length), float(coupler_length),
                                  float(output_length))
        theta = float(input_angle)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("expected finite planar coordinates, lengths and angle") from exc
    if (len(a) != 2 or len(d) != 2 or
            not all(math.isfinite(v) for v in (*a, *d, crank, coupler, rocker, theta)) or
            min(crank, coupler, rocker) <= 0 or branch not in ('elbow_up', 'elbow_down')):
        raise ValueError("expected finite planar coordinates, positive lengths and an explicit branch")

    # Work in a translated, dimensionless frame to avoid squared-length
    # overflow and make the tolerance relative to the linkage dimensions.
    dx, dy = d[0] - a[0], d[1] - a[1]
    if not math.isfinite(dx) or not math.isfinite(dy):
        raise ValueError("linkage coordinates exceed the finite numeric range")
    scale = max(abs(dx), abs(dy), crank, coupler, rocker)
    cos_theta, sin_theta = math.cos(theta), math.sin(theta)
    crank_x, crank_y = crank * cos_theta, crank * sin_theta
    bx, by = crank_x / scale, crank_y / scale
    vx = _scaled_gap(d[0], a[0], crank_x, scale)
    vy = _scaled_gap(d[1], a[1], crank_y, scale)
    distance = math.hypot(vx, vy)
    r, s = coupler / scale, rocker / scale
    tol = 64 * sys.float_info.epsilon
    if distance <= tol:
        raise FourBarError('coincident_centers')
    radius_delta = (coupler - rocker) / scale
    outer, inner = r + s, abs(radius_delta)
    if distance > outer + tol or distance < inner - tol:
        raise FourBarError('unreachable')
    if abs(distance - outer) <= tol or abs(distance - inner) <= tol:
        raise FourBarError('singular')

    # Heron's factored expression is stable close to either toggle.
    along = (distance + radius_delta * outer / distance) / 2
    height = math.sqrt((outer - distance) * (outer + distance) *
                       (distance - inner) * (distance + inner)) / (2 * distance)
    ux, uy = vx / distance, vy / distance
    side = 1 if branch == 'elbow_up' else -1
    cx = bx + along * ux - side * height * uy
    cy = by + along * uy + side * height * ux
    b = (a[0] + crank_x, a[1] + crank_y)
    c = (a[0] + cx * scale, a[1] + cy * scale)
    if not all(math.isfinite(v) for v in (*b, *c)):
        raise ValueError("linkage coordinates exceed the finite numeric range")
    # Check the world-space vectors against both the local solution and the
    # requested lengths: either construction or coordinate rounding can lose
    # precision, and lengths alone cannot detect a change in direction.
    # Check the local crank separately because a subnormal component
    # can lose precision even when the world pivot is accurate.
    if math.hypot(bx * scale / crank - cos_theta, by * scale / crank - sin_theta) > 2e-12:
        raise ValueError("insufficient precision for normalized crank")
    actual = tuple(((q[0] - p[0]) / unit, (q[1] - p[1]) / unit)
                   for p, q, unit in ((a, b, crank), (b, c, scale), (d, c, scale)))
    expected = ((cos_theta, sin_theta), (cx - bx, cy - by),
                (cx - dx / scale, cy - dy / scale))
    for (x, y), (ex, ey), target in zip(actual, expected, (1.0, r, s)):
        length = math.hypot(ex, ey)
        if (not all(math.isfinite(v) for v in (x, y)) or length == 0 or target == 0 or
                math.hypot(x - ex, y - ey) / length > 2e-12 or
                abs(math.hypot(x, y) / target - 1) > 2e-12):
            raise ValueError("insufficient precision for world coordinates")
    # Use normalized vectors for the orientation test to avoid overflow.
    (ix, iy), (kx, ky), (ox, oy) = actual
    # Compare the returned centers directly. Subtracting the two normalized
    # links can itself rotate a short gap even when both lengths are correct.
    world_vx = _scaled_gap(d[0], b[0], 0.0, scale)
    world_vy = _scaled_gap(d[1], b[1], 0.0, scale)
    if math.hypot(world_vx - vx, world_vy - vy) / distance > 2e-12:
        raise ValueError("insufficient precision for center separation")
    vx, vy = world_vx, world_vy
    vlen, klen = math.hypot(vx, vy), math.hypot(kx, ky)
    if (vlen == 0 or klen == 0 or
            side * ((vx / vlen) * (ky / klen) -
                    (vy / vlen) * (kx / klen)) <= 0):
        raise ValueError("insufficient precision for branch orientation")
    return FourBarResult(b, c, math.atan2(iy, ix),
                         math.atan2(ky, kx), math.atan2(oy, ox))
