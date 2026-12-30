"""Analytical planar four-bar linkage geometry, independent of rig backends."""

from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
import math
import sys


class CouplerError(ValueError):
    """An angular coupler graph or sample is not evaluable."""

    def __init__(self, code, joint_id=None, sample_index=None):
        self.code = code
        self.joint_id = joint_id
        self.sample_index = sample_index
        detail = f"angular coupler evaluation: {code}"
        if joint_id is not None:
            detail += f" (joint {joint_id}"
            if sample_index is not None:
                detail += f", sample {sample_index}"
            detail += ")"
        super().__init__(detail)


def _finite_float(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        converted = float(value)
    except (OverflowError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


def evaluate_angular_couplers(assembly, driver_samples, *, phase_offsets=None,
                              max_samples=10000):
    """Propagate unwrapped angular samples through validated gear and belt records.

    Driver samples and the returned mapping use joint IDs and angle lists.
    Optional ``phase_offsets`` maps coupler IDs to radians without changing the
    closed CAD Assembly v1 document. A relation evaluates as ratio * driver +
    phase. At most ``max_samples`` samples may be supplied for one evaluation.
    """
    phase_offsets = {} if phase_offsets is None else phase_offsets
    if not isinstance(assembly, dict) or not isinstance(driver_samples, dict) or not isinstance(phase_offsets, dict):
        raise CouplerError('invalid_input')
    try:
        from cad_kinematics_contracts import validate_contract
        validate_contract(assembly, 'cad-assembly')
    except Exception as exc:
        raise CouplerError('invalid_assembly') from exc
    joints = {joint.get('id'): joint for joint in assembly.get('joints', [])
              if isinstance(joint, dict)}
    couplers = assembly.get('couplers', [])
    if not isinstance(couplers, list) or not isinstance(assembly.get('joints', []), list):
        raise CouplerError('invalid_input')
    if len(joints) != len(assembly.get('joints', [])):
        raise CouplerError('invalid_input')
    if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 0:
        raise CouplerError('invalid_sample_limit')
    sample_count = None
    values = {}
    for joint_id, samples in driver_samples.items():
        if joint_id not in joints or not isinstance(samples, (list, tuple)):
            raise CouplerError('missing_input', joint_id)
        if sample_count is None:
            sample_count = len(samples)
        if len(samples) != sample_count:
            raise CouplerError('sample_count', joint_id)
        if len(samples) > max_samples:
            raise CouplerError('sample_limit', joint_id)
        clean = []
        limits = joints[joint_id].get('limits', {}).get('angular_rad')
        for i, angle in enumerate(samples):
            converted = _finite_float(angle)
            if converted is None:
                raise CouplerError('invalid_sample', joint_id, i)
            if limits is not None and not limits[0] <= converted <= limits[1]:
                raise CouplerError('angular_limit', joint_id, i)
            clean.append(converted)
        values[joint_id] = clean
    if sample_count is None:
        raise CouplerError('missing_input')
    if sample_count * len(couplers) > max_samples:
        raise CouplerError('sample_limit')
    known_coupler_ids = {c.get('id') for c in couplers if isinstance(c, dict)}
    if set(phase_offsets) - known_coupler_ids:
        raise CouplerError('unknown_phase_offset')
    for coupler in couplers:
        if not isinstance(coupler, dict):
            raise CouplerError('invalid_coupler')
        kind, driver, driven = coupler.get('type'), coupler.get('driver'), coupler.get('driven')
        if kind not in ('gear', 'belt'):
            raise CouplerError('unsupported_type', driven)
        if driver not in joints or driven not in joints:
            raise CouplerError('missing_joint', driven)
        if driver == driven:
            raise CouplerError('cycle', driven)
        ratio = coupler.get('ratio')
        phase = phase_offsets.get(coupler.get('id'), 0.0)
        ratio_value, phase_value = _finite_float(ratio), _finite_float(phase)
        if ratio_value is None or ratio_value == 0 or phase_value is None:
            raise CouplerError('invalid_relation', driven)
    # Reject every directed cycle up front, including cycles whose joints also
    # have supplied samples. Otherwise propagation order could report a driver
    # conflict before exposing the invalid dependency graph.
    all_nodes = set()
    all_edges = {}
    for coupler in couplers:
        driver, driven = coupler['driver'], coupler['driven']
        all_nodes.update((driver, driven))
        all_edges.setdefault(driver, []).append(driven)
    indegree = {node: 0 for node in all_nodes}
    for children in all_edges.values():
        for child in children:
            indegree[child] += 1
    ready = [node for node, degree in indegree.items() if degree == 0]
    removed = 0
    while ready:
        node = ready.pop()
        removed += 1
        for child in all_edges.get(node, ()):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if removed != len(all_nodes):
        raise CouplerError('cycle')
    # A supplied value is an independent driver; never silently reconcile it
    # with a value arriving through a coupler.
    supplied = set(values)
    pending = list(couplers)
    while pending:
        remain = []
        progressed = False
        for coupler in pending:
            driver, driven = coupler['driver'], coupler['driven']
            if driver not in values:
                remain.append(coupler)
                continue
            if driven in supplied:
                raise CouplerError('conflicting_driver', driven)
            phase = _finite_float(phase_offsets.get(coupler['id'], 0.0))
            ratio = _finite_float(coupler['ratio'])
            output = [ratio * angle + phase for angle in values[driver]]
            for i, angle in enumerate(output):
                if not math.isfinite(angle):
                    raise CouplerError('nonfinite_motion', driven, i)
                limits = joints[driven].get('limits', {}).get('angular_rad')
                if limits is not None and not limits[0] <= angle <= limits[1]:
                    raise CouplerError('angular_limit', driven, i)
            if driven in values:
                raise CouplerError('conflicting_driver', driven)
            values[driven] = output
            progressed = True
        if not remain:
            break
        if not progressed:
            # Distinguish an unseeded graph from an actual directed cycle.
            graph = {}
            nodes = set()
            for edge in remain:
                graph.setdefault(edge['driver'], []).append(edge['driven'])
                nodes.update((edge['driver'], edge['driven']))
            indegree = {node: 0 for node in nodes}
            for children in graph.values():
                for child in children:
                    indegree[child] += 1
            ready = [node for node, degree in indegree.items() if degree == 0]
            removed = 0
            while ready:
                node = ready.pop()
                removed += 1
                for child in graph.get(node, ()):
                    indegree[child] -= 1
                    if indegree[child] == 0:
                        ready.append(child)
            code = 'cycle' if removed != len(nodes) else 'missing_input'
            raise CouplerError(code, remain[0]['driven'])
        pending = remain
    return {joint_id: list(samples) for joint_id, samples in values.items()}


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


def _crank_direction(theta):
    # Reduce to |x| < 1 by halving. Each double-angle step can double
    # the error, so keep enough extra digits even for huge finite angles.
    halves = max(0, math.frexp(theta)[1])
    with localcontext() as ctx:
        ctx.prec += max(0, Decimal.from_float(theta).adjusted()) + 10
        x = Decimal.from_float(theta) / (1 << halves)
        factor = -x * x
        cosine = cos_term = Decimal(1)
        sine = sin_term = x
        n = 2
        while True:
            cos_term = cos_term * factor / (n * (n - 1))
            sin_term = sin_term * factor / (n * (n + 1))
            updated = cosine + cos_term, sine + sin_term
            if updated == (cosine, sine):
                break
            cosine, sine = updated
            n += 2
        for _ in range(halves):
            cosine, sine = cosine * cosine - sine * sine, 2 * sine * cosine
        return cosine, sine


def _intersection(a, d, crank, theta, coupler, rocker, scale, side):
    # A rounded center distance can swamp the small gap at either toggle.
    # Keep guard digits from the original inputs through both link vectors.
    # The cutoff below allows about 14 digits of cancellation per subtraction.
    with localcontext(Context(prec=50)):
        unit = Decimal.from_float(scale)
        length = Decimal.from_float(crank)
        # Rounding trig functions before subtraction can rotate a short
        # center gap or change the height at a nearly tangent intersection.
        direction = _crank_direction(theta)
        # Round only after translation so a long crank can end exactly at zero.
        pivot = tuple(length.fma(v, Decimal.from_float(start))
                      for start, v in zip(a, direction))
        vx, vy = ((Decimal.from_float(end) - Decimal.from_float(start) - length * v) / unit
                  for start, end, v in zip(a, d, direction))
        r, s = Decimal.from_float(coupler) / unit, Decimal.from_float(rocker) / unit
        distance = (vx * vx + vy * vy).sqrt()
        tol = Decimal.from_float(64 * sys.float_info.epsilon)
        if distance <= tol:
            raise FourBarError('coincident_centers')
        outer, inner = r + s, abs(r - s)
        gap = min(outer - distance, distance - inner)
        if gap < -tol:
            raise FourBarError('unreachable')
        if gap <= tol:
            raise FourBarError('singular')

        along = (distance + (r - s) * outer / distance) / 2
        area4 = ((outer - distance) * (outer + distance) *
                 (distance - inner) * (distance + inner)).sqrt()
        height = side * area4 / (2 * distance)
        ux, uy = vx / distance, vy / distance
        kx, ky = along * ux - height * uy, along * uy + height * ux
        # Translate before rounding. The combined offset from a can
        # overflow or lose a short link even when both pivots fit.
        bx, by = pivot
        output = (float(bx + unit * kx), float(by + unit * ky))
        return ((float(bx), float(by)), output, (float(vx), float(vy)),
                (float(kx), float(ky)),
                (float(kx - vx), float(ky - vy)))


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
    scale = max(abs(dx), abs(dy), crank, coupler, rocker)
    # The fixed span can exceed float range even when both moving pivots
    # fit. Only cap the scale: _intersection subtracts the pivots in Decimal.
    if not math.isfinite(scale):
        scale = sys.float_info.max
    cos_theta, sin_theta = math.cos(theta), math.sin(theta)
    crank_x, crank_y = crank * cos_theta, crank * sin_theta
    bx, by = crank_x / scale, crank_y / scale
    side = 1 if branch == 'elbow_up' else -1
    b, c, (vx, vy), local_coupler, local_rocker = _intersection(
        a, d, crank, theta, coupler, rocker, scale, side)
    distance = math.hypot(vx, vy)
    r, s = coupler / scale, rocker / scale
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
    expected = ((cos_theta, sin_theta), local_coupler, local_rocker)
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
