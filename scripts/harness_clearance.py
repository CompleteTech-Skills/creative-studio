"""Pairwise collision screening for sampled harness paths in board-local metres.

Every pair of segments from distinct wires is checked, including endpoints.
Circular bundles use their centreline distance and summed radii. Ribbon runs
use an oriented rectangular cross-section. A closest-point projection gives a
conservative cross-section envelope. ``intersection`` means the centerlines
touch or cross, or two circular bundles' radii overlap. ``warning`` means a
ribbon envelope overlaps or the requested clearance band is entered. Ribbon
envelope overlap is conservative and should be confirmed with a more detailed
geometric review when it matters. Pair work is bounded.
"""
import math

MAX_PAIRS = 1_000_000
MAX_RUNS = 100_000
MAX_MAGNITUDE = 1_000_000


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{label} must be a finite number')
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f'{label} must be finite and within supported range') from exc
    if not math.isfinite(result) or abs(result) > MAX_MAGNITUDE:
        raise ValueError(f'{label} must be finite and within supported range')
    return result


def _point(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError('path positions must be XYZ triples')
    return tuple(_number(x, 'path position') for x in value)


def _unit(v):
    length = math.hypot(*v)
    if not math.isfinite(length) or length == 0:
        raise ValueError('ribbon orientation must define a nondegenerate frame')
    return tuple(x / length for x in v)


def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0])


def _dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


def _segments(path):
    result = []
    for index, (a, b) in enumerate(zip(path, path[1:])):
        delta = tuple(y-x for x, y in zip(a, b))
        if not math.isfinite(math.hypot(*delta)):
            raise ValueError('segment length is outside supported range')
        result.append((index, a, b))
    return result


def _segment_distance(p1, q1, p2, q2):
    """Closest Euclidean distance between closed 3D segments."""
    u = tuple(q1[i] - p1[i] for i in range(3))
    v = tuple(q2[i] - p2[i] for i in range(3))
    w = tuple(p1[i] - p2[i] for i in range(3))
    a, b, c = _dot(u, u), _dot(u, v), _dot(v, v)
    d, e = _dot(u, w), _dot(v, w)
    denom = a*c - b*b
    eps = 1e-30 * max(a*c, 1.0)
    if a == 0 and c == 0:
        return math.dist(p1, p2), w, u, v
    if a == 0:
        s, t = 0.0, min(1.0, max(0.0, e/c))
    elif c == 0:
        s, t = min(1.0, max(0.0, -d/a)), 0.0
    else:
        s = min(1.0, max(0.0, (b*e - c*d)/denom)) if denom > eps else 0.0
        t = (b*s + e) / c
        if t < 0:
            t, s = 0.0, min(1.0, max(0.0, -d/a))
        elif t > 1:
            t, s = 1.0, min(1.0, max(0.0, (b-d)/a))
    delta = tuple(w[i] + s*u[i] - t*v[i] for i in range(3))
    return math.hypot(*delta), delta, u, v


def _parse_run(run, seen):
    if not isinstance(run, dict):
        raise ValueError('each run must be a mapping')
    wire_id = run.get('wire_id')
    if not isinstance(wire_id, str) or not wire_id.strip() or wire_id in seen:
        raise ValueError('wire_id values must be unique nonempty strings')
    seen.add(wire_id)
    if run.get('frame') != 'board_local_m':
        raise ValueError('path frame must be board_local_m')
    raw_path = run.get('path_m')
    if not isinstance(raw_path, (list, tuple)) or len(raw_path) < 2:
        raise ValueError('path_m must contain at least two positions')
    path = tuple(_point(p) for p in raw_path)
    if 'radius_m' in run and 'ribbon' in run:
        raise ValueError('specify either radius_m or ribbon')
    if 'ribbon' in run:
        ribbon = run['ribbon']
        if not isinstance(ribbon, dict):
            raise ValueError('ribbon must be a mapping')
        width = _number(ribbon.get('width_m'), 'ribbon width')
        thick = _number(ribbon.get('thickness_m'), 'ribbon thickness')
        axis = _unit(_point(ribbon.get('width_axis')))
        if width <= 0 or thick <= 0:
            raise ValueError('ribbon dimensions must be positive')
        segments = _segments(path)
        for _, a, b in segments:
            tangent = _unit(tuple(b[i]-a[i] for i in range(3)))
            projected = tuple(axis[i] - _dot(axis, tangent)*tangent[i] for i in range(3))
            if math.hypot(*projected) <= 1e-12:
                raise ValueError('ribbon orientation is parallel to its segment')
        cross_radius = math.hypot(width / 2, thick / 2)
        return wire_id, path, cross_radius, (width, thick, axis), segments
    radius = _number(run.get('radius_m'), 'bundle radius')
    if radius < 0:
        raise ValueError('bundle radius must be nonnegative')
    return wire_id, path, radius, None, _segments(path)


def _ribbon_support(ribbon, tangent, toward):
    width, thickness, hint = ribbon
    tangent = _unit(tangent)
    width_axis = _unit(tuple(hint[i] - _dot(hint, tangent)*tangent[i] for i in range(3)))
    thick_axis = _unit(_cross(tangent, width_axis))
    n = _unit(toward)
    return abs(_dot(n, width_axis))*width/2 + abs(_dot(n, thick_axis))*thickness/2


def check_clearance(runs, required_clearance_m=0, max_pairs=MAX_PAIRS):
    """Return deterministic segment-pair separation reports.

    ``min_separation_m`` is between centerlines. ``required_clearance_m`` is
    the requested surface-to-surface gap. Circular bundles are classified
    exactly by their radii. Ribbon cross-sections use their oriented support
    envelope at the closest-point direction; envelope overlap is reported as a
    warning and is called out in the module documentation.
    """
    required = _number(required_clearance_m, 'required clearance')
    if required < 0:
        raise ValueError('required clearance must be nonnegative')
    if isinstance(max_pairs, bool) or not isinstance(max_pairs, int) or max_pairs < 1:
        raise ValueError('max_pairs must be a positive integer')
    if not isinstance(runs, (list, tuple)):
        raise ValueError('runs must be a list or tuple')
    if len(runs) > MAX_RUNS:
        raise ValueError('clearance check budget exceeded')
    seen = set()
    parsed = [_parse_run(run, seen) for run in runs]
    parsed.sort(key=lambda r: r[0])
    pair_count = sum(len(parsed[i][4]) * len(parsed[j][4])
                     for i in range(len(parsed)) for j in range(i+1, len(parsed)))
    if pair_count > max_pairs:
        raise ValueError('clearance check budget exceeded')
    reports = []
    for i, first in enumerate(parsed):
        for second in parsed[i+1:]:
            for ia, a0, a1 in first[4]:
                for ib, b0, b1 in second[4]:
                    distance, delta, u, v = _segment_distance(a0, a1, b0, b1)
                    radius = first[2] + second[2]
                    if first[3] is not None or second[3] is not None:
                        direction = delta if distance else (0.0, 1.0, 0.0)
                        envelope = 0.0
                        for run, tangent in ((first, u), (second, v)):
                            if run[3] is not None:
                                envelope += _ribbon_support(run[3], tangent, direction)
                        if first[3] is None:
                            radius = envelope + first[2]
                        elif second[3] is None:
                            radius = envelope + second[2]
                        else:
                            radius = envelope
                    gap = distance - radius
                    if gap <= 0 and (distance == 0 or (first[3] is None and second[3] is None)):
                        status = 'intersection'
                    elif gap <= required:
                        # The ribbon support projection is an envelope bound.
                        # It can prove a clearance failure, but only a centerline
                        # crossing proves contact without a full box-distance test.
                        status = 'warning'
                    else:
                        status = 'clear'
                    reports.append({'wire_ids': [first[0], second[0]],
                                    'segments': [ia, ib],
                                    'min_separation_m': distance,
                                    'required_clearance_m': required,
                                    'status': status})
    return reports
