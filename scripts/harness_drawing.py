"""Cut lengths and two-pose tension checks for sampled wire paths.

Each wire has string wire_id, from_connector and to_connector fields and a
path_m sequence of at least two XYZ points in meters. Pose mappings have two
pose names, each mapping every wire_id to its two endpoint positions in meters.
Paths and endpoints must already be evaluated in a common coordinate frame.
These checks do not evaluate joints, route wires, or detect pinching.
"""

from decimal import Context, Decimal, localcontext
import math
from itertools import chain, pairwise


def _point(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError('coordinates must be XYZ triples')
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in value):
        raise ValueError('coordinates must be finite numbers')
    try:
        point = tuple(float(x) for x in value)
    except OverflowError as exc:
        raise ValueError('coordinates must be finite numbers') from exc
    if not all(math.isfinite(x) for x in point):
        raise ValueError('coordinates must be finite numbers')
    return point


def _distance(a, b):
    length = math.dist(_point(a), _point(b))
    if not math.isfinite(length):
        raise ValueError('distance is not finite')
    return length


def _lengths(wires):
    if not isinstance(wires, (list, tuple)):
        raise ValueError('wires must be a sequence')
    lengths = []
    ids = set()
    for wire in wires:
        if not isinstance(wire, dict):
            raise ValueError('wire must be a mapping')
        for key in ('wire_id', 'from_connector', 'to_connector'):
            if not isinstance(wire.get(key), str) or not wire[key]:
                raise ValueError(f'{key} must be a nonempty string')
        if wire['wire_id'] in ids:
            raise ValueError('duplicate wire_id')
        ids.add(wire['wire_id'])
        path = wire.get('path_m')
        if not isinstance(path, (list, tuple)) or len(path) < 2:
            raise ValueError('path must contain at least two points')
        try:
            length = math.fsum(_distance(a, b) for a, b in zip(path, path[1:]))
        except OverflowError as exc:
            raise ValueError('path length is not finite') from exc
        if not math.isfinite(length) or not math.isfinite(length * 1000):
            raise ValueError('path length is not finite')
        lengths.append((wire, length))
    return lengths


def make_cut_list(wires):
    """Return JSON-compatible rows with segment-summed cut lengths in mm."""
    return [{'wire_id': wire['wire_id'], 'from_connector': wire['from_connector'],
             'to_connector': wire['to_connector'], 'cut_length_mm': length * 1000}
            for wire, length in _lengths(wires)]


def _decimal_distance(a, b):
    deltas = (Decimal(str(x)) - Decimal(str(y)) for x, y in zip(a, b))
    return sum(d * d for d in deltas).sqrt()


def _tension_lengths(path, pair, length, chord, required):
    # Subtraction can lose precision at the scale of the coordinates. Allow
    # for both endpoints of every segment and the chord in the fallback test.
    coordinate_scale = max(abs(x) for point in chain(path, pair) for x in point)
    scale = max(length, required, coordinate_scale)
    if abs(length - required) > 8 * len(path) * math.ulp(scale):
        return length, chord, required

    with localcontext(Context(prec=60)) as ctx:
        routed = sum(_decimal_distance(a, b) for a, b in pairwise(path))
        chord = _decimal_distance(*pair)
        required = chord * Decimal('1.02')
        # Discard guard digits from independently rounded square roots.
        ctx.prec = 40
        return +routed, +chord, +required


def check_tension(wires, poses):
    """Return each wire/pose failing 1.02 times the endpoint chord in meters.

    Exactly two named poses and endpoint pairs for every wire are required.
    Near the margin, compare distances from the decimal coordinate strings.
    """
    lengths = _lengths(wires)
    if not isinstance(poses, dict) or len(poses) != 2:
        raise ValueError('exactly two named poses are required')
    ids = {wire['wire_id'] for wire, _ in lengths}
    failures = []
    for pose, endpoints in poses.items():
        if not isinstance(pose, str) or not pose or not isinstance(endpoints, dict) or set(endpoints) != ids:
            raise ValueError('each pose must contain endpoints for every wire')
        for wire, length in lengths:
            pair = endpoints[wire['wire_id']]
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError('each wire needs two endpoints')
            chord = _distance(*pair)
            required = chord * 1.02
            if not math.isfinite(required):
                raise ValueError('required length is not finite')
            routed, chord, required = _tension_lengths(wire['path_m'], pair, length, chord, required)
            if routed < required:
                failures.append({'wire_id': wire['wire_id'], 'pose': pose,
                                 'chord_m': float(chord), 'required_length_m': float(required),
                                 'routed_length_m': float(routed)})
    return failures
