"""Sampled oriented-box interference, independent of any rig or CAD backend.

``check_clearance`` accepts a mapping of link IDs to local boxes (center and
positive half_extents), and a list of samples. Each sample supplies a complete
mapping of IDs to row-major 4x4 local-to-world rigid matrices and at least one
finite numeric ``frame`` or ``joint_angle``. Angles and frames are reported as
supplied. All lengths use the caller's common units. Allowed pairs are explicit
unordered pairs of IDs; no adjacency is inferred. Returns JSON-compatible
penetration and touching records. This is not a continuous sweep, a mesh test,
or a distance calculation. Tolerance is absolute in the caller's length units;
positive overlaps within tolerance are classified as touching.
"""

import itertools
import math
import sys
from fractions import Fraction

MAX_LINKS = 128
MAX_SAMPLES = 1024
MAX_PAIR_SAMPLES = 100000
_RIGID_TOL = 1e-9
_MAX_LENGTH = int(sys.float_info.max)


def _vector(value, length, name):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must contain {length} numbers")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in value):
        raise ValueError(f"{name} must contain finite numbers")
    try:
        finite = all(math.isfinite(x) for x in value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite numbers") from exc
    if not finite:
        raise ValueError(f"{name} must contain finite numbers")
    return tuple(Fraction(x) for x in value)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1],
            a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0])


def _transform(box, matrix):
    if not isinstance(matrix, (tuple, list)) or len(matrix) != 4:
        raise ValueError('transform must be a 4x4 matrix')
    m = [_vector(row, 4, 'matrix row') for row in matrix]
    if any(abs(a-b) > _RIGID_TOL for a, b in zip(m[3], (0, 0, 0, 1))):
        raise ValueError('transform must be affine')
    axes = [tuple(m[i][j] for i in range(3)) for j in range(3)]
    if any(abs(_dot(axes[i], axes[j]) - (i == j)) > _RIGID_TOL
           for i in range(3) for j in range(3)) or abs(_dot(_cross(axes[0], axes[1]), axes[2]) - 1) > _RIGID_TOL:
        raise ValueError('transform must be a proper rigid matrix')
    local, extents = box
    center = tuple(_dot(row[:3], local) + row[3] for row in m[:3])
    if any(abs(x) > _MAX_LENGTH for x in center):
        raise ValueError('transformed center exceeds numeric range')
    half_edges = [tuple(x * extent for x in axis) for axis, extent in zip(axes, extents)]
    return center, axes, half_edges


def _classify(a, b, tolerance):
    delta = tuple(y - x for x, y in zip(a[0], b[0]))
    if any(abs(x) > _MAX_LENGTH for x in delta):
        raise ValueError('center separation exceeds numeric range')
    # Rounded rotations can leave edges slightly nonorthogonal. Long edges
    # amplify that error if the third edge stands in for a face normal.
    axes = [_cross(x, y) for box in (a, b) for x, y in itertools.combinations(box[1], 2)]
    axes.extend(_cross(x, y) for x in a[1] for y in b[1])
    edges = a[2] + b[2]
    touch = False
    for axis in axes:
        length_squared = _dot(axis, axis)
        if not length_squared:
            continue
        # Keep projections exact. Squaring scales the tolerance to the raw
        # axis without rounding a square root or a normalized direction.
        distance = abs(_dot(delta, axis))
        radius = sum(abs(_dot(edge, axis)) for edge in edges)
        if max(distance, radius)**2 > _MAX_LENGTH**2 * length_squared:
            raise ValueError('projection exceeds numeric range')
        overlap = radius - distance
        if overlap**2 <= tolerance**2 * length_squared:
            touch = True
        elif overlap < 0:
            return 'separate'
    return 'touching' if touch else 'penetrations'


def check_clearance(links, samples, allowed_pairs=(), tolerance=1e-9):
    """Check bounded supplied box poses; return sampled contact diagnostics."""
    tol, = _vector([tolerance], 1, 'tolerance')
    if tol < 0:
        raise ValueError('tolerance must be nonnegative')
    if not isinstance(links, dict) or not 1 <= len(links) <= MAX_LINKS:
        raise ValueError('invalid link count')
    if not all(isinstance(k, str) and k for k in links):
        raise ValueError('link IDs must be nonempty strings')
    boxes = {}
    for key, value in links.items():
        if not isinstance(value, dict) or set(value) != {'center', 'half_extents'}:
            raise ValueError('each link must supply a center and half_extents')
        center = _vector(value['center'], 3, 'center')
        extents = _vector(value['half_extents'], 3, 'half_extents')
        if min(extents) <= 0:
            raise ValueError('half extents must be positive')
        boxes[key] = (center, extents)
    if not isinstance(samples, (list, tuple)) or not 1 <= len(samples) <= MAX_SAMPLES:
        raise ValueError('invalid sample count')
    count = len(links) * (len(links)-1) // 2
    if count * len(samples) > MAX_PAIR_SAMPLES:
        raise ValueError('pair-sample limit exceeded')
    if not isinstance(allowed_pairs, (list, tuple)):
        raise ValueError('allowed pairs must be a list')
    allowed = set()
    for pair in allowed_pairs:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                any(not isinstance(k, str) or k not in links for k in pair) or pair[0] == pair[1]):
            raise ValueError('invalid allowed pair')
        allowed.add(frozenset(pair))
    pairs = [pair for pair in itertools.combinations(sorted(links), 2) if frozenset(pair) not in allowed]
    report = {'penetrations': [], 'touching': [], 'samples_evaluated': len(samples)}
    for sample in samples:
        if not isinstance(sample, dict) or not ({'frame', 'joint_angle'} & sample.keys()):
            raise ValueError('sample needs a frame or joint_angle')
        metadata = {}
        for key in ('frame', 'joint_angle'):
            if key in sample:
                _vector([sample[key]], 1, key)
                metadata[key] = sample[key]
        transforms = sample.get('transforms')
        if not isinstance(transforms, dict) or set(transforms) != set(links):
            raise ValueError('sample must transform every link exactly once')
        posed = {key: _transform(box, transforms[key]) for key, box in boxes.items()}
        for left, right in pairs:
            result = _classify(posed[left], posed[right], tol)
            if result != 'separate':
                report[result].append({'links': [left, right], **metadata})
    return report
