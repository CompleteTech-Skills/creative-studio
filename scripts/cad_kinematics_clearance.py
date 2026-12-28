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
from fractions import Fraction

MAX_LINKS = 128
MAX_SAMPLES = 1024
MAX_PAIR_SAMPLES = 100000
_RIGID_TOL = 1e-9


def _vector(value, length, name):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must contain {length} numbers")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in value):
        raise ValueError(f"{name} must contain finite numbers")
    try:
        result = tuple(float(x) for x in value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite numbers") from exc
    if not all(math.isfinite(x) for x in result):
        raise ValueError(f"{name} must contain finite numbers")
    return result


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    def difference(i, j):
        p, q = a[i]*b[j], a[j]*b[i]
        if abs(p - q) <= 1e-8 * max(abs(p), abs(q)):
            return float(Fraction(a[i])*Fraction(b[j]) - Fraction(a[j])*Fraction(b[i]))
        return p - q
    return (difference(1, 2), difference(2, 0), difference(0, 1))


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
    offsets = tuple(tuple(m[i][j] * local[j] for j in range(3)) for i in range(3))
    translation = tuple(m[i][3] for i in range(3))
    if (not all(math.isfinite(x) for row in offsets for x in row) or
            not all(math.isfinite(sum(offsets[i]) + translation[i]) for i in range(3))):
        raise ValueError('transformed center exceeds numeric range')
    return (translation, local), axes, extents


def _classify(a, b, tolerance):
    try:
        # Preserve the product bits until after the two world centers cancel.
        delta = tuple(float(Fraction(b[0][0][i]) - Fraction(a[0][0][i]) +
                            sum((Fraction(b[1][j][i]) * Fraction(b[0][1][j]) -
                                 Fraction(a[1][j][i]) * Fraction(a[0][1][j])
                                 for j in range(3)), Fraction(0)))
                      for i in range(3))
    except OverflowError as exc:
        raise ValueError('center separation exceeds numeric range') from exc
    if not all(math.isfinite(x) for x in delta):
        raise ValueError('center separation exceeds numeric range')
    axes = a[1] + b[1] + [_cross(x, y) for x in a[1] for y in b[1]]
    touch = False
    for axis in axes:
        length = math.hypot(*axis)
        if length == 0:
            continue
        axis = tuple(x / length for x in axis)
        distance = abs(_dot(delta, axis))
        radius = sum(ext * abs(_dot(direction, axis))
                     for obj in (a, b) for direction, ext in zip(obj[1], obj[2]))
        if not math.isfinite(distance) or not math.isfinite(radius):
            raise ValueError('projection exceeds numeric range')
        overlap = radius - distance
        if overlap < -tolerance:
            return 'separate'
        if overlap <= tolerance:
            touch = True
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
