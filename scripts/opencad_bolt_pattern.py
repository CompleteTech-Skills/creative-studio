"""Expand planar bore patterns into right-handed placement frames.

Lengths are in metres. A plane supplies ``center``, ``normal`` and an
orthogonal ``reference`` direction. Frame X follows the reference, Z follows
normal, and Y is Z cross X. Circle order starts at +X and proceeds toward +Y;
grid order is rows from -Y to +Y, with columns from -X to +X.

Patterns have a positive common ``clearance_diameter``. A circle supplies
``count`` and ``pitch_diameter``; a grid supplies ``columns``, ``rows``,
``pitch_x`` and ``pitch_y``. Pitch can be zero only on a grid axis with one
instance. Output centers and frame axes are tuples in world coordinates. This
checks planar clearance between equal circular bores, not solid interference.
"""
import math
import sys
from collections.abc import Mapping, Sequence
from itertools import product

MAX_INSTANCES = 10000
_ORTHOGONAL_TOLERANCE = 1e-9
_RELATIVE_PLACEMENT_TOLERANCE = 1e-6


def _number(value, name, *, zero=False):
    if isinstance(value, bool):
        raise ValueError(f'{name} must be a finite number')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a finite number') from exc
    if not math.isfinite(result) or result < 0 or (not zero and result == 0):
        raise ValueError(f'{name} must be finite and {"nonnegative" if zero else "positive"}')
    return result


def _count(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return value


def _vector(value, name):
    try:
        if (not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray, Mapping))
                or len(value) != 3 or any(isinstance(v, bool) for v in value)):
            raise ValueError
        result = tuple(float(v) for v in value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must have three finite components') from exc
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f'{name} must have three finite components')
    return result


def _unit(value, name):
    vector = _vector(value, name)
    # Scale first to avoid overflowing the norm for finite components.
    scale = max(map(abs, vector))
    if scale == 0:
        raise ValueError(f'{name} must be nonzero')
    scaled = tuple(v / scale for v in vector)
    length = math.hypot(*scaled)
    return tuple(v / length for v in scaled)


def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0])


def _circle_offsets(count):
    # In pitch units. A trig residual at an exact quarter turn can exceed
    # the entire placement tolerance for a very small bore.
    quarters = ((.5, 0.), (0., .5), (-.5, 0.), (0., -.5))
    for i in range(count):
        quadrant, remainder = divmod(4 * i, count)
        if remainder == 0:
            yield quarters[quadrant]
        else:
            angle = math.tau * i / count
            yield math.cos(angle) / 2, math.sin(angle) / 2


def expand_pattern(pattern, plane, *, max_instances=MAX_INSTANCES):
    """Validate and return ordered dictionaries with center and X/Y/Z axes.

    ``max_instances`` may lower, but cannot raise, the hard allocation limit.
    Invalid inputs and non-representable resulting coordinates raise ValueError.
    """
    limit = _count(max_instances, 'max_instances')
    if limit > MAX_INSTANCES:
        raise ValueError('max_instances exceeds the hard limit')
    try:
        center = _vector(plane['center'], 'center')
        z = _unit(plane['normal'], 'normal')
        reference = _unit(plane['reference'], 'reference')
        dot = sum(a*b for a, b in zip(reference, z))
        if abs(dot) > _ORTHOGONAL_TOLERANCE:
            raise ValueError('reference and normal must be orthogonal')
        y = _unit(_cross(z, reference), 'plane Y axis')
        x = _unit(_cross(y, z), 'plane X axis')
        diameter = _number(pattern['clearance_diameter'], 'clearance_diameter')
        kind = pattern['type']
        if kind == 'bolt_circle':
            count = _count(pattern['count'], 'count')
            if count > limit:
                raise ValueError('pattern exceeds max_instances')
            pitch = _number(pattern['pitch_diameter'], 'pitch_diameter')
            # Compare in units of pitch so a subnormal chord cannot round
            # up to the clearance diameter.
            chord_ratio = math.sin(math.pi / count)
            clearance_ratio = diameter / pitch
            if count > 1 and chord_ratio < clearance_ratio and not math.isclose(
                    chord_ratio, clearance_ratio, rel_tol=2 * math.ulp(1.0)):
                raise ValueError('bore clearance circles overlap or coincide')
            pitch_x = pitch_y = pitch
            # Multiplication and division round each angle. Allow two ulps
            # of a full turn per endpoint, converted to arc length.
            offset_allowance = 2 * math.ulp(math.tau) * pitch
        elif kind == 'rect_grid':
            columns = _count(pattern['columns'], 'columns')
            rows = _count(pattern['rows'], 'rows')
            if columns > limit or rows > limit or columns * rows > limit:
                raise ValueError('pattern exceeds max_instances')
            pitch_x = _number(pattern['pitch_x'], 'pitch_x', zero=columns == 1)
            pitch_y = _number(pattern['pitch_y'], 'pitch_y', zero=rows == 1)
            if (columns > 1 and pitch_x < diameter) or (rows > 1 and pitch_y < diameter):
                raise ValueError('bore clearance circles overlap or coincide')
            half_columns = (columns - 1) / 2
            half_rows = (rows - 1) / 2
            # Translation can cancel most of an offset, hiding its rounding
            # scale. Twice the largest index times the pitch ulp bounds
            # the extent ulp without forming a potentially infinite extent.
            offset_allowance = 6 * ((columns - 1) * math.ulp(pitch_x)
                                    + (rows - 1) * math.ulp(pitch_y))
        else:
            raise ValueError('unknown pattern type')
    except (KeyError, TypeError) as exc:
        raise ValueError('missing or invalid pattern or plane field') from exc

    # A local grid extent can overflow even when every world component
    # fits. Project each pitch before applying the index. For tiny bores,
    # scale before projection and halving, independently per component
    # so a large pitch on the other axis cannot overflow or hide a tilt.
    gap_scale = 1.0 / sys.float_info.min if diameter < sys.float_info.min else 1.0
    scale_limit = sys.float_info.max / MAX_INSTANCES / gap_scale

    def project(pitch, axis):
        for direction in axis:
            scale = gap_scale if abs(pitch * direction) < scale_limit else 1.0
            yield pitch * (direction * scale), scale

    step_x = tuple(project(pitch_x, x))
    step_y = tuple(project(pitch_y, y))

    def projected_offset(u, v):
        for (a, sx), (b, sy) in zip(step_x, step_y):
            if sx == sy:
                yield u*a + v*b, sx
            elif not u or not a:
                yield v*b, sy
            elif not v or not b:
                yield u*a, sx
            else:
                # Only a sum involving a large term needs world units.
                yield u*a/sx + v*b/sy, 1.0

    def centers():
        if kind == 'bolt_circle':
            offsets = _circle_offsets(count)
        else:
            offsets = ((col - half_columns, row - half_rows)
                       for row in range(rows) for col in range(columns))
        for u, v in offsets:
            offset = tuple(projected_offset(u, v))
            point = tuple(c + o/s for c, (o, s) in zip(center, offset))
            # A rotated circle can fit even if its enclosing square overflows.
            if not all(map(math.isfinite, point)):
                raise ValueError('pattern coordinates exceed finite range')
            yield point, offset

    # Spatial buckets find all potentially overlapping rounded world centers
    # before allocating placement dictionaries. Integer ratios avoid overflow
    # and loss of precision when coordinates are large or the diameter is tiny.
    dn, dd = diameter.as_integer_ratio()

    # Neighboring coordinates differ by at most three diameters. For huge
    # bores scale before subtraction so even a sum of three products fits.
    point_scale = 0.125 if diameter > sys.float_info.max / 16 else 1.0
    clearance_scale = point_scale * gap_scale
    scaled_diameter = diameter * clearance_scale
    # In world units the cap can round up to a whole subnormal step or
    # down to zero. Compare offsets, steps and clearance in scaled units.
    scaled_tolerance = scaled_diameter * _RELATIVE_PLACEMENT_TOLERANCE

    def displacement_error(previous, current, expected):
        # Cancel the common translation before scaling up. Subtract the
        # intended component in its own units, then scale only the error.
        return math.hypot(*(((b - a) * s - e) * (clearance_scale / s)
                            for a, b, (e, s) in zip(previous, current, expected)))

    def check_step(previous, current, expected):
        if displacement_error(previous, current, expected) > scaled_tolerance:
            raise ValueError('world coordinates cannot preserve the grid pitch')

    points = []
    buckets = {}
    for point, offset in centers():
        # Translation can distort the pattern within the plane even when
        # the rounded centers still satisfy clearance. Check all three axes.
        allowance = 2 * math.hypot(*(math.ulp(c) for c in point)) + 8 * math.ulp(diameter)
        offset_limit = min(scaled_tolerance, allowance * clearance_scale)
        if displacement_error(center, point, offset) > offset_limit:
            raise ValueError('bore offset exceeds the clearance-based placement tolerance')
        # Combining projected offsets can erase a small step even at the
        # origin. Compare row-major neighbors with independently projected pitches.
        if kind == 'rect_grid':
            if len(points) % columns:
                check_step(points[-1], point, step_x)
            if len(points) >= columns:
                check_step(points[-columns], point, step_y)
        points.append(point)
        key = tuple((n * dd) // (d * dn)
                    for n, d in (coordinate.as_integer_ratio() for coordinate in point))
        scaled_point = tuple(c * point_scale for c in point)
        for delta in product((-2, -1, 0, 1, 2), repeat=3):
            neighbor = tuple(k + step for k, step in zip(key, delta))
            for other, other_allowance in buckets.get(neighbor, ()):
                difference = tuple((a - b) * gap_scale for a, b in zip(scaled_point, other))
                distance = math.hypot(math.fsum(a*b for a, b in zip(difference, x)),
                                      math.fsum(a*b for a, b in zip(difference, y)))
                # Permit normal coordinate rounding, but never hide a material
                # loss of clearance at very large translations.
                pair_allowance = (allowance + other_allowance + offset_allowance) * clearance_scale
                if distance < scaled_diameter - min(scaled_tolerance, pair_allowance):
                    raise ValueError('world coordinates cannot preserve bore clearance')
        buckets.setdefault(key, []).append((scaled_point, allowance))

    return [{'center': point, 'x_axis': x, 'y_axis': y, 'z_axis': z}
            for point in points]
