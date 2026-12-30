"""Fixed-camera orthographic framing for evaluated native vertices.

Coordinates are right-handed meters, +Y up and +Z forward. Camera local -Z
is the view axis. Request margin is the fraction of each cell dimension
reserved at each edge. Viewport coordinates use cell pixel edges and a top-left
origin. Supersampling does not change final coordinates or scale.
"""
import math
from numbers import Real

from bridge_2d3d_contracts import validate_request
from profile_spec import validate_profile

MAX_VERTEX_SAMPLES = 2_000_000
MAX_POSES = 4096
MAX_COORDINATE = 1_000_000


def view_basis(azimuth_deg, elevation_deg):
    """Return right, up and back axes for a right-handed camera view."""
    if (type(azimuth_deg) not in (int, float) or not math.isfinite(azimuth_deg)
            or not -360 <= azimuth_deg <= 360):
        raise ValueError('azimuth must be finite and between -360 and 360 degrees')
    if (type(elevation_deg) not in (int, float) or not math.isfinite(elevation_deg)
            or not -90 <= elevation_deg <= 90):
        raise ValueError('elevation must be finite and between -90 and 90 degrees')
    azimuth, elevation = math.radians(azimuth_deg), math.radians(elevation_deg)
    sa, ca = math.sin(azimuth), math.cos(azimuth)
    se, ce = ((math.copysign(1.0, elevation_deg), 0.0)
              if abs(elevation_deg) == 90 else (math.sin(elevation), math.cos(elevation)))
    return (ca, 0.0, -sa), (-se * sa, ce, -se * ca), (ce * sa, se, ce * ca)


def fit_projected_bounds(projected_points, *, width, height, margin=0.0):
    """Return shared pixel scale and projected center for bounded XY points."""
    if any(type(n) is not int or not 1 <= n <= 16384 for n in (width, height)):
        raise ValueError('cell dimensions must be integers from 1 to 16384')
    if (type(margin) not in (int, float) or not math.isfinite(margin)
            or not 0 <= margin < 0.5):
        raise ValueError('margin must be finite and between 0 and 0.5')
    try:
        xmin = xmax = ymin = ymax = 0.0
        count = 0
        for point in projected_points:
            if len(point) != 2 or any(isinstance(v, bool) or not isinstance(v, Real) for v in point):
                raise ValueError('projected points must be finite XY pairs')
            x, y = map(float, point)
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError('projected points must be finite XY pairs')
            xmin, xmax = min(xmin, x), max(xmax, x)
            ymin, ymax = min(ymin, y), max(ymax, y)
            count += 1
        if not count:
            raise ValueError('at least one projected point is required')
    except (TypeError, OverflowError) as error:
        raise ValueError('expected bounded projected XY points') from error
    span_x, span_y = xmax - xmin, ymax - ymin
    if span_x == 0 and span_y == 0:
        raise ValueError('projected geometry and pivot have zero extent')
    usable_w, usable_h = width * (1 - 2 * margin), height * (1 - 2 * margin)
    scale = min(usable_w / span_x if span_x else math.inf,
                usable_h / span_y if span_y else math.inf)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('projected geometry is too small to frame')
    return scale, (xmin + xmax) / 2, (ymin + ymax) / 2


def _validated_points(poses):
    points = []
    try:
        for pose_count, pose in enumerate(poses, 1):
            if pose_count > MAX_POSES:
                raise ValueError('too many poses')
            count = 0
            for point in pose:
                count += 1
                if len(points) >= MAX_VERTEX_SAMPLES:
                    raise ValueError('too many vertex samples')
                if len(point) != 3 or any(isinstance(v, bool) or not isinstance(v, Real) for v in point):
                    raise ValueError('vertices must be bounded finite XYZ triples')
                xyz = tuple(float(v) for v in point)
                if any(not math.isfinite(v) or abs(v) > MAX_COORDINATE for v in xyz):
                    raise ValueError('vertices must be bounded finite XYZ triples')
                points.append(xyz)
            if not count:
                raise ValueError('poses must not be empty')
    except (TypeError, OverflowError) as error:
        raise ValueError('expected bounded poses of XYZ vertices') from error
    if not points:
        raise ValueError('at least one pose is required')
    return points


def frame_camera(request, profile, poses):
    """Fit every supplied evaluated pose to one request camera and cell.

    The request must already have passed bridge contract validation. The profile
    is normalized here. The ground origin is included in the common bounds.
    """
    profile = validate_profile(profile)
    try:
        validate_request(request, profile, set(request['clips'].values()))
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError('invalid framing request') from error
    try:
        camera = request['camera']
        azimuth, elevation = camera['azimuth_degrees'], camera['elevation_degrees']
        margin = request['margin']
    except (KeyError, TypeError) as error:
        raise ValueError('invalid framing request') from error
    if (type(margin) not in (int, float) or not math.isfinite(margin)
            or not 0 <= margin < 0.5):
        raise ValueError('margin must be finite and between 0 and 0.5')
    right, up, back = view_basis(azimuth, elevation)
    points = _validated_points(poses)
    max_depth = -math.inf
    for x, y, z in points:
        max_depth = max(max_depth, back[0] * x + back[1] * y + back[2] * z)
    width, height = profile['layout']['cell_width'], profile['layout']['cell_height']
    projected = ((right[0] * x + right[2] * z,
                  up[0] * x + up[1] * y + up[2] * z) for x, y, z in points)
    scale, cx, cy = fit_projected_bounds(projected, width=width, height=height, margin=margin)
    anchor = (width / 2 - cx * scale, height / 2 + cy * scale)
    matrix = (right + (-cx,), up + (-cy,), back + (-(max_depth + 1.0),), (0.0, 0.0, 0.0, 1.0))
    sx, sy = margin * width, margin * height
    return {'cell_size': (width, height), 'viewport': (0, 0, width, height),
            'safe_viewport': (sx, sy, width - 2 * sx, height - 2 * sy),
            'anchor_px': anchor, 'azimuth_deg': azimuth, 'elevation_deg': elevation,
            'world_to_camera': matrix, 'pixels_per_unit': scale,
            'ortho_height': height / scale, 'ortho_span': (width / scale, height / scale)}
