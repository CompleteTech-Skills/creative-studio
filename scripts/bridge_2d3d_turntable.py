"""Offline orthographic framing for evaluated canonical native vertices.

Coordinates are right-handed meters, +Y up and +Z forward. N looks from +Z;
subsequent directions orbit toward +X. Camera local -Z is the viewing axis.
Pixel coordinates refer to cell edges, with the origin at the top left.
This module does not evaluate poses, render, or publish bridge artifacts.
"""
import math
from numbers import Real

from bridge_2d3d_framing import fit_projected_bounds, view_basis

MAX_VERTEX_SAMPLES = 2_000_000
MAX_POSES = 4096
MAX_COORDINATE = 1_000_000


def frame_turntable(poses, *, directions=8, elevation_deg=30, width=256, height=256):
    """Fit all evaluated world-space vertices and the origin into every view.

    ``poses`` is an iterable of nonempty iterables of XYZ triples. Dimensions
    are integer pixel counts. Elevation is in degrees above the ground plane.
    The result contains one vertical orthographic span, pixels per meter, and
    per-direction row-major world-to-camera matrices and fractional pixel-edge
    origin anchors. The matrices use column vectors and have no clipping planes.
    All inputs are bounded to keep offline calculation predictable.
    """
    if type(directions) is not int or directions not in (4, 8):
        raise ValueError('directions must be 4 or 8')
    if any(type(n) is not int or not 1 <= n <= 16384 for n in (width, height)):
        raise ValueError('cell dimensions must be integers from 1 to 16384')
    if (type(elevation_deg) not in (int, float) or not math.isfinite(elevation_deg)
            or not 0 <= elevation_deg <= 90):
        raise ValueError('elevation must be finite and between 0 and 90 degrees')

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
                point = tuple(float(v) for v in point)
                if any(not math.isfinite(v) or abs(v) > MAX_COORDINATE for v in point):
                    raise ValueError('vertices must be bounded finite XYZ triples')
                points.append(point)
            if not count:
                raise ValueError('poses must not be empty')
    except (TypeError, OverflowError) as error:
        raise ValueError('expected bounded poses of XYZ vertices') from error
    if not points:
        raise ValueError('at least one pose is required')

    names = ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')
    bases = []
    xmin = xmax = ymin = ymax = 0.0  # Include the ground pivot even outside the geometry.
    for index in range(directions):
        right, up, back = view_basis(index * 360 / directions, elevation_deg)
        max_depth = -math.inf
        view_xmin = view_xmax = view_ymin = view_ymax = 0.0
        for x, y, z in points:
            px = right[0] * x + right[2] * z
            py = up[0] * x + up[1] * y + up[2] * z
            depth = back[0] * x + back[1] * y + back[2] * z
            view_xmin, view_xmax = min(view_xmin, px), max(view_xmax, px)
            view_ymin, view_ymax = min(view_ymin, py), max(view_ymax, py)
            max_depth = max(max_depth, depth)
        xmin, xmax = min(xmin, view_xmin), max(xmax, view_xmax)
        ymin, ymax = min(ymin, view_ymin), max(ymax, view_ymax)
        bases.append((right, up, back, max_depth + 1.0))

    projected_bounds = ((xmin, ymin), (xmin, ymax), (xmax, ymin), (xmax, ymax))
    pixels_per_unit, cx, cy = fit_projected_bounds(projected_bounds, width=width, height=height)
    anchor = (width / 2 - cx * pixels_per_unit, height / 2 + cy * pixels_per_unit)
    views = []
    for index, (right, up, back, distance) in enumerate(bases):
        matrix = (right + (-cx,), up + (-cy,), back + (-distance,), (0.0, 0.0, 0.0, 1.0))
        views.append({'direction': names[index * (8 // directions)],
                      'azimuth_deg': index * 360 / directions,
                      'world_to_camera': matrix, 'anchor_px': anchor})
    return {'cell_size': (width, height), 'elevation_deg': elevation_deg,
            'pixels_per_unit': pixels_per_unit, 'ortho_height': height / pixels_per_unit,
            'views': views}
