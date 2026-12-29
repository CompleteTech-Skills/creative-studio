"""Ground-anchored framing of evaluated body and equipment vertices.

Each pose contains the combined world-space XYZ vertices of the body and all
attached equipment, in the canonical meter, +Y-up space used by the bridge.
This module neither evaluates nor renders the geometry.
"""
import math
from numbers import Real

from bridge_2d3d_turntable import frame_turntable


def frame_wardrobe(poses, *, ground_origin_px, border=0, directions=8,
                   elevation_deg=30, width=256, height=256):
    """Fit every supplied pose in every view around a fixed pixel-edge origin.

    ``border`` is a nonnegative allowance on all four cell edges. The ground
    origin must lie strictly inside that inset rectangle. Return the bridge's
    row-major world-to-camera matrices, shared pixels-per-unit and ortho height.
    Pose count, aggregate samples, coordinates, dimensions and directions obey
    the same bounds as ``frame_turntable``. Each pose must be nonempty.
    """
    def finite_real(value):
        return not isinstance(value, bool) and isinstance(value, Real) and math.isfinite(value)

    try:
        if (not finite_real(border) or border < 0 or len(ground_origin_px) != 2
                or not all(finite_real(v) for v in ground_origin_px)):
            raise ValueError('invalid origin or border')
        anchor_x, anchor_y = map(float, ground_origin_px)
        if not (border < anchor_x < width - border and border < anchor_y < height - border):
            raise ValueError('ground origin must lie inside the border')
    except (TypeError, OverflowError) as error:
        raise ValueError('invalid origin or border') from error

    # The bridge validates and limits the entire stream while deriving its
    # camera bases and depth. Capture each validated sample for the anchored fit.
    points = []
    def capture():
        for pose in poses:
            def vertices():
                for point in pose:
                    yield point
                    points.append(tuple(float(v) for v in point))
            yield vertices()

    result = frame_turntable(capture(), directions=directions, elevation_deg=elevation_deg,
                             width=width, height=height)
    scale = math.inf
    for view in result['views']:
        right, up = view['world_to_camera'][:2]
        for point in points:
            x = sum(right[i] * point[i] for i in range(3))
            y = sum(up[i] * point[i] for i in range(3))
            if x > 0:
                scale = min(scale, (width - border - anchor_x) / x)
            elif x < 0:
                scale = min(scale, (anchor_x - border) / -x)
            if y > 0:
                scale = min(scale, (anchor_y - border) / y)
            elif y < 0:
                scale = min(scale, (height - border - anchor_y) / -y)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('projected geometry is too small to frame')
    cx = (width / 2 - anchor_x) / scale
    cy = (anchor_y - height / 2) / scale
    if not math.isfinite(cx) or not math.isfinite(cy) or not math.isfinite(height / scale):
        raise ValueError('projected geometry is too small to frame')
    for view in result['views']:
        right, up, back, bottom = view['world_to_camera']
        view['world_to_camera'] = (right[:3] + (-cx,), up[:3] + (-cy,), back, bottom)
        view['anchor_px'] = (anchor_x, anchor_y)
    result['pixels_per_unit'] = scale
    result['ortho_height'] = height / scale
    return result
