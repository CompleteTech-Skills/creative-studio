"""Read-only fixed-orientation framing for evaluated Scene3D world bounds."""
from __future__ import annotations

import itertools
import math

from rig_errors import RigError


def _inset(value, names, label):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        values = (value,) * 4
    elif isinstance(value, dict) and set(value) == set(names):
        values = tuple(value[name] for name in names)
    else:
        raise RigError('SCENE3D_FRAMING_INPUT', label + ' must be a number or a left/top/right/bottom object.')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
           for v in values):
        raise RigError('SCENE3D_FRAMING_INPUT', label + ' values must be finite and nonnegative.')
    return values


def _nearest_zero(interval):
    low, high = interval
    return min(max(0.0, low), high)


def solve(evaluation, render, targets, *, safe_rect=None, margins=0, max_travel=10000.0):
    """Translate the evaluated camera while keeping its world orientation fixed."""
    import numpy as np
    from camera3d_math import project
    from scene3d_evaluate import camera_matrices

    mapped = camera_matrices(evaluation, render)
    width, height = mapped['render']['width'], mapped['render']['height']
    if safe_rect is None:
        safe_rect = {'left': 0, 'top': 0, 'right': width, 'bottom': height}
    keys = ('left', 'top', 'right', 'bottom')
    if not isinstance(safe_rect, dict) or set(safe_rect) != set(keys):
        raise RigError('SCENE3D_FRAMING_INPUT', 'safe_rect requires pixel-edge left, top, right and bottom.')
    edges = tuple(safe_rect[key] for key in keys)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in edges):
        raise RigError('SCENE3D_FRAMING_INPUT', 'safe_rect coordinates must be finite numbers.')
    if not (0 <= edges[0] < edges[2] <= width and 0 <= edges[1] < edges[3] <= height):
        raise RigError('SCENE3D_FRAMING_INPUT', 'safe_rect must be a nonempty rectangle inside the raster.')
    inset = _inset(margins, keys, 'margins')
    left, top, right, bottom = (edges[i] + inset[i] if i < 2 else edges[i] - inset[i] for i in range(4))
    if left >= right or top >= bottom:
        raise RigError('SCENE3D_FRAMING_INFEASIBLE', 'Margins consume the safe rectangle.')
    if isinstance(max_travel, bool) or not isinstance(max_travel, (int, float)) or not math.isfinite(max_travel) or max_travel < 0:
        raise RigError('SCENE3D_FRAMING_INPUT', 'max_travel must be finite and nonnegative.')

    world = np.asarray(mapped['world_matrix'], dtype=np.float64)
    projection = np.asarray(mapped['projection_matrix'], dtype=np.float64)
    axes, origin = world[:3, :3], world[:3, 3].copy()
    boxes = []
    for target in targets:
        bounds = evaluation['nodes'][target].get('world_bounds')
        if bounds is None:
            raise RigError('SCENE3D_FRAMING_BOUNDS', 'Target has no evaluated world bounds: ' + target)
        lo, hi = np.asarray(bounds['minimum'], dtype=float), np.asarray(bounds['maximum'], dtype=float)
        if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo > hi):
            raise RigError('SCENE3D_FRAMING_BOUNDS', 'Target has invalid evaluated world bounds: ' + target)
        boxes.extend(np.where(bits, hi, lo) for bits in itertools.product((0, 1), repeat=3))
    points = np.asarray(boxes)
    camera_points = (points - origin) @ axes
    ndc_x = (2 * left / width - 1, 2 * right / width - 1)
    ndc_y = (1 - 2 * bottom / height, 1 - 2 * top / height)
    optics = mapped['optics']['projection']
    near, far = optics['near_clip_m'], optics['far_clip_m']
    depths = -camera_points[:, 2]

    def intervals_at(distance):
        moved_z = camera_points[:, 2] - distance
        clip_w = projection[3, 2] * moved_z + projection[3, 3]
        if np.any(clip_w <= 0):
            return None
        clip_x = (projection[0, 0] * camera_points[:, 0] + projection[0, 2] * moved_z + projection[0, 3])
        clip_y = (projection[1, 1] * camera_points[:, 1] + projection[1, 2] * moved_z + projection[1, 3])
        if optics['type'] == 'perspective':
            clip_x /= clip_w
            clip_y /= clip_w
            scale_x = projection[0, 0] / clip_w
            scale_y = projection[1, 1] / clip_w
        else:
            scale_x = np.full(len(points), projection[0, 0])
            scale_y = np.full(len(points), projection[1, 1])
        xlow = (clip_x - ndc_x[1]) / scale_x
        xhigh = (clip_x - ndc_x[0]) / scale_x
        ylow = (clip_y - ndc_y[1]) / scale_y
        yhigh = (clip_y - ndc_y[0]) / scale_y
        return (float(np.max(xlow)), float(np.min(xhigh))), (float(np.max(ylow)), float(np.min(yhigh)))

    valid_z = (max(-float(max_travel), float(np.max(near - depths))),
               min(float(max_travel), float(np.min(far - depths))))
    if valid_z[0] > valid_z[1]:
        raise RigError('SCENE3D_FRAMING_INFEASIBLE', 'Target corners cannot fit between the clipping planes within camera travel.')

    if optics['type'] == 'orthographic':
        xy = intervals_at(0.0)
        if xy is None or xy[0][0] > xy[0][1] + 1e-10 or xy[1][0] > xy[1][1] + 1e-10:
            raise RigError('SCENE3D_FRAMING_INFEASIBLE', 'Orthographic gate is too small for the group and safe rectangle.')
        dx, dy = _nearest_zero(xy[0]), _nearest_zero(xy[1])
        dz = min(max(0.0, valid_z[0]), valid_z[1])
        if math.sqrt(dx * dx + dy * dy + dz * dz) > max_travel + 1e-8:
            raise RigError('SCENE3D_FRAMING_INFEASIBLE', 'Fit exceeds the camera travel limit.')
    else:
        def fit(distance):
            xy = intervals_at(distance)
            return xy if xy and xy[0][0] <= xy[0][1] + 1e-10 and xy[1][0] <= xy[1][1] + 1e-10 else None

        lo, hi = valid_z
        if fit(hi) is None:
            raise RigError('SCENE3D_FRAMING_INFEASIBLE', 'Perspective fit exceeds clipping planes or camera travel.')
        if fit(lo) is None:
            for _ in range(80):
                mid = (lo + hi) / 2
                if fit(mid) is None:
                    lo = mid
                else:
                    hi = mid
        dz = hi
        xy = fit(dz)
        dx, dy = _nearest_zero(xy[0]), _nearest_zero(xy[1])
        if math.sqrt(dx * dx + dy * dy + dz * dz) > max_travel + 1e-8:
            # A deeper position can reduce lateral travel, so find any feasible
            # point on the remaining clipping interval before declaring failure.
            choice = None
            for fraction in np.linspace(0.0, 1.0, 129):
                candidate_z = dz + (valid_z[1] - dz) * float(fraction)
                candidate_xy = fit(candidate_z)
                if candidate_xy is None:
                    continue
                candidate_x, candidate_y = _nearest_zero(candidate_xy[0]), _nearest_zero(candidate_xy[1])
                travel = math.sqrt(candidate_x**2 + candidate_y**2 + candidate_z**2)
                if travel <= max_travel + 1e-8 and (choice is None or travel < choice[0]):
                    choice = (travel, candidate_z, candidate_x, candidate_y)
            if choice is None:
                raise RigError('SCENE3D_FRAMING_INFEASIBLE', 'Fit exceeds the camera travel limit.')
            _, dz, dx, dy = choice

    translation = origin + axes @ np.array([dx, dy, dz])
    proposed = world.copy()
    proposed[:3, 3] = translation
    pixels = [project(point, proposed, projection, width, height)['pixel'] for point in points]
    xs, ys = [point[0] for point in pixels], [point[1] for point in pixels]
    measured = {'left': min(xs) - left, 'top': min(ys) - top,
                'right': right - max(xs), 'bottom': bottom - max(ys)}
    if min(measured.values()) < -1e-5:
        raise RigError('SCENE3D_FRAMING_INFEASIBLE', 'Numerical projection could not verify all target corners inside the safe rectangle.')
    from rig_math import matrix_quaternion
    return {'transform': {'translation': translation.tolist(),
                          'rotation': matrix_quaternion(proposed[:3, :3]).tolist(), 'scale': [1, 1, 1]},
            'world_matrix': proposed.tolist(), 'margins': measured,
            'safe_rect': {'left': left, 'top': top, 'right': right, 'bottom': bottom},
            'travel_m': float(np.linalg.norm(translation - origin)), 'orientation_changed': False}
