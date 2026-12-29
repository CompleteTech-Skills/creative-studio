"""Reference off-axis stereo geometry on resolved Camera3D inputs.

Camera-local -Z is forward. Matrices use column vectors. The two eyes retain
parallel orientations; their projection matrices retain the original optical
shift, gate fit, pixel aspect and overscan. No rendering is performed here.
"""
from __future__ import annotations

import math

import camera3d_math as camera


def _number(value, name, *, allow_zero=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (not allow_zero and value == 0)):
        raise ValueError(f'camera3d stereo {name} must be finite and {"nonnegative" if allow_zero else "positive"}')
    return float(value)


def compute_stereo_pair(optics, render, world, eye_spacing_m, convergence_distance_m):
    """Return left/right world and projection matrices for resolved optics.

    Eye spacing may be zero. Convergence is measured along the camera's -Z
    axis, not along a ray. Input documents and transform are not modified.
    """
    spacing = _number(eye_spacing_m, 'eye spacing', allow_zero=True)
    convergence = _number(convergence_distance_m, 'convergence distance')
    world = camera._matrix(world, rigid=True)
    projection = camera.projection_matrix(optics, render)
    if optics['projection']['type'] != 'perspective':
        raise ValueError('camera3d stereo requires perspective optics')
    result = {'width': render['width'], 'height': render['height']}
    for eye, offset in (('left', -spacing / 2), ('right', spacing / 2)):
        eye_world = world.copy()
        eye_world[:3, 3] += world[:3, 0] * offset
        eye_projection = projection.copy()
        eye_projection[0, 2] -= projection[0, 0] * offset / convergence
        if not math.isfinite(float(eye_projection[0, 2])):
            raise ValueError('camera3d stereo projection is not finite')
        result[eye] = {'world': eye_world, 'projection': eye_projection}
    return result


def check_stereo_comfort(points_world, stereo_pair, comfort_max_disparity_deg):
    """Report per-point pixel and horizontal angular disparity, in input order.

    Angular disparity is the difference between horizontal viewing angles on
    the virtual image plane, including the off-axis shifts. It measures signed
    screen disparity, not the physical angle between the two eye-to-point rays.
    Points at or behind either eye plane are undefined and raise ValueError;
    clipping and visibility are intentionally outside this numeric check.
    """
    limit = _number(comfort_max_disparity_deg, 'comfort limit', allow_zero=True)
    results = []
    for point in points_world:
        projected = []
        angles = []
        for eye in ('left', 'right'):
            view = stereo_pair[eye]
            local = camera.world_to_camera(point, view['world'])
            if local[2] >= -1e-12:
                raise ValueError('camera3d stereo point is at or behind the eye plane')
            p = camera.project(point, view['world'], view['projection'],
                               stereo_pair['width'], stereo_pair['height'])
            projected.append(p['pixel'])
            angles.append(math.atan(p['ndc'][0] / view['projection'][0, 0]))
        disparity = math.degrees(angles[0] - angles[1])
        results.append({'left_pixel': projected[0], 'right_pixel': projected[1],
                        'horizontal_disparity_px': projected[0][0] - projected[1][0],
                        'vertical_disparity_px': projected[0][1] - projected[1][1],
                        'angular_disparity_deg': abs(disparity),
                        'comfortable': abs(disparity) <= limit})
    return results
