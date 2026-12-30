"""Pure operations for the transient Editor3D session viewport."""
from __future__ import annotations

from copy import deepcopy
import math

from editor3d_contracts import validate_runtime_state
from rig_math import axis_angle, decompose, qmatrix, quaternion, transform_matrix, vector

ORBIT_STEP_RADIANS = math.radians(15)
PAN_STEP_PIXELS = 24.0
DOLLY_STEP_FACTOR = 1.2
MIN_VIEW_DISTANCE = 1e-4
MAX_VIEW_DISTANCE = 1e9


def _scalar(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} must be finite')
    return float(value)


def _validated_copy(session, project, scenes, nodes):
    validate_runtime_state(session, project, scenes, nodes)
    if session.get('kind') != 'editor3d-session':
        raise ValueError('navigation requires an Editor3D session')
    return deepcopy(session)


def _pose(session):
    transform = session['viewport']
    if transform.get('scale') != [1, 1, 1]:
        raise ValueError('viewport transform must have unit scale')
    return transform_matrix(transform)


def _finish(result, pose, project, scenes, nodes):
    result['viewport'] = decompose(pose)
    # Every operation preserves a rigid viewport. Roundoff from extracting the
    # basis lengths must not make the next operation treat it as a scaled camera.
    result['viewport']['scale'] = [1, 1, 1]
    validate_runtime_state(result, project, scenes, nodes)
    return result


def orbit(session, pivot, azimuth=0.0, elevation=0.0, *, project, scenes, nodes):
    """Rotate the rigid viewport around an explicit world-space pivot."""
    result = _validated_copy(session, project, scenes, nodes)
    pivot = vector(pivot)
    azimuth, elevation = _scalar(azimuth, 'azimuth'), _scalar(elevation, 'elevation')
    pose = _pose(result)
    offset = pose[:3, 3] - pivot
    distance = float(math.hypot(*offset))
    if not MIN_VIEW_DISTANCE <= distance <= MAX_VIEW_DISTANCE:
        raise ValueError('orbit view distance is singular or out of bounds')
    right = qmatrix(result['viewport']['rotation'])[:, 0]
    q_az, q_el = axis_angle([0, 1, 0], azimuth), axis_angle(right, elevation)
    offset = qmatrix(q_el) @ qmatrix(q_az) @ offset
    horizontal = math.hypot(float(offset[0]), float(offset[2]))
    if horizontal < distance * 1e-5:
        offset[[0, 2]] *= (distance * 1e-5) / max(horizontal, 1e-30)
        offset *= distance / math.hypot(*offset)
    from rig_math import qmul
    rotation = quaternion(qmul(q_el, qmul(q_az, result['viewport']['rotation'])))
    pose[:3, :3], pose[:3, 3] = qmatrix(rotation), pivot + offset
    return _finish(result, pose, project, scenes, nodes)


def pan(session, dx_pixels, dy_pixels, pivot, projection, width, height, *, project, scenes, nodes):
    """Pan by pixels using Camera3D projection/unprojection at pivot depth."""
    result = _validated_copy(session, project, scenes, nodes)
    dx, dy = _scalar(dx_pixels, 'horizontal pan'), _scalar(dy_pixels, 'vertical pan')
    pivot = vector(pivot)
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (width, height)):
        raise ValueError('viewport dimensions must be positive integers')
    pose = _pose(result)
    import camera3d_math as camera
    projected = camera.project(pivot, pose, projection, width, height)
    moved = camera.unproject([projected['pixel'][0] + dx, projected['pixel'][1] + dy],
        projected['ndc'][2], pose, projection, width, height)
    pose[:3, 3] += moved - pivot
    return _finish(result, pose, project, scenes, nodes)


def dolly(session, steps, pivot, step_factor=DOLLY_STEP_FACTOR, *, project, scenes, nodes):
    """Move along the view ray by a bounded multiplicative numeric step."""
    result = _validated_copy(session, project, scenes, nodes)
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise ValueError('dolly steps must be an integer')
    factor = _scalar(step_factor, 'dolly step factor')
    if factor <= 1:
        raise ValueError('dolly step factor must exceed one')
    pivot = vector(pivot)
    pose = _pose(result)
    offset = pose[:3, 3] - pivot
    distance = float(math.hypot(*offset))
    if not math.isfinite(distance) or distance <= MIN_VIEW_DISTANCE:
        raise ValueError('dolly view is singular at its pivot')
    if distance > MAX_VIEW_DISTANCE:
        raise ValueError('dolly view distance is outside supported bounds')
    # Compare integer steps to small finite thresholds before multiplying; this
    # handles huge keyboard repeat counts without converting them to float.
    log_factor = math.log(factor)
    toward_min = math.ceil(math.log(distance / MIN_VIEW_DISTANCE) / log_factor)
    toward_max = math.ceil(math.log(MAX_VIEW_DISTANCE / distance) / log_factor)
    if steps >= toward_min:
        target = MIN_VIEW_DISTANCE
    elif steps <= -toward_max:
        target = MAX_VIEW_DISTANCE
    else:
        target = distance * math.exp(-steps * log_factor)
    pose[:3, 3] = pivot + offset * (target / distance)
    return _finish(result, pose, project, scenes, nodes)


def _axis_view(session, pivot, distance, direction, up, project, scenes, nodes):
    result = _validated_copy(session, project, scenes, nodes)
    pivot, distance = vector(pivot), _scalar(distance, 'view distance')
    if not MIN_VIEW_DISTANCE <= distance <= MAX_VIEW_DISTANCE:
        raise ValueError('view distance is outside supported bounds')
    from camera3d_math import look_at
    position = pivot + vector(direction) * distance
    pose = _pose(result)
    pose[:3, :3], pose[:3, 3] = qmatrix(look_at(position, pivot, up)), position
    return _finish(result, pose, project, scenes, nodes)


def front_view(session, pivot, distance=10.0, *, project, scenes, nodes):
    """Set canonical front view, looking toward -Z."""
    return _axis_view(session, pivot, distance, [0, 0, 1], [0, 1, 0], project, scenes, nodes)


def top_view(session, pivot, distance=10.0, *, project, scenes, nodes):
    """Set canonical top view, looking toward -Y."""
    return _axis_view(session, pivot, distance, [0, 1, 0], [0, 0, -1], project, scenes, nodes)
