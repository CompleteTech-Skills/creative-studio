"""Constant-speed world-space path motion baking for Animation3D actors.

Reuses ``camera3d_rail.RailSampler`` for arc-length distance and tangent
evaluation, converts Animation3D exact rational frame times to travel distance,
and emits validated world-space ``translation`` and ``rotation`` actor tracks.

Scope exclusions: root-motion extraction, navigation/pathfinding, obstacle
avoidance, IK, and foot locking remain separate concerns. The caller's local
rig clip is never modified.
"""
from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
import math
from numbers import Real
import re

import numpy as np

from animation3d_contracts import validate_track
from animation3d_time import MAX_FRAMES, rate
from camera3d_rail import RailSampler
from rig_errors import RigError, require
from rig_math import IDENTITY_Q, axis_angle, decompose, qmul, quaternion, unit, vector

STAGE = 'animation3d'
HEADING_EPS = 1e-8
ZERO_SPAN_EPS = 1e-12
_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$')


def _finite_real(value) -> bool:
    return (isinstance(value, Real) and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _exact_number(value, code: str, label: str) -> Fraction:
    require(_finite_real(value), code, f'{label} must be a finite real number.', stage=STAGE)
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(str(float(value)))


def _validate_axis(value, code: str, label: str) -> np.ndarray:
    try:
        arr = vector(value, 3)
    except RigError as exc:
        raise RigError(code, f'{label} must be a finite 3-vector.', stage=STAGE) from exc
    length = float(np.linalg.norm(arr))
    require(length > ZERO_SPAN_EPS, code, f'{label} cannot be zero.', stage=STAGE)
    return unit(arr)


def _horizontal_unit(vec: np.ndarray, up: np.ndarray, code: str, message: str) -> np.ndarray:
    projected = vec - float(np.dot(vec, up)) * up
    length = float(np.linalg.norm(projected))
    require(length > HEADING_EPS, code, message, stage=STAGE)
    return projected / length


def _validate_transform_matrix(matrix) -> np.ndarray:
    try:
        arr = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RigError('ANIMATION_PATH_SPACE',
                       'Path conversion matrix must be a finite affine 4x4 matrix.',
                       stage=STAGE) from exc
    require(arr.shape == (4, 4) and np.isfinite(arr).all(),
            'ANIMATION_PATH_SPACE',
            'Path conversion matrix must be a finite affine 4x4 matrix.',
            stage=STAGE)
    try:
        decompose(arr)
    except RigError as exc:
        raise RigError('ANIMATION_PATH_SPACE',
                       'Path conversion matrix must be a valid affine TRS transform.',
                       stage=STAGE) from exc
    return arr


def _convert_path(path, *, path_space: str, path_units: str,
                  path_to_world, unit_scale) -> dict:
    require(isinstance(path, Mapping), 'ANIMATION_PATH',
            'Path must be a mapping matching camera3d_rail.', stage=STAGE)
    require(isinstance(path_space, str) and path_space,
            'ANIMATION_PATH_SPACE', 'Path coordinate space must be a non-empty string.', stage=STAGE)
    require(isinstance(path_units, str) and path_units,
            'ANIMATION_PATH_SPACE', 'Path units must be a non-empty string.', stage=STAGE)

    if path_space != 'world':
        require(path_to_world is not None, 'ANIMATION_PATH_SPACE',
                f'Path space {path_space!r} is incompatible with world space; '
                'supply an explicit path_to_world 4x4 transform to convert.',
                stage=STAGE, observed=path_space)
    if path_units != 'meters':
        require(unit_scale is not None, 'ANIMATION_PATH_SPACE',
                f'Path units {path_units!r} are incompatible with meters; '
                'supply an explicit unit_scale factor to convert.',
                stage=STAGE, observed=path_units)

    scale_factor = 1.0
    if unit_scale is not None:
        require(_finite_real(unit_scale) and float(unit_scale) > 0.0,
                'ANIMATION_PATH_SPACE', 'unit_scale must be finite and positive.', stage=STAGE)
        scale_factor = float(unit_scale)

    matrix = _validate_transform_matrix(path_to_world) if path_to_world is not None else None
    raw_points = path.get('control_points_m')
    require(isinstance(raw_points, (list, tuple)) and len(raw_points) >= 2,
            'ANIMATION_PATH', 'Path requires at least two control points.', stage=STAGE)

    converted_points = []
    for point in raw_points:
        p = vector(point, 3) * scale_factor
        if matrix is not None:
            p = (matrix @ np.array([p[0], p[1], p[2], 1.0], dtype=np.float64))[:3]
        converted_points.append(p.tolist())

    converted = dict(path)
    converted['control_points_m'] = converted_points
    return converted


def _validate_initial_transform(value) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if value is None:
        return (np.zeros(3, dtype=np.float64),
                quaternion(IDENTITY_Q),
                np.ones(3, dtype=np.float64))
    require(isinstance(value, Mapping), 'ANIMATION_ACTOR_TRANSFORM',
            'initial_transform must be a mapping with position, rotation, and scale.', stage=STAGE)
    pos = vector(value.get('position', [0.0, 0.0, 0.0]), 3)
    rot = quaternion(value.get('rotation', IDENTITY_Q))
    scale = vector(value.get('scale', [1.0, 1.0, 1.0]), 3)
    require(bool(np.all(scale > ZERO_SPAN_EPS)), 'ANIMATION_ACTOR_TRANSFORM',
            'initial_transform scale must be positive.', stage=STAGE)
    return pos, rot, scale


def _check_clip_rate(local_clip, fps_rate: Fraction, allow_rate_conversion: bool) -> tuple[str | None, bool]:
    if local_clip is None:
        return None, False
    require(isinstance(local_clip, Mapping), 'ANIMATION_PATH_CLIP',
            'local_clip must be a mapping.', stage=STAGE)
    clip_id = local_clip.get('id')
    if 'fps' not in local_clip:
        return clip_id, False
    raw_fps = local_clip['fps']
    if isinstance(raw_fps, dict):
        clip_rate = rate(raw_fps)
    else:
        require(_finite_real(raw_fps) and float(raw_fps) > 0.0,
                'ANIMATION_RATE', 'Local clip fps must be positive and finite.', stage=STAGE)
        clip_rate = _exact_number(raw_fps, 'ANIMATION_RATE', 'Local clip fps')
    converted = clip_rate != fps_rate
    if converted and not allow_rate_conversion:
        raise RigError(
            'ANIMATION_PATH_RATE_MISMATCH',
            'Local clip frame rate does not match requested Animation3D rate; '
            'pass allow_rate_conversion=True to convert explicitly.',
            stage=STAGE,
            observed={'clip_fps': str(clip_rate), 'target_fps': str(fps_rate)},
        )
    return clip_id, converted


def bake_path_motion(
    *,
    actor_id: str,
    path: Mapping,
    fps: dict,
    start_frame: int,
    end_frame: int,
    speed_mps,
    step_frames: int = 1,
    start_distance_m=0.0,
    forward_axis=(0.0, 0.0, 1.0),
    up_axis=(0.0, 1.0, 0.0),
    align_heading: bool = True,
    initial_transform: Mapping | None = None,
    local_clip: Mapping | None = None,
    path_space: str = 'world',
    path_units: str = 'meters',
    path_to_world=None,
    unit_scale=None,
    allow_rate_conversion: bool = False,
    overflow: str = 'error',
    tolerance: float = 1e-8,
    max_depth: int = 18,
    max_iterations: int = 48,
) -> dict:
    """Bake validated world-space actor transform tracks along a rail path.

    The returned ``tracks`` dict contains standalone Animation3D ``translation``
    and ``rotation`` tracks validated via ``animation3d_contracts.validate_track``.
    The supplied ``local_clip`` is never modified.
    """
    require(isinstance(actor_id, str) and bool(_ID_RE.match(actor_id)),
            'ANIMATION_ACTOR_ID', 'actor_id must be a valid Animation3D identifier.', stage=STAGE)
    fps_rate = rate(fps)
    require(type(start_frame) is int and type(end_frame) is int
            and 0 <= start_frame < end_frame <= MAX_FRAMES,
            'ANIMATION_TIME', 'Path interval requires 0 <= start_frame < end_frame <= MAX_FRAMES.',
            stage=STAGE)
    require(type(step_frames) is int and step_frames >= 1,
            'ANIMATION_TIME', 'step_frames must be a positive integer.', stage=STAGE)
    require(type(align_heading) is bool,
            'ANIMATION_PATH_HEADING', 'align_heading must be a boolean.', stage=STAGE)
    require(type(allow_rate_conversion) is bool,
            'ANIMATION_RATE', 'allow_rate_conversion must be a boolean.', stage=STAGE)
    require(overflow in ('error', 'clamp'),
            'ANIMATION_PATH_RANGE', "overflow must be 'error' or 'clamp'.", stage=STAGE)

    speed = _exact_number(speed_mps, 'ANIMATION_PATH_SPEED', 'speed_mps')
    require(speed > 0 and float(speed) <= 1e9,
            'ANIMATION_PATH_SPEED', 'speed_mps must be positive and within bounds.', stage=STAGE)
    start_dist = _exact_number(start_distance_m, 'ANIMATION_PATH_RANGE', 'start_distance_m')
    require(start_dist >= 0 and float(start_dist) <= 1e9,
            'ANIMATION_PATH_RANGE', 'start_distance_m must be nonnegative and within bounds.', stage=STAGE)

    up = _validate_axis(up_axis, 'ANIMATION_PATH_AXIS', 'up_axis')
    fwd = _validate_axis(forward_axis, 'ANIMATION_PATH_AXIS', 'forward_axis')
    fwd_h = _horizontal_unit(
        fwd, up, 'ANIMATION_PATH_VERTICAL_HEADING',
        'Character forward_axis is parallel to up_axis; horizontal heading is undefined.',
    )

    offset_pos, offset_rot, _ = _validate_initial_transform(initial_transform)
    clip_id, rate_converted = _check_clip_rate(local_clip, fps_rate, allow_rate_conversion)

    world_path = _convert_path(
        path, path_space=path_space, path_units=path_units,
        path_to_world=path_to_world, unit_scale=unit_scale,
    )
    try:
        rail = RailSampler(world_path, tolerance=tolerance, max_depth=max_depth)
    except ValueError as exc:
        raise RigError('ANIMATION_PATH', str(exc), stage=STAGE) from exc

    require(rail.length > ZERO_SPAN_EPS, 'ANIMATION_PATH_ZERO_LENGTH',
            'Path has zero length; constant-speed traversal is undefined.', stage=STAGE)

    if align_heading and any(span_len <= ZERO_SPAN_EPS for span_len in rail._span_lengths):
        raise RigError(
            'ANIMATION_PATH_AMBIGUOUS_SPAN',
            'Path contains a zero-length span where heading tangent is ambiguous.',
            stage=STAGE,
        )

    frames = list(range(start_frame, end_frame, step_frames)) + [end_frame]
    translation_keys = []
    rotation_keys = []
    samples = []
    prev_q = None

    for frame in frames:
        elapsed = Fraction(frame - start_frame) / fps_rate
        distance = float(start_dist + speed * elapsed)
        if rail.closed:
            fraction = (distance / rail.length) % 1.0
        else:
            if distance > rail.length + 1e-9:
                if overflow == 'error':
                    raise RigError(
                        'ANIMATION_PATH_RANGE',
                        'Requested constant-speed travel exceeds open path length.',
                        stage=STAGE,
                        observed={'distance_m': distance, 'path_length_m': rail.length, 'frame': frame},
                    )
                distance = rail.length
            fraction = min(1.0, max(0.0, distance / rail.length))

        try:
            sample = rail.sample(fraction, mode='distance', max_iterations=max_iterations)
        except ValueError as exc:
            raise RigError('ANIMATION_PATH', str(exc), stage=STAGE) from exc

        path_pos = np.asarray(sample['position'], dtype=np.float64)
        world_pos = path_pos + offset_pos

        if align_heading:
            raw_tangent = sample['tangent']
            require(raw_tangent is not None, 'ANIMATION_PATH_AMBIGUOUS_SPAN',
                    'Path tangent is undefined at sampled distance.',
                    stage=STAGE, observed={'frame': frame, 'fraction': fraction})
            tangent = _validate_axis(raw_tangent, 'ANIMATION_PATH_AMBIGUOUS_SPAN', 'path tangent')
            heading = _horizontal_unit(
                tangent, up, 'ANIMATION_PATH_VERTICAL_HEADING',
                'Path tangent is vertical relative to up_axis; horizontal heading is unsupported.',
            )
            sin_angle = float(np.dot(up, np.cross(fwd_h, heading)))
            cos_angle = float(np.dot(fwd_h, heading))
            q_heading = axis_angle(up, math.atan2(sin_angle, cos_angle))
            world_rot = quaternion(qmul(q_heading, offset_rot))
        else:
            world_rot = offset_rot.copy()

        if prev_q is not None and float(np.dot(prev_q, world_rot)) < 0.0:
            world_rot = -world_rot
        prev_q = world_rot

        time_doc = {'frame': frame, 'subframe_ticks': 0}
        pos_list = world_pos.tolist()
        rot_list = world_rot.tolist()
        translation_keys.append({'time': time_doc, 'value': pos_list, 'interpolation': 'linear'})
        rotation_keys.append({'time': time_doc, 'value': rot_list, 'interpolation': 'quaternion-slerp'})
        samples.append({
            'time': time_doc,
            'seconds': float(elapsed),
            'distance_m': distance,
            'fraction': float(sample['fraction']),
            'position': pos_list,
            'rotation': rot_list,
            'tangent': sample['tangent'],
        })

    translation_track = {
        'id': f'{actor_id}.path.translation',
        'target': {'kind': 'node', 'node_id': actor_id, 'property': 'translation'},
        'value_type': 'vec3',
        'coordinate_space': 'world',
        'default_value': offset_pos.tolist(),
        'keys': translation_keys,
        'extrapolation_before': 'hold',
        'extrapolation_after': 'hold',
        'enabled': True,
    }
    rotation_track = {
        'id': f'{actor_id}.path.rotation',
        'target': {'kind': 'node', 'node_id': actor_id, 'property': 'rotation'},
        'value_type': 'quaternion',
        'coordinate_space': 'world',
        'default_value': offset_rot.tolist(),
        'keys': rotation_keys,
        'extrapolation_before': 'hold',
        'extrapolation_after': 'hold',
        'enabled': True,
    }
    validate_track(translation_track, duration_frames=end_frame)
    validate_track(rotation_track, duration_frames=end_frame)

    return {
        'schema_version': 1,
        'actor_id': actor_id,
        'coordinate_space': 'world',
        'fps': {'numerator': fps['numerator'], 'denominator': fps['denominator']},
        'start_frame': start_frame,
        'end_frame': end_frame,
        'step_frames': step_frames,
        'speed_mps': float(speed),
        'start_distance_m': float(start_dist),
        'path_length_m': rail.length,
        'path_closed': rail.closed,
        'path_interpolation': rail.kind,
        'forward_axis': fwd.tolist(),
        'up_axis': up.tolist(),
        'align_heading': align_heading,
        'local_clip_preserved': local_clip is not None,
        'local_clip_id': clip_id,
        'local_clip_rate_converted': rate_converted,
        'tracks': {
            'translation': translation_track,
            'rotation': rotation_track,
        },
        'samples': samples,
    }
