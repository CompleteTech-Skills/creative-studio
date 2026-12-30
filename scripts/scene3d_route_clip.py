"""Convert a collision checked Scene3D XZ route to native root translation."""
from __future__ import annotations

import math

import numpy as np

from rig_animation import validate_animation
from rig_contracts import DEFAULT_LIMITS
from rig_skeleton import evaluate_fk


def clip_from_route(result, rig, identifier: str, *, speed_mps: float, fps: int,
                    max_duration_s: float | None = None, max_keys: int | None = None) -> dict:
    """Make a native root-motion clip from an accepted ``RouteResult``.

    Route positions are world-space XZ meters. Segment times are their lengths
    divided by ``speed_mps``; every route corner remains a key so linear
    interpolation follows the collision-checked segments exactly. The root's
    FK rest height is retained. The parentless root translation channel is
    already in world axes; its rest rotation and scale remain unchanged.
    """
    if getattr(result, 'status', None) != 'ok':
        raise ValueError('A successful route is required')
    if type(identifier) is not str or not identifier:
        raise ValueError('Clip identifier must be a nonempty string')
    if type(speed_mps) not in (int, float) or not math.isfinite(speed_mps) or speed_mps <= 0:
        raise ValueError('Speed must be finite and positive')
    if type(fps) is not int or not 1 <= fps <= DEFAULT_LIMITS['fps']:
        raise ValueError('Frame rate is outside the supported range')
    limits = rig.manifest.get('limits', DEFAULT_LIMITS)
    duration_limit = limits['duration']
    key_limit = limits['keyframes']
    if max_duration_s is not None:
        if type(max_duration_s) not in (int, float) or not math.isfinite(max_duration_s) or max_duration_s <= 0:
            raise ValueError('Maximum duration must be finite and positive')
        duration_limit = min(duration_limit, max_duration_s)
    if max_keys is not None:
        if type(max_keys) is not int or max_keys < 1:
            raise ValueError('Maximum keys must be a positive integer')
        key_limit = min(key_limit, max_keys)

    try:
        points = tuple(tuple(float(v) for v in point) for point in result.path)
    except (TypeError, ValueError, OverflowError):
        raise ValueError('Route path must contain finite XZ points') from None
    if not points or any(len(point) != 2 or not all(math.isfinite(v) for v in point) for point in points):
        raise ValueError('Route path must contain finite XZ points')
    compact = [points[0]]
    for point in points[1:]:
        if point != compact[-1]:
            compact.append(point)
    if len(compact) > key_limit:
        raise ValueError('Route exceeds the animation key budget')

    root_id = rig.skeleton['root']
    rest_world = evaluate_fk(rig.skeleton)[root_id]
    height = float(rest_world[1, 3])
    times = [0.0]
    values = []
    for x, z in compact:
        # A native root is parentless, so its translation channel is already
        # in world axes. Its own rest rotation and scale leave the origin in
        # place and are preserved by omitting those channels.
        local = np.array([x, height, z], dtype=float)
        if not np.isfinite(local).all() or np.max(np.abs(local)) > 1_000_000_000:
            raise ValueError('Route cannot be represented by the root rest transform')
        values.append(local.tolist())
    for a, b in zip(compact, compact[1:]):
        distance = math.dist(a, b)
        if distance <= 0:
            continue
        segment = distance / float(speed_mps)
        next_time = times[-1] + segment
        if not math.isfinite(next_time) or next_time > duration_limit:
            raise ValueError('Route exceeds the animation duration budget')
        times.append(next_time)
    duration = times[-1] if len(times) > 1 else 1.0 / fps
    if duration <= 0 or duration > duration_limit:
        raise ValueError('Route exceeds the animation duration budget')
    if len(times) != len(values):
        raise ValueError('Route timing could not be represented')
    clip = dict(
        schema_version=1, kind='hatch-3d-animation', id=identifier, version='1.0.0',
        rig_id=rig.manifest['id'], skeleton_version=rig.skeleton['version'],
        duration=duration, fps=fps, loop=False,
        tracks=[dict(schema_version=1, target=root_id, path='translation',
                     interpolation='LINEAR', times=times, values=values)],
        events=[], contacts=[], root_motion='embedded', interruptible=True,
        reduced_motion_pose='neutral',
        provenance=dict(schema_version=1, tool_version='1.0.0',
                        operation='Converted accepted Scene3D route to root motion',
                        created_at='1970-01-01T00:00:00Z', input_hashes={}, ancestry=[]))
    validate_animation(rig, clip)
    return clip
