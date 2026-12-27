"""Sample native rig clips as world-space joint paths and finite differences."""
from __future__ import annotations

import math
import numpy as np

from rig_animation import evaluate_animation, validate_animation
from rig_skeleton import evaluate_fk

MAX_EVALUATIONS = 10000
MAX_POINTS = 100000


def sample_motion_path(rig, clip, bones, *, fps=None, start=0., end=None,
                       speed_threshold=None, acceleration_threshold=None,
                       jerk_threshold=None, turn_threshold=None):
    """Return paths and threshold flags for bone origins in meters and seconds.

    Frames are zero-based sample indices relative to start; a final partial tick
    receives the next index and its actual time. Position derivatives use the
    nonuniform three-point centered difference inside the interval and the
    first-order one-sided difference at each endpoint, applied successively to
    velocity and acceleration. Speed, acceleration and jerk are vector norms
    in m/s, m/s² and m/s³. Turns are angles in radians between adjacent position
    segments; endpoints and segments of length <= 1e-10 m have zero angle.
    Flags report values strictly greater than their optional thresholds.
    """
    clip = rig.clips[clip] if isinstance(clip, str) else clip
    if not isinstance(bones, (list, tuple)) or not bones or any(not isinstance(b, str) for b in bones):
        raise ValueError('Select at least one bone ID.')
    if len(set(bones)) != len(bones) or not set(bones) <= {b['id'] for b in rig.skeleton['bones']}:
        raise ValueError('Bone IDs must be unique and present in the skeleton.')
    fps = clip['fps'] if fps is None else fps
    end = clip['duration'] if end is None else end
    def finite_number(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if not all(finite_number(x) for x in (fps, start, end)) or fps <= 0 or not 0 <= start < end <= clip['duration']:
        raise ValueError('Sampling rate and time span must be finite, positive and within the clip.')
    thresholds = {'speed': speed_threshold, 'acceleration': acceleration_threshold,
                  'jerk': jerk_threshold, 'turn': turn_threshold}
    if any(v is not None and (not finite_number(v) or v < 0) for v in thresholds.values()):
        raise ValueError('Thresholds must be finite and nonnegative.')
    ticks = (end - start) * fps
    if not math.isfinite(ticks) or ticks > MAX_EVALUATIONS - 1:
        raise ValueError('Sampling exceeds the evaluation budget.')
    count = math.ceil(ticks) + 1
    if count > MAX_EVALUATIONS or count * len(bones) > MAX_POINTS:
        raise ValueError('Sampling exceeds the point budget.')
    times = [start + i / fps for i in range(count - 1)] + [end]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('Sample times cannot be distinguished at this precision.')
    validate_animation(rig, clip)
    positions = {bone: [] for bone in bones}
    for time in times:
        pose = evaluate_animation(rig, clip, time, _validated=True)['pose']
        world = evaluate_fk(rig.skeleton, pose)
        for bone in bones:
            positions[bone].append(world[bone][:3, 3].copy())
    paths, flags = {}, []
    for bone in bones:
        points = np.asarray(positions[bone])
        velocity = np.gradient(points, times, axis=0, edge_order=1)
        acceleration = np.gradient(velocity, times, axis=0, edge_order=1)
        jerk = np.gradient(acceleration, times, axis=0, edge_order=1)
        speeds = np.linalg.norm(velocity, axis=1)
        accelerations = np.linalg.norm(acceleration, axis=1)
        jerks = np.linalg.norm(jerk, axis=1)
        angles = np.zeros(len(times))
        for i in range(1, len(times) - 1):
            incoming, outgoing = points[i] - points[i-1], points[i+1] - points[i]
            a, b = np.linalg.norm(incoming), np.linalg.norm(outgoing)
            if a > 1e-10 and b > 1e-10:
                angles[i] = math.acos(float(np.clip(np.dot(incoming / a, outgoing / b), -1., 1.)))
        samples = []
        for frame, time in enumerate(times):
            values = {'speed': float(speeds[frame]), 'acceleration': float(accelerations[frame]),
                      'jerk': float(jerks[frame]), 'turn': float(angles[frame])}
            samples.append(dict(frame=frame, time=float(time), position=points[frame].tolist(),
                                speed=values['speed'], acceleration=values['acceleration'],
                                jerk=values['jerk'], turn_angle=values['turn']))
            for kind, threshold in thresholds.items():
                if threshold is not None and values[kind] > threshold:
                    flags.append(dict(bone=bone, frame=frame, time=float(time), kind=kind, value=values[kind]))
        paths[bone] = samples
    return dict(paths=paths, flags=flags)
