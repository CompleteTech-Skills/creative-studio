"""One-way transfer from evaluated rig motion to an anchored spring chain."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from rig_animation import evaluate_animation
from rig_errors import object_hash
from rig_skeleton import evaluate_fk
from physics_spring_chain import MAX_FRAMES, solve_chain


def _finite_vector(value, label):
    if isinstance(value, np.ndarray):
        valid = value.shape == (3,)
    else:
        valid = (isinstance(value, Sequence) and not isinstance(value, (str, bytes))
                 and len(value) == 3 and all(np.isscalar(item) for item in value))
    if not valid:
        raise ValueError(f'invalid {label} shape')
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'invalid {label}') from exc
    if not np.isfinite(result).all() or np.any(np.abs(result) > 1e6):
        raise ValueError(f'invalid {label}')
    return result


def _sample_times(times, duration):
    if isinstance(times, np.ndarray):
        valid_shape = times.ndim == 1 and 2 <= times.size <= MAX_FRAMES
    else:
        valid_shape = (isinstance(times, Sequence) and not isinstance(times, (str, bytes))
                       and 2 <= len(times) <= MAX_FRAMES)
    if not valid_shape:
        raise ValueError('invalid sample times shape or count')
    try:
        samples = np.asarray(times, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid sample times') from exc
    if not np.isfinite(samples).all() or samples[0] < 0 or samples[-1] > duration:
        raise ValueError('sample times must be finite and within the clip span')
    steps = np.diff(samples)
    if not np.all(steps > 0):
        raise ValueError('sample times must be strictly increasing')
    expected = (samples[-1] - samples[0]) / (len(samples) - 1)
    if expected <= 0 or not np.allclose(steps, expected, rtol=1e-10, atol=1e-12):
        raise ValueError('sample times must be evenly spaced')
    return samples


def drive_spring_chain(rig, clip, *, bone_id, attachment_offset, times,
                       rest_segments, solver_options, feedback=False):
    """Evaluate a bone-local attachment and simulate a secondary world-space chain.

    ``times`` must be an evenly spaced sequence within the clip's duration.
    The returned positions have shape ``(samples, segments + 1, 3)`` and are
    world-space meters. This adapter never writes to or modifies the driving rig.
    """
    if feedback:
        raise ValueError('spring-chain feedback into the driving pose is unsupported')
    if not isinstance(bone_id, str) or not bone_id:
        raise ValueError('invalid bone identifier')
    bones = {bone['id'] for bone in rig.skeleton['bones']}
    if bone_id not in bones:
        raise ValueError(f'missing attachment bone: {bone_id}')
    if isinstance(clip, str):
        try:
            clip_data = rig.clips[clip]
        except (KeyError, TypeError) as exc:
            raise ValueError('clip is not available on the rig') from exc
    else:
        clip_data = clip
    if not isinstance(clip_data, dict):
        raise ValueError('invalid clip')
    try:
        duration = float(clip_data['duration'])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid clip duration') from exc
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('invalid clip duration')
    sample_times = _sample_times(times, duration)
    offset = _finite_vector(attachment_offset, 'attachment offset')
    if not isinstance(solver_options, dict):
        raise ValueError('solver_options must be a mapping')
    required = {'fps', 'substeps', 'stiffness', 'drag', 'damping', 'max_angle_rad', 'gravity'}
    if set(solver_options) != required:
        raise ValueError('solver_options must specify the complete spring solver settings')
    try:
        fps = float(solver_options['fps'])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('invalid solver frame rate') from exc
    if isinstance(solver_options['fps'], bool) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('invalid solver frame rate')
    sample_interval = (sample_times[-1] - sample_times[0]) / (len(sample_times) - 1)
    if not math.isclose(sample_interval, 1.0 / fps, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError('sample interval must match the spring solver frame rate')

    roots = np.empty((len(sample_times), 3), dtype=np.float64)
    for index, time in enumerate(sample_times):
        pose = evaluate_animation(rig, clip_data, float(time))['pose']
        world = evaluate_fk(rig.skeleton, pose)[bone_id]
        point = world @ np.array([offset[0], offset[1], offset[2], 1.], dtype=np.float64)
        roots[index] = point[:3]
    positions = solve_chain(roots, rest_segments, **solver_options)

    # Bind the result to all authoritative inputs and the actual sampled driver.
    # JSON-compatible copies make this deterministic and easy to store elsewhere.
    rest = np.asarray(rest_segments, dtype=np.float64)
    options = dict(solver_options)
    options['gravity'] = _finite_vector(solver_options['gravity'], 'gravity').tolist()
    source_identity = {
        'rig_manifest': rig.manifest,
        'clip': clip_data,
        'bone_id': bone_id,
        'attachment_offset': offset.tolist(),
        'times': sample_times.tolist(),
        'root_positions': roots.tolist(),
        'rest_segments': rest.tolist(),
        'solver_inputs': options,
    }
    record = {
        'rig_id': rig.manifest.get('id'),
        'clip_id': clip_data.get('id'),
        'bone_id': bone_id,
        'attachment_offset': offset.tolist(),
        'times': sample_times.tolist(),
        'root_positions': roots.tolist(),
        'rest_segments': rest.tolist(),
        'solver_inputs': options,
        'source_hash': object_hash(source_identity),
        'coupling': 'one-way-animation-to-spring-chain',
    }
    return {'positions': positions, 'record': record}
