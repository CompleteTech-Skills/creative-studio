"""Sample evaluated camera-relative source motion for offline stereo previews.

World positions and camera matrices are sampled at exact frame times. Camera
world matrices must be rigid transforms; local +X is listener right, +Y is up,
and local -Z is forward. The returned direct/reverberant values are amplitude
ratios in dB: the direct amplitude uses the same inverse-square gain and
one-metre near-distance clamp as :mod:`audio_spatial_3d`, divided by the
explicit reverberant reference amplitude. They are not energy ratios.
"""
from fractions import Fraction
import math
import numbers

import numpy as np

from audio_spatial_3d import render_stereo
import rig_math


_MAX_AUDIO_SAMPLES = 1_000_000
_MAX_WORLD_COORDINATE = 1e9


def _finite_number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f'{name} must be finite and numeric')
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be finite and numeric') from exc
    if not math.isfinite(result):
        raise ValueError(f'{name} must be finite and numeric')
    return result


def _time(value):
    if isinstance(value, bool):
        raise ValueError('frame_times must be exact finite numbers')
    if isinstance(value, Fraction):
        result = value
    elif isinstance(value, numbers.Integral):
        result = Fraction(int(value), 1)
    elif isinstance(value, numbers.Real):
        number = _finite_number(value, 'frame time')
        result = Fraction(str(number))
    else:
        raise ValueError('frame_times must be exact finite numbers')
    if result < 0:
        raise ValueError('frame_times must be nonnegative')
    return result


def _rigid_rotation(matrix):
    if not np.isfinite(matrix).all():
        raise ValueError('camera world matrices must be finite')
    if np.max(np.abs(matrix)) > _MAX_WORLD_COORDINATE:
        raise ValueError('camera world matrices exceed numerical bounds')
    if not np.allclose(matrix[3], (0, 0, 0, 1), rtol=0, atol=1e-9):
        raise ValueError('camera world matrices must be affine rigid transforms')
    rotation = matrix[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-7)
            or not math.isclose(float(np.linalg.det(rotation)), 1.0, rel_tol=0, abs_tol=1e-7)):
        raise ValueError('camera world matrices must have a proper rigid rotation')
    return rotation


def render_preview(source_positions, camera_world_matrices, frame_times, sample_rate,
                   samples, reverberant_reference_level, *, shot_ids=None):
    """Return listener-relative positions, stereo, and direct/reverberant dB.

    Source positions and camera world matrices have one entry per evaluated
    frame. ``frame_times`` are strictly increasing seconds; ``Fraction`` values
    preserve exact fractional boundaries. Audio samples are evaluated at
    ``i / sample_rate`` and linearly interpolated between frames. Optional
    ``shot_ids`` label frames and must change only at cuts. Each shot is sampled
    and rendered independently, so neither motion interpolation nor renderer
    state crosses a cut. The audio sample count is capped before output arrays
    are allocated.
    """
    rate = _finite_number(sample_rate, 'sample_rate')
    if rate <= 0:
        raise ValueError('sample_rate must be finite and positive')
    reference = _finite_number(reverberant_reference_level, 'reverberant_reference_level')
    if reference <= 0:
        raise ValueError('reverberant_reference_level must be positive')
    try:
        signal = np.asarray(samples, dtype=float)
        source = np.asarray(source_positions, dtype=float)
        cameras = np.asarray(camera_world_matrices, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('samples, positions, and matrices must be numeric') from exc
    if signal.ndim != 1 or not 2 <= len(signal) <= _MAX_AUDIO_SAMPLES or not np.isfinite(signal).all():
        raise ValueError('samples must be finite mono audio within the allocation limit')
    count = len(source) if source.ndim else 0
    if source.shape != (count, 3) or cameras.shape != (count, 4, 4) or count < 2:
        raise ValueError('expected one 3D source position and 4x4 camera matrix per frame')
    if not np.isfinite(source).all() or np.max(np.abs(source)) > _MAX_WORLD_COORDINATE:
        raise ValueError('source positions must be finite and within numerical bounds')
    times = [_time(value) for value in frame_times]
    if len(times) != count or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('frame_times must strictly increase with one time per frame')
    rotations = [rig_math.matrix_quaternion(_rigid_rotation(matrix)) for matrix in cameras]

    if shot_ids is None:
        ids = [0] * count
    else:
        ids = list(shot_ids)
        if len(ids) != count:
            raise ValueError('shot_ids must have one label per frame')
        # A shot label may not reappear after another shot: that would make its
        # time domain ambiguous and could interpolate through a cut.
        closed = set()
        for previous, current in zip(ids, ids[1:]):
            if current != previous:
                closed.add(previous)
                if current in closed:
                    raise ValueError('shot_ids must describe contiguous shots')

    starts = [0]
    starts.extend(i for i in range(1, count) if ids[i] != ids[i - 1])
    starts.append(count)
    sample_times = [Fraction(i, 1) / Fraction(str(rate)) for i in range(len(signal))]
    if sample_times[0] < times[0] or sample_times[-1] > times[-1]:
        raise ValueError('audio sample times must lie within the evaluated frame range')

    positions = np.empty((len(signal), 3), dtype=float)
    stereo = np.zeros((len(signal), 2), dtype=float)
    direct_db = np.empty(len(signal), dtype=float)
    for shot_number, (shot_start, shot_end) in enumerate(zip(starts, starts[1:])):
        frame_times_shot = times[shot_start:shot_end]
        # A cut owns samples from its first evaluated frame up to the next
        # shot's first frame. Holding the final pose through that interval
        # avoids an uncovered sample gap without interpolating across the cut.
        first_sample = next((i for i, t in enumerate(sample_times) if t >= frame_times_shot[0]), len(signal))
        if shot_number + 1 < len(starts) - 1:
            next_start = times[starts[shot_number + 1]]
            last_sample = next((i for i, t in enumerate(sample_times) if t >= next_start), len(signal))
        else:
            last_sample = len(signal)
        if first_sample == last_sample:
            continue
        if last_sample - first_sample < 2:
            raise ValueError('each rendered shot must contain at least two audio samples')
        query = np.fromiter((float(t) for t in sample_times[first_sample:last_sample]), float)
        frame_seconds = np.fromiter((float(t) for t in frame_times_shot), float)
        src = source[shot_start:shot_end]
        cam = cameras[shot_start:shot_end]
        world = np.column_stack([np.interp(query, frame_seconds, src[:, axis]) for axis in range(3)])
        matrix = np.empty((len(query), 4, 4), dtype=float)
        for row in range(3):
            for column in range(4):
                matrix[:, row, column] = np.interp(query, frame_seconds, cam[:, row, column])
        # Interpolate evaluated camera orientation by interpolating its local
        # axes then orthonormalizing, avoiding element-wise matrix shear.
        relative = np.empty_like(world)
        for j, t in enumerate(query):
            right_index = min(int(np.searchsorted(frame_seconds, t, side='right')), len(frame_seconds) - 1)
            left_index = max(0, right_index - 1)
            if right_index == left_index:
                rotation = rig_math.qmatrix(rotations[shot_start + left_index])
            else:
                blend = (t - frame_seconds[left_index]) / (frame_seconds[right_index] - frame_seconds[left_index])
                quaternion = rig_math.slerp(rotations[shot_start + left_index],
                                             rotations[shot_start + right_index], blend)
                rotation = rig_math.qmatrix(quaternion)
            relative[j] = rotation.T @ (world[j] - matrix[j, :3, 3])
        positions[first_sample:last_sample] = relative
        distance = np.linalg.norm(relative, axis=1)
        gain = 1.0 / np.maximum(distance, 1.0) ** 2
        direct_db[first_sample:last_sample] = 20 * np.log10(gain / reference)
        stereo[first_sample:last_sample] = render_stereo(
            signal[first_sample:last_sample], rate, relative)
    if not np.isfinite(positions).all() or not np.isfinite(stereo).all() or not np.isfinite(direct_db).all():
        raise ValueError('preview produced non-finite values')
    return {'positions': positions, 'stereo': stereo,
            'direct_to_reverberant_db': direct_db}
