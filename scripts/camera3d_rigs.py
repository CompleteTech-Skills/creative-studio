"""Physical camera supports baked to exact per-frame Camera3D transforms.

Dolly track, jib crane, Steadicam follower and handheld rotation. Every function
returns a complete sequence, so seeking is list indexing and no filter state
survives a call:

    {'fps': rate, 'duration_frames': N,
     'samples': [{'time': {'frame': i, 'subframe_ticks': 0}, 'transform': trs}, ...]}

`trs` is the canonical unit-scale Camera3D transform: right-handed Y-up meters,
XYZW quaternion, local -Z view and +Y up. There are N+1 samples because frame N
is the terminal boundary, which guides interpolation and is never an output frame.
`animation_tracks` converts a sequence to two Animation3D camera tracks.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from animation3d_contracts import KINDS, validate_contract
from animation3d_time import frame_position, rate
from rig_errors import require
from rig_math import qmul

MAX_FRAMES = 100_000
MAX_RAIL_POINTS = 4096
MAX_KEYS = 4096
MAX_COORDINATE_M = 1e6
# Arc-length intervals of one segment, graded towards its ends: a sharp corner
# slows the curve right beside a rail point, where even spacing loses accuracy.
_HALF_KNOTS = [2.**-power for power in (12, 10, 8, 6, 4, 2, 1)]
_KNOTS = np.array([0., *_HALF_KNOTS, *(1-knot for knot in _HALF_KNOTS[-2::-1]), 1.])
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(8)
_GAUSS_X, _GAUSS_W = (_GAUSS_X+1)/2, _GAUSS_W/2


def _require(condition, message):
    require(condition, 'CAMERA_RIG_INPUT', message, stage='camera3d')


def _is_number(value, low, high):
    # Comparison alone rejects NaN and infinity, and is safe for huge integers.
    return (isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
            and bool(low <= value <= high))


def _is_list(value):
    return isinstance(value, (list, tuple)) or isinstance(value, np.ndarray) and value.ndim > 0


def _number(value, name, low, high):
    _require(_is_number(value, low, high), f'{name} must be a finite number in [{low:g},{high:g}].')
    return float(value)


def _duration(value):
    _require(type(value) is int and 1 <= value <= MAX_FRAMES,
             f'duration_frames must be an integer in 1..{MAX_FRAMES}.')
    return value


def _points(value, name, low, high):
    """Finite Nx3 meters; strings, booleans and ragged rows are never coerced."""
    _require(_is_list(value) and low <= len(value) <= high, f'{name} needs {low}..{high} points.')
    for row in value:
        _require(_is_list(row) and len(row) == 3
                 and all(_is_number(x, -MAX_COORDINATE_M, MAX_COORDINATE_M) for x in row),
                 f'{name} needs finite [x,y,z] meters within {MAX_COORDINATE_M:g}.')
    return np.array([[float(x) for x in row] for row in value])


def _point_or_samples(value, name, count):
    """One held world point, or exactly one world point per sample."""
    _require(_is_list(value) and len(value) > 0, f'{name} needs a point or one per sample.')
    if _is_list(value[0]):
        return _points(value, name, count, count)
    return np.repeat(_points([value], name, 1, 1), count, axis=0)


def _channel(value, name, low, high, count):
    """A held number, or Animation3D float keys evaluated at every frame."""
    if not isinstance(value, (list, tuple)):
        return np.full(count, _number(value, name, low, high))
    _require(1 <= len(value) <= MAX_KEYS, f'{name} needs 1..{MAX_KEYS} keys.')
    keys = list(value)
    # Any plain float target admits the keys; the range of this setting is checked below.
    validate_contract(dict(schema_version=1, kind=KINDS['track'], value=dict(
        id=name, target=dict(kind='camera', camera_id='camera', property='focus_distance'), value_type='float',
        default_value=0, keys=keys, extrapolation_before='hold', extrapolation_after='hold', enabled=True)))
    times = np.array([float(frame_position(key['time'])) for key in keys])
    _require(times[-1] <= count-1, f'{name} has a key beyond the terminal frame.')
    frames = np.arange(count, dtype=float)
    result = np.where(frames < times[0], float(keys[0]['value']), float(keys[-1]['value']))
    for a, b, start, end in zip(keys, keys[1:], times, times[1:]):
        inside = (frames >= start) & (frames < end)
        t, span = (frames[inside]-start)/(end-start), end-start
        mode = a.get('interpolation', 'linear')
        if mode == 'step':
            result[inside] = a['value']
        elif mode == 'linear':
            result[inside] = a['value']+(b['value']-a['value'])*t
        else:
            result[inside] = ((2*t**3-3*t*t+1)*a['value']+(t**3-2*t*t+t)*span*a['out_tangent']
                              +(3*t*t-2*t**3)*b['value']+(t**3-t*t)*span*b['in_tangent'])
    # Hermite segments may pass their end values, so check what was evaluated.
    _require(bool(np.all((result >= low) & (result <= high))), f'{name} leaves [{low:g},{high:g}].')
    return result


def _turn(axis, angles):
    result = np.zeros((4, len(angles)))
    result[axis] = np.sin(angles/2)
    result[3] = np.cos(angles/2)
    return result


def _heading(directions, name):
    """Yaw and pitch of world view directions; a vertical view has no level horizon."""
    lengths = np.linalg.norm(directions, axis=1)
    level = np.hypot(directions[:, 0], directions[:, 2])
    _require(bool(np.all((lengths > 1e-9) & (level > 1e-8*lengths))),
             f'{name} leaves the camera without a view direction or looking straight up or down.')
    return np.arctan2(-directions[:, 0], -directions[:, 2]), np.arctan2(directions[:, 1], level)


def _sequence(positions, rotations, fps):
    """Pack 3-vectors and (4,N) quaternions, keeping neighbouring signs aligned."""
    rotations = rotations.T/np.linalg.norm(rotations.T, axis=1)[:, None]
    flips = np.where(np.einsum('ij,ij->i', rotations[1:], rotations[:-1]) < 0, -1., 1.)
    rotations[1:] *= np.cumprod(flips)[:, None]
    return dict(fps=dict(numerator=fps.numerator, denominator=fps.denominator), duration_frames=len(positions)-1,
                samples=[dict(time=dict(frame=frame, subframe_ticks=0),
                              transform=dict(translation=position, rotation=rotation, scale=[1, 1, 1]))
                         for frame, (position, rotation) in enumerate(zip(positions.tolist(), rotations.tolist()))])


def _unpack(sequence):
    """Admit a sequence of the documented shape and return positions, rotations, fps."""
    _require(isinstance(sequence, dict) and set(sequence) == {'fps', 'duration_frames', 'samples'},
             'Expected a camera sequence with fps, duration_frames and samples.')
    fps, count, samples = rate(sequence['fps']), _duration(sequence['duration_frames'])+1, sequence['samples']
    _require(isinstance(samples, list) and len(samples) == count, 'A sequence needs duration_frames+1 samples.')
    for frame, sample in enumerate(samples):
        _require(isinstance(sample, dict) and set(sample) == {'time', 'transform'}
                 and sample['time'] == dict(frame=frame, subframe_ticks=0)
                 and isinstance(sample['transform'], dict)
                 and set(sample['transform']) == {'translation', 'rotation', 'scale'}
                 and sample['transform']['scale'] == [1, 1, 1],
                 'Samples must be whole consecutive frames with unit-scale transforms.')
        rotation = sample['transform']['rotation']
        _require(isinstance(rotation, (list, tuple)) and len(rotation) == 4
                 and all(_is_number(x, -1.1, 1.1) for x in rotation) and abs(math.hypot(*rotation)-1) < 1e-5,
                 'Sample rotations must be normalized XYZW quaternions.')
    positions = _points([sample['transform']['translation'] for sample in samples], 'samples', count, count)
    return positions, np.array([sample['transform']['rotation'] for sample in samples], dtype=float), fps


class _Rail:
    """Centripetal Catmull-Rom rail through every point, measured by arc length."""

    def __init__(self, points, closed):
        _require(type(closed) is bool, 'closed must be a boolean.')
        points = _points(points, 'rail_points_m', 2, MAX_RAIL_POINTS)
        if closed and np.array_equal(points[0], points[-1]):
            points = points[:-1]
        _require(not closed or len(points) >= 3, 'A closed rail needs three distinct points.')
        self.count = len(points)
        ends = np.roll(points, -1, axis=0) if closed else points[1:]
        starts = points[:len(ends)]
        chords = ends-starts
        lengths = np.linalg.norm(chords, axis=1)
        _require(bool(np.all(lengths > 1e-6)), 'Neighbouring rail points must be distinct.')
        # Centripetal knots cannot form cusps or loops inside a segment, however
        # unevenly the rail points are spaced.
        spans = np.sqrt(lengths)[:, None]
        slopes = chords/spans
        tangents = np.empty_like(points)
        before = np.arange(self.count)-1 if closed else np.arange(self.count-2)
        after = (before+1) % len(ends)
        tangents[after] = (slopes[before]*spans[after]+slopes[after]*spans[before])/(spans[before]+spans[after])
        if not closed:
            tangents[0], tangents[-1] = slopes[0], slopes[-1]
        a, b = tangents[:len(ends)]*spans, np.roll(tangents, -1, axis=0)[:len(ends)]*spans
        self.coefficients = np.stack((starts, a, 3*chords-2*a-b, a+b-2*chords), axis=1)
        self.segments = len(ends)
        segment = np.repeat(np.arange(self.segments), len(_KNOTS)-1)
        low, high = np.tile(_KNOTS[:-1], self.segments), np.tile(_KNOTS[1:], self.segments)
        slowest = min(self._speed(segment, low[:, None]).min(), self._speed(segment, high[:, None]).min())
        _require(slowest > 1e-6*lengths.min(), 'The rail doubles straight back on itself; round the turn with more points.')
        self.table = np.r_[0., np.cumsum(self._length(segment, low, high))]
        self.length_m = float(self.table[-1])

    def _derivative(self, segment, u):
        _, a, b, c = np.moveaxis(self.coefficients[segment], 1, 0)
        return a[:, None]+u[..., None]*(2*b[:, None]+3*u[..., None]*c[:, None])

    def _speed(self, segment, u):
        return np.linalg.norm(self._derivative(segment, u), axis=-1)

    def _length(self, segment, low, high):
        span = (high-low)[:, None]
        return (self._speed(segment, low[:, None]+span*_GAUSS_X)*_GAUSS_W).sum(axis=1)*span[:, 0]

    def at(self, distances):
        """Position, view tangent, segment and segment-local fraction at each distance."""
        interval = np.clip(np.searchsorted(self.table, distances, side='right')-1, 0, len(self.table)-2)
        segment, step = np.divmod(interval, len(_KNOTS)-1)
        start = _KNOTS[step]
        wanted = distances-self.table[interval]
        low, high = start, _KNOTS[step+1]
        u = low+(high-low)*np.clip(wanted/(self.table[interval+1]-self.table[interval]), 0, 1)
        # Newton steps on the exact arc-length integral, held inside a shrinking
        # bracket so a slow (tight) corner cannot throw a step off the interval.
        for _ in range(60):
            error = self._length(segment, start, u)-wanted
            if np.max(np.abs(error)) <= 1e-13*self.length_m:
                break
            low, high = np.where(error < 0, u, low), np.where(error > 0, u, high)
            newton = u-error/np.maximum(self._speed(segment, u[:, None])[:, 0], 1e-300)
            u = np.where((newton >= low) & (newton <= high), newton, (low+high)/2)
        p, a, b, c = np.moveaxis(self.coefficients[segment], 1, 0)
        t = u[:, None]
        return p+t*(a+t*(b+t*c)), self._derivative(segment, t)[:, 0], segment, u

    def profile(self, value, name, low, high, segment, u):
        """One number, or one per rail point eased between points with no overshoot."""
        if not isinstance(value, (list, tuple)):
            return np.full(len(u), _number(value, name, low, high))
        _require(len(value) == self.count, f'{name} needs one number or one per distinct rail point.')
        values = np.array([_number(item, name, low, high) for item in value])
        a, b = values[segment], values[(segment+1) % self.count]
        return a+(b-a)*u*u*(3-2*u)


def dolly_track(rail_points_m, *, duration_frames, fps, closed=False, elevation_m=0.0, bank_rad=0.0, aim_m=None):
    """Run a dolly along a smooth rail at constant speed, end to end.

    The rail passes through every point and may rise and fall with them.
    `elevation_m` mounts the camera above the rail along world +Y. Positive
    `bank_rad` leans the top of the camera to its own right. Each is one number
    or one per rail point. The camera looks along the rail, or at `aim_m`: one
    world point, or one per sample. Constant speed describes the dolly on its
    rail; a changing elevation adds the camera's own vertical movement.
    """
    count, fps = _duration(duration_frames)+1, rate(fps)
    rail = _Rail(rail_points_m, closed)
    positions, directions, segment, u = rail.at(np.linspace(0, rail.length_m, count))
    positions[:, 1] += rail.profile(elevation_m, 'elevation_m', -1000, 1000, segment, u)
    if aim_m is not None:
        directions = _point_or_samples(aim_m, 'aim_m', count)-positions
    yaw, pitch = _heading(directions, 'The rail' if aim_m is None else 'aim_m')
    bank = rail.profile(bank_rad, 'bank_rad', -math.pi/2, math.pi/2, segment, u)
    return _sequence(positions, qmul(qmul(_turn(1, yaw), _turn(0, pitch)), _turn(2, -bank)), fps)


def jib_crane(*, duration_frames, fps, base_m, pedestal_height_m, arm_length_m, boom_pitch_rad=0.0, swing_yaw_rad=0.0,
              head_pan_rad=0.0, head_tilt_rad=0.0, aim_m=None):
    """Swing a rigid boom on a pedestal, with a self-leveling camera head.

    The pivot is `pedestal_height_m` above `base_m`; the camera sits exactly
    `arm_length_m` from it. At zero pitch and yaw the arm points along world -Z.
    Positive pitch raises the arm, positive yaw swings it left (about +Y).
    Without `aim_m` the head turns with the arm, stays level through any boom
    pitch, and adds its own pan and tilt. With `aim_m` it tracks that point, or
    one point per sample, and pan and tilt must stay zero. The horizon is level
    in both cases. Every parameter but the base and the arm takes a number or
    Animation3D float keys.
    """
    count, fps = _duration(duration_frames)+1, rate(fps)
    length = _number(arm_length_m, 'arm_length_m', 0.01, 1000)
    pivots = _point_or_samples(base_m, 'base_m', count)
    pivots[:, 1] += _channel(pedestal_height_m, 'pedestal_height_m', 0, 1000, count)
    boom = _channel(boom_pitch_rad, 'boom_pitch_rad', -math.pi/2, math.pi/2, count)
    yaw = _channel(swing_yaw_rad, 'swing_yaw_rad', -1000, 1000, count)
    arms = np.column_stack((-np.sin(yaw)*np.cos(boom), np.sin(boom), -np.cos(yaw)*np.cos(boom)))
    positions = pivots+length*arms
    pan = _channel(head_pan_rad, 'head_pan_rad', -1000, 1000, count)
    pitch = _channel(head_tilt_rad, 'head_tilt_rad', -math.pi/2, math.pi/2, count)
    yaw = yaw+pan
    if aim_m is not None:
        _require(not pan.any() and not pitch.any(), 'An aimed head cannot also pan or tilt.')
        yaw, pitch = _heading(_point_or_samples(aim_m, 'aim_m', count)-positions, 'aim_m')
    return _sequence(positions, qmul(_turn(1, yaw), _turn(0, pitch)), fps)


def _critically_damped(targets, frequency_hz, step_s):
    """Exact response of x'' = w^2 (target - x) - 2 w x' to straight-line targets.

    The solution is closed form over each frame, so it is stable at any stiffness
    and does not depend on a substep count. Its impulse response is never
    negative: the output is a weighted average of the targets so far and cannot
    pass the furthest of them.
    """
    omega = math.tau*frequency_hz
    decay = math.exp(-omega*step_s)
    result = np.empty_like(targets)
    result[0], velocity = targets[0], np.zeros(3)
    for index in range(1, len(targets)):
        slope = (targets[index]-targets[index-1])/step_s
        lag = 2*slope/omega
        offset = result[index-1]-targets[index-1]+lag
        rise = velocity-slope+omega*offset
        end = (offset+rise*step_s)*decay
        result[index] = targets[index]-lag+end
        velocity = slope+rise*decay-omega*end
    return result


def steadicam_follow(targets_m, *, fps, offset_m, frequency_hz=0.8, aim_frequency_hz=1.6):
    """Follow a noisy subject path with a critically damped spring and damper.

    `targets_m` holds one world position per frame, terminal boundary included.
    The camera starts at rest `offset_m` (world axes) from the first and looks at
    the subject with a level horizon. Position and view each have a natural
    frequency: lower is smoother and trails further, by 1/(pi*frequency) seconds
    behind a subject at constant speed. Neither ever overshoots.
    """
    fps = rate(fps)
    targets = _points(targets_m, 'targets_m', 2, MAX_FRAMES+1)
    offset = _points([offset_m], 'offset_m', 1, 1)[0]
    frequency = _number(frequency_hz, 'frequency_hz', 0.01, 100)
    aim_frequency = _number(aim_frequency_hz, 'aim_frequency_hz', 0.01, 100)
    step = float(1/fps)
    positions = _critically_damped(targets, frequency, step)+offset
    yaw, pitch = _heading(_critically_damped(targets, aim_frequency, step)-positions, 'offset_m')
    return _sequence(positions, qmul(_turn(1, yaw), _turn(0, pitch)), fps)


def _seeded(seed, *label):
    digest = hashlib.sha256(':'.join(map(str, (seed, *label))).encode()).digest()
    return int.from_bytes(digest[:8], 'big')/2**64


def _wander(seed, band, axis, amplitude, frequency_hz, seconds):
    """Four seeded sines within 25% of a frequency; their sum stays within amplitude."""
    return sum(np.sin(math.tau*(frequency_hz*(.75+.5*_seeded(seed, band, axis, i, 'rate'))*seconds
                                + _seeded(seed, band, axis, i, 'phase'))) for i in range(4))*amplitude/4


def handheld_imu(sequence, *, seed, breathing_rad=0.006, breathing_hz=0.25, tremor_rad=0.0008, tremor_hz=8.0):
    """Add operator breathing and muscle tremor to a sequence, as rotation only.

    The two amplitudes bound the camera-local pitch; yaw gets 60% and roll 40% of
    them. The profile is a pure function of the seed and of time in seconds, so
    the same seed gives the same motion at any frame rate and in any order.
    A band the frame rate cannot represent is refused rather than aliased.
    """
    positions, rotations, fps = _unpack(sequence)
    _require(type(seed) is int and 0 <= seed < 2**32, 'seed must be an integer in 0..4294967295.')
    bands = [('breathing', _number(breathing_rad, 'breathing_rad', 0, .5), _number(breathing_hz, 'breathing_hz', .01, 100)),
             ('tremor', _number(tremor_rad, 'tremor_rad', 0, .5), _number(tremor_hz, 'tremor_hz', .01, 100))]
    seconds = np.array([float(frame/fps) for frame in range(len(positions))])
    angles = np.zeros((3, len(positions)))
    for band, amplitude, frequency in bands:
        if amplitude:
            _require(1.25*frequency < fps/2, f'{band}_hz is too fast for this frame rate; use less than {float(fps/2.5):g}.')
            for axis, share in enumerate((1., .6, .4)):
                angles[axis] += _wander(seed, band, axis, amplitude*share, frequency, seconds)
    shake = qmul(qmul(_turn(1, angles[1]), _turn(0, angles[0])), _turn(2, angles[2]))
    return _sequence(positions, qmul(rotations.T, shake), fps)


def animation_tracks(sequence, camera_id):
    """Convert a sequence to admitted Animation3D translation and rotation tracks."""
    positions, rotations, _ = _unpack(sequence)
    tracks = []
    for name, value_type, mode, values in (('translation', 'vec3', 'linear', positions.tolist()),
                                           ('rotation', 'quaternion', 'quaternion-slerp', rotations.tolist())):
        track = dict(id='camera-'+name, target=dict(kind='camera', camera_id=camera_id, property=name),
                     value_type=value_type, coordinate_space='world', default_value=values[0],
                     keys=[dict(time=dict(frame=frame, subframe_ticks=0), value=value, interpolation=mode)
                           for frame, value in enumerate(values)],
                     extrapolation_before='hold', extrapolation_after='hold', enabled=True)
        validate_contract(dict(schema_version=1, kind=KINDS['track'], value=track))
        tracks.append(track)
    return tracks
