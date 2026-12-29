"""Offline animated effect parameters, with no renderer or keyframe side effects.

``evaluate_effect`` samples an inclusive integer-frame interval at an absolute
frame. FPS is a positive (numerator, denominator) pair; frequencies are cycles
per second. Animated frequency uses its sampled value times absolute time; it
is not integrated over the track. Pulse starts at its minimum at time zero. Scan phase is in [0, 1)
cycles, and flicker is a deterministic unit scalar derived from seed and frame.
Scalar and scene-linear RGB(A) inputs may instead be lookdev_tracks. Tracks
are evaluated at the absolute frame and are never modified. Validation checks
all authored keys and the sampled value, including cubic overshoot at that frame.
"""
from fractions import Fraction
import hashlib
import math
from typing import TypedDict

from lookdev_tracks import MAX_FRAME, evaluate_track, validate_track
from rig_errors import RigError, require


class AlphaDissolve(TypedDict):
    type: str
    progress: object
    edge_width: object
    edge_color: object


class HologramScanline(TypedDict):
    type: str
    scan_freq: object
    flicker_seed: int
    fresnel_rim: object


class EmissivePulse(TypedDict):
    type: str
    freq_hz: object
    min_watts: object
    max_watts: object


_LIMIT = 1_000_000_000


def _number(value, low, high):
    require(type(value) in (int, float) and -_LIMIT <= value <= _LIMIT
            and math.isfinite(value) and low <= value <= high,
            'LOOKDEV_FX', 'Expected a finite number in range.')
    return value


def _color(value):
    require(isinstance(value, list) and len(value) in (3, 4),
            'LOOKDEV_FX', 'Expected scene-linear RGB or RGBA.')
    return [_number(v, 0, 1 if i == 3 else _LIMIT) for i, v in enumerate(value)]


def _sample(value, frame, kind, low=0, high=_LIMIT):
    check = _color if kind == 'color' else lambda v: _number(v, low, high)
    if isinstance(value, dict):
        try:
            track = validate_track(value)
        except OverflowError as exc:
            raise RigError('LOOKDEV_FX', 'Track contains a number too large to validate.') from exc
        require(track['property'] == kind, 'LOOKDEV_FX', 'Incorrect track semantic.')
        for key in track['keys']:
            check(key['value'])
        value = evaluate_track(track, frame)
    return check(value)


def _phase(freq, frame, fps):
    # Exact rational reduction before float conversion avoids losing the phase
    # for large absolute frames and non-integral rates.
    cycles = Fraction(freq) * frame * fps[1] / fps[0]
    phase = float(cycles % 1)
    return 0.0 if phase == 1.0 else phase


def evaluate_effect(effect, frame, *, fps, interval):
    """Return sampled numerical parameters; reject invalid inputs with RigError."""
    require(isinstance(interval, (tuple, list)) and len(interval) == 2 and
            all(type(x) is int and 0 <= x <= MAX_FRAME for x in interval) and
            interval[0] <= interval[1], 'LOOKDEV_FX', 'Invalid frame interval.')
    require(type(frame) is int and interval[0] <= frame <= interval[1],
            'LOOKDEV_FX', 'Frame must be inside the requested interval.')
    require(isinstance(fps, (tuple, list)) and len(fps) == 2 and
            all(type(x) is int and 0 < x <= _LIMIT for x in fps),
            'LOOKDEV_FX', 'FPS must be a positive bounded rational pair.')
    require(isinstance(effect, dict), 'LOOKDEV_FX', 'Expected an effect object.')
    kind = effect.get('type')
    fields = {'alpha_dissolve': {'type', 'progress', 'edge_width', 'edge_color'},
              'hologram_scanline': {'type', 'scan_freq', 'flicker_seed', 'fresnel_rim'},
              'emissive_pulse': {'type', 'freq_hz', 'min_watts', 'max_watts'}}
    require(isinstance(kind, str) and kind in fields and set(effect) == fields[kind], 'LOOKDEV_FX', 'Invalid effect fields.')
    scalar = lambda name, high=_LIMIT: _sample(effect[name], frame, 'scalar', 0, high)
    if kind == 'alpha_dissolve':
        return {'progress': scalar('progress', 1), 'edge_width': scalar('edge_width', 1),
                'edge_color': _sample(effect['edge_color'], frame, 'color')}
    if kind == 'hologram_scanline':
        freq = scalar('scan_freq')
        seed = effect['flicker_seed']
        require(type(seed) is int and 0 <= seed <= _LIMIT, 'LOOKDEV_FX', 'Invalid flicker seed.')
        # Stable across processes and platforms, without global random state.
        digest = hashlib.sha256(f'{seed}:{frame}'.encode('ascii')).digest()
        flicker = int.from_bytes(digest[:8], 'big') / (2**64 - 1)
        return {'scan_freq': freq, 'scan_phase': _phase(freq, frame, fps),
                'flicker': flicker, 'fresnel_rim': scalar('fresnel_rim', 1)}
    freq, minimum, maximum = scalar('freq_hz'), scalar('min_watts'), scalar('max_watts')
    require(minimum <= maximum, 'LOOKDEV_FX', 'Minimum power exceeds maximum.')
    phase = _phase(freq, frame, fps)
    watts = minimum + (maximum - minimum) * (1 - math.cos(2 * math.pi * phase)) / 2
    return {'freq_hz': freq, 'min_watts': minimum, 'max_watts': maximum, 'watts': watts}
