"""Renderer-free shutter timing in exact global frame fractions.

Cinematics times use frame/ticks/ticks_per_frame; the animation clock uses
frame/subframe_ticks. Shot coverage is mandatory and half-open. A shutter may
close exactly at the cut, but neither its reference time nor a sample may be
at the cut. Samples are uniformly spaced bin midpoints, including for one
sample. No camera, motion or renderer evaluation is performed here.
"""
from fractions import Fraction
import math

from animation3d_time import TICKS_PER_FRAME, at_seconds, frame_position, rate
from rig_errors import require


def _fraction(value, name):
    # JSON numbers can arrive as floats; their decimal spelling is the input,
    # avoiding binary float arithmetic in all subsequent calculations.
    valid = type(value) is int or isinstance(value, Fraction) or (type(value) is float and math.isfinite(value))
    require(valid, 'CINEMATICS_SHUTTER', name + ' must be a finite number.')
    return Fraction(str(value)) if type(value) is float else Fraction(value)


def from_cinematics_time(value):
    """Validate and translate a Cinematics3D time to an exact frame position."""
    require(isinstance(value, dict) and set(value) == {'frame', 'ticks', 'ticks_per_frame'}
            and type(value['ticks_per_frame']) is int and value['ticks_per_frame'] == TICKS_PER_FRAME,
            'CINEMATICS_TIME', 'Expected Cinematics3D frame, ticks and one million ticks per frame.')
    return frame_position({'frame': value['frame'], 'subframe_ticks': value['ticks']})


def to_animation_time(position, fps):
    """Convert an exact frame position to the animation clock, rejecting lost ticks."""
    position = _fraction(position, 'position')
    return at_seconds(position / rate(fps), fps)


def shutter_frames(fps, *, angle=None, duration=None):
    """Convert degrees or seconds to frames, using the registry's [0, 2] range."""
    frames_per_second = rate(fps)
    require((angle is None) != (duration is None), 'CINEMATICS_SHUTTER',
            'Provide exactly one of shutter angle or duration.')
    width = (_fraction(angle, 'angle') / 360 if angle is not None
             else _fraction(duration, 'duration') * frames_per_second)
    require(0 <= width <= 2, 'CINEMATICS_SHUTTER', 'Shutter width must be in [0, 2] frames.')
    return width


def plan(frame, fps, shot_start, shot_end, *, width, samples, placement='center', offset=0):
    """Return exact opening, closing, midpoint samples and seconds for one shot.

    Width and offset are in frames. Coverage must include the entire exposure,
    even if the midpoint samples happen to lie within the shot. The input frame
    itself must also lie within the shot, regardless of offset.
    """
    frames_per_second = rate(fps)
    position = from_cinematics_time(frame)
    start = from_cinematics_time(shot_start)
    end = from_cinematics_time(shot_end)
    width = _fraction(width, 'width')
    offset = _fraction(offset, 'offset')
    require(0 <= width <= 2, 'CINEMATICS_SHUTTER', 'Shutter width must be in [0, 2] frames.')
    require(type(samples) is int and 1 <= samples <= 256, 'CINEMATICS_SHUTTER',
            'Sample count must be an integer in [1, 256].')
    require(placement in ('start', 'center', 'end'), 'CINEMATICS_SHUTTER', 'Unknown shutter placement.')
    require(start < end and start <= position < end, 'CINEMATICS_COVERAGE',
            'Reference time must be inside a nonempty shot.')
    anchor = position + offset
    opening = anchor - {'start': 0, 'center': width / 2, 'end': width}[placement]
    closing = opening + width
    points = tuple(opening + width * Fraction(2 * i + 1, 2 * samples) for i in range(samples))
    require(start <= opening and closing <= end and all(start <= p < end for p in points),
            'CINEMATICS_COVERAGE', 'Shutter exposure or samples fall outside shot coverage.')
    return {'opening': opening, 'closing': closing, 'samples': points,
            'sample_seconds': tuple(p / frames_per_second for p in points)}
