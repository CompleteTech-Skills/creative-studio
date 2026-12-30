"""Exact single-shot opacity schedules; no image execution."""
from fractions import Fraction

from animation3d_time import frame_position, rate
from rig_errors import require


def _position(value):
    require(isinstance(value, dict) and set(value) == {'frame', 'ticks', 'ticks_per_frame'}
            and type(value['ticks_per_frame']) is int and value['ticks_per_frame'] == 1_000_000,
            'CINEMATICS_FADE_TIME', 'Expected cinematic frame, ticks and one million ticks per frame.')
    return frame_position({'frame': value['frame'], 'subframe_ticks': value['ticks']})


class Schedule:
    """Map global shot positions to exact opacity and source-local seconds."""

    def __init__(self, start, end, fade_in, fade_out, fps):
        start, end = _position(start), _position(end)
        fade_in, fade_out = _position(fade_in), _position(fade_out)
        self._rate = rate(fps)
        require(start < end, 'CINEMATICS_FADE_INTERVAL', 'Shot bounds must form a positive interval.')
        require(fade_in >= 0 and fade_out >= 0, 'CINEMATICS_FADE_DURATION', 'Fade durations cannot be negative.')
        duration = end - start
        require(fade_in + fade_out <= duration, 'CINEMATICS_FADE_OVERLAP', 'Fade-in and fade-out cannot overlap.')
        self._start, self._end = start, end
        self._fade_in, self._fade_out = fade_in, fade_out

    def sample(self, output_frame):
        """Return exact (opacity, source-local seconds) inside [start, end)."""
        require(isinstance(output_frame, (int, Fraction)) and not isinstance(output_frame, bool),
                'CINEMATICS_FADE_FRAME', 'Frame position must be an exact integer or Fraction.')
        position = Fraction(output_frame)
        require(self._start <= position < self._end,
                'CINEMATICS_FADE_FRAME', 'Frame lies outside the half-open shot interval.')
        if self._fade_in and position < self._start + self._fade_in:
            opacity = (position - self._start) / self._fade_in
        elif self._fade_out and position >= self._end - self._fade_out:
            opacity = (self._end - position) / self._fade_out
        else:
            opacity = Fraction(1)
        return opacity, (position - self._start) / self._rate
