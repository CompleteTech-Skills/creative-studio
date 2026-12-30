"""Exact shot-local mappings to presentation and story time.

Times are rational seconds. Frame rates are frames per presentation second;
story rates are story seconds per presentation second.
"""
from dataclasses import dataclass
from fractions import Fraction


def _fraction(value, name):
    if isinstance(value, bool) or isinstance(value, float):
        raise ValueError(f'{name} must be a finite rational number')
    try:
        if isinstance(value, dict):
            if set(value) != {'numerator', 'denominator'}:
                raise ValueError
            if any(isinstance(value[key], bool) or not isinstance(value[key], int)
                   for key in ('numerator', 'denominator')):
                raise ValueError
            return Fraction(value['numerator'], value['denominator'])
        if not isinstance(value, (int, Fraction, str)):
            raise ValueError
        return Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f'{name} must be a finite rational number') from exc


def _identifier(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a non-empty string')
    return value


@dataclass(frozen=True)
class Segment:
    shot_id: str
    presentation_start: Fraction
    frame_count: int
    frame_rate: Fraction
    story_start: Fraction
    story_rate: Fraction = Fraction(1)

    def __post_init__(self):
        _identifier(self.shot_id, 'shot_id')
        if isinstance(self.frame_count, bool) or not isinstance(self.frame_count, int) or self.frame_count <= 0:
            raise ValueError('frame_count must be a positive integer')
        object.__setattr__(self, 'presentation_start', _fraction(self.presentation_start, 'presentation_start'))
        rate = _fraction(self.frame_rate, 'frame_rate')
        if rate <= 0:
            raise ValueError('frame_rate must be positive')
        object.__setattr__(self, 'frame_rate', rate)
        object.__setattr__(self, 'story_start', _fraction(self.story_start, 'story_start'))
        object.__setattr__(self, 'story_rate', _fraction(self.story_rate, 'story_rate'))

    @property
    def presentation_end(self):
        return self.presentation_start + Fraction(self.frame_count, 1) / self.frame_rate


def _record(world_id, timeline_id, branch_id, segment, tick, boundary):
    presentation = segment.presentation_start + Fraction(tick, 1) / segment.frame_rate
    story = segment.story_start + (presentation - segment.presentation_start) * segment.story_rate
    return {
        'world_id': world_id, 'timeline_id': timeline_id, 'branch_id': branch_id,
        'shot_id': segment.shot_id, 'local_tick': tick,
        'presentation_time': {'numerator': presentation.numerator, 'denominator': presentation.denominator},
        'story_time': {'numerator': story.numerator, 'denominator': story.denominator},
        'boundary': boundary,
    }


class TimelineMap:
    """Stateless mapping for one world, timeline and branch identity."""
    def __init__(self, world_id, timeline_id, branch_id, segments):
        self.world_id = _identifier(world_id, 'world_id')
        self.timeline_id = _identifier(timeline_id, 'timeline_id')
        self.branch_id = _identifier(branch_id, 'branch_id')
        values = tuple(segments)
        if any(not isinstance(item, Segment) for item in values):
            raise ValueError('segments must contain Segment values')
        self.segments = tuple(sorted(values, key=lambda item: item.presentation_start))
        if not self.segments:
            raise ValueError('at least one segment is required')
        seen = set()
        previous_end = None
        for segment in self.segments:
            if segment.shot_id in seen:
                raise ValueError('shot_id values must be unique')
            seen.add(segment.shot_id)
            if previous_end is not None and segment.presentation_start < previous_end:
                raise ValueError('presentation intervals must not overlap')
            previous_end = segment.presentation_end

    def _cut(self, presentation, boundary):
        starts = [s for s in self.segments if s.presentation_start == presentation]
        ends = [s for s in self.segments if s.presentation_end == presentation]
        if boundary == 'before':
            if ends and starts:
                segment = ends[-1]
                return segment, segment.frame_count, 'before'
            raise ValueError('before is only valid at an ambiguous cut')
        if boundary == 'after':
            if starts and ends:
                return starts[0], 0, 'after'
            raise ValueError('after is only valid at an ambiguous cut')
        if boundary == 'terminal':
            final = self.segments[-1]
            if presentation == final.presentation_end:
                return final, final.frame_count, 'terminal'
            raise ValueError('terminal is only valid at the final endpoint')
        if starts and ends:
            raise ValueError('ambiguous cut requires boundary="before" or boundary="after"')
        if ends and ends[0] is self.segments[-1]:
            raise ValueError('final endpoint requires boundary="terminal"')
        return None

    def resolve(self, presentation_time, *, boundary=None):
        presentation = _fraction(presentation_time, 'presentation_time')
        if boundary not in (None, 'before', 'after', 'terminal'):
            raise ValueError('boundary must be before, after or terminal')
        selected = self._cut(presentation, boundary)
        if selected is not None:
            segment, tick, kind = selected
            return _record(self.world_id, self.timeline_id, self.branch_id, segment, tick, kind)
        if boundary is not None:
            raise ValueError('explicit boundary does not identify a cut')
        for segment in self.segments:
            if segment.presentation_start <= presentation < segment.presentation_end:
                ticks = (presentation - segment.presentation_start) * segment.frame_rate
                if ticks.denominator != 1:
                    raise ValueError('presentation time must land on a frame boundary')
                tick = ticks.numerator
                return _record(self.world_id, self.timeline_id, self.branch_id, segment, tick, 'after')
        raise ValueError('presentation time is outside covered intervals or in a gap')

    def resolve_shot(self, shot_id, tick):
        if isinstance(tick, bool) or not isinstance(tick, int):
            raise ValueError('local tick must be an integer')
        segment = next((item for item in self.segments if item.shot_id == shot_id), None)
        if segment is None:
            raise ValueError('unknown shot_id')
        if not 0 <= tick <= segment.frame_count:
            raise ValueError('local tick is outside the shot boundaries')
        kind = 'terminal' if tick == segment.frame_count else 'after'
        return _record(self.world_id, self.timeline_id, self.branch_id, segment, tick, kind)
