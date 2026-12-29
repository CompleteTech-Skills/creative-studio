"""Exact two-shot cut/dissolve sample schedules; no image execution.

Shot start/end are global, half-open frame positions. Source ranges are pairs
of cinematic positions in each source's local clock: source-in maps to the
shot start and source-end is exclusive. The caller supplies those available
ranges; this module cannot establish that media actually exists.

A dissolve occupies [incoming.start, outgoing.end), with incoming weight
elapsed/overlap. At the exclusive end only the incoming shot contributes.
Sample positions are exact frame numbers (int or Fraction), and returned local
times are Fraction seconds at the common animation3d rate. Zero-weight entries
at the start of a dissolve are retained to describe both inputs explicitly.
"""
from fractions import Fraction

from animation3d_time import frame_position, rate
from cinematics3d_contracts import validate_document
from rig_errors import require


def _position(value):
    require(isinstance(value, dict) and set(value) == {'frame', 'ticks', 'ticks_per_frame'}
            and type(value['ticks_per_frame']) is int and value['ticks_per_frame'] == 1000000,
            'CINEMATICS_TRANSITION_TIME', 'Expected cinematic frame, ticks and one million ticks per frame.')
    return frame_position({'frame': value['frame'], 'subframe_ticks': value['ticks']})


class Schedule:
    """Validate two ordered shot documents and their explicit source ranges."""

    def __init__(self, outgoing, incoming, transition, source_ranges):
        shots = [validate_document(outgoing), validate_document(incoming)]
        require(all(s['kind'] == 'cinematics3d-shot' for s in shots),
                'CINEMATICS_TRANSITION_SHOT', 'Expected two cinematic shots.')
        require(shots[0]['id'] != shots[1]['id'], 'CINEMATICS_TRANSITION_SHOT', 'Shot IDs must differ.')
        rates = [rate(s['fps']) for s in shots]
        require(rates[0] == rates[1], 'CINEMATICS_TRANSITION_RATE', 'Shots must have the same frame rate.')
        starts = [_position(s['start']) for s in shots]
        ends = [_position(s['end']) for s in shots]
        require(starts[0] < starts[1] and starts[1] <= ends[0] < ends[1],
                'CINEMATICS_TRANSITION_INTERVAL', 'Shots must be ordered, adjacent or overlapping, and not nested.')
        require(isinstance(transition, dict) and set(transition) == {'type', 'duration'}
                and transition['type'] in ('cut', 'dissolve'),
                'CINEMATICS_TRANSITION', 'Expected a cut or linear dissolve and explicit duration.')
        duration = _position(transition['duration'])
        overlap = ends[0] - starts[1]
        require((transition['type'] == 'cut' and duration == overlap == 0)
                or (transition['type'] == 'dissolve' and duration == overlap and overlap > 0),
                'CINEMATICS_TRANSITION_INTERVAL', 'Transition duration must equal the shot overlap.')
        require(isinstance(source_ranges, (tuple, list)) and len(source_ranges) == 2,
                'CINEMATICS_TRANSITION_SOURCE', 'Provide two source ranges.')
        source_starts = []
        for index, pair in enumerate(source_ranges):
            require(isinstance(pair, (tuple, list)) and len(pair) == 2,
                    'CINEMATICS_TRANSITION_SOURCE', 'Each source range needs an in and exclusive end.')
            source_start, source_end = map(_position, pair)
            require(source_end > source_start and source_end - source_start >= ends[index] - starts[index],
                    'CINEMATICS_TRANSITION_SOURCE', 'Insufficient source frames or handles.')
            source_starts.append(source_start)
        self._ids = tuple(s['id'] for s in shots)
        self._starts, self._ends = tuple(starts), tuple(ends)
        self._source_starts, self._rate = tuple(source_starts), rates[0]
        self._overlap = overlap

    def sample(self, output_frame):
        """Return (shot ID, source-local seconds, exact weight) for a frame."""
        require(isinstance(output_frame, (int, Fraction)) and not isinstance(output_frame, bool),
                'CINEMATICS_TRANSITION_FRAME', 'Frame position must be an exact integer or Fraction.')
        position = Fraction(output_frame)
        require(self._starts[0] <= position < self._ends[1],
                'CINEMATICS_TRANSITION_FRAME', 'Frame lies outside the half-open output interval.')
        if position < self._starts[1]:
            weights = [(0, Fraction(1))]
        elif position >= self._ends[0]:
            weights = [(1, Fraction(1))]
        else:
            incoming = (position - self._starts[1]) / self._overlap
            weights = [(0, 1 - incoming), (1, incoming)]
        return [(self._ids[i], (self._source_starts[i] + position - self._starts[i]) / self._rate, weight)
                for i, weight in weights]
