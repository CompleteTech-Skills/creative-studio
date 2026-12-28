"""Compute in-memory foliage wind channels and periodic vertex displacements.

Coordinates are XYZ meters with Z up. The lowest trunk vertex is the base and
height is measured up to the highest supplied vertex. Branch IDs are nonempty
strings; parents maps each ID to another ID or None (the trunk). Leaf and
branch vertices reference their owning branch. Trunk vertices use None.

sample_wind returns (channels, samples): per-vertex tuples of trunk bend,
branch phase, leaf flutter and height, followed by time-major XYZ displacement
vectors in meters. Channels are data only, not serialized glTF COLOR_0.
"""
from fractions import Fraction
import hashlib
import math

MAX_SAMPLES = 7200
MAX_VERTEX_SAMPLES = 250_000


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f'{name} must be a finite number') from None
    if not math.isfinite(result):
        raise ValueError(f'{name} must be a finite number')
    return result


def _phase(identity):
    return int.from_bytes(hashlib.sha256(identity.encode('utf-8')).digest()[:8], 'big') / 2**64


def sample_wind(vertices, kinds, branch_ids, parents, times, period, amplitude=0.1):
    """Sample a harmonic loop at arbitrary times; reject invalid or costly input."""
    if not all(isinstance(x, (list, tuple)) for x in (vertices, kinds, branch_ids, times)):
        raise ValueError('vertices, kinds, branch_ids and times must be arrays')
    n = len(vertices)
    if not n or len(kinds) != n or len(branch_ids) != n:
        raise ValueError('vertex arrays must have equal nonzero lengths')
    if not times or len(times) > MAX_SAMPLES or n * len(times) > MAX_VERTEX_SAMPLES:
        raise ValueError('sample budget exceeded or no samples requested')
    _number(period, 'period')
    amplitude = _number(amplitude, 'amplitude')
    if period <= 0 or not 0 <= amplitude <= 1e9:
        raise ValueError('period must be positive and amplitude between 0 and 1e9')
    for time in times:
        _number(time, 'time')
    period_num, period_den = period.as_integer_ratio()
    if not isinstance(parents, dict) or len(parents) > MAX_VERTEX_SAMPLES:
        raise ValueError('parents must be a bounded mapping')
    for branch, parent in parents.items():
        if (not isinstance(branch, str) or not branch or len(branch) > 128
                or any(0xD800 <= ord(c) <= 0xDFFF for c in branch) or (parent is not None and
                (not isinstance(parent, str) or parent not in parents))):
            raise ValueError('invalid branch hierarchy reference')
    done = set()
    for branch in parents:
        path = set()
        current = branch
        while current is not None and current not in done:
            if current in path:
                raise ValueError('cyclic branch hierarchy')
            path.add(current)
            current = parents[current]
        done.update(path)
    elevations = []
    for vertex, kind, branch in zip(vertices, kinds, branch_ids):
        if not isinstance(vertex, (list, tuple)) or len(vertex) != 3:
            raise ValueError('each vertex must have three coordinates')
        for coordinate in vertex:
            _number(coordinate, 'coordinate')
        # Keep integer and float elevations exact until after base subtraction.
        elevations.append(Fraction(vertex[2]))
        if kind not in ('trunk', 'branch', 'leaf'):
            raise ValueError('unknown vertex kind')
        if kind == 'trunk':
            if branch is not None:
                raise ValueError('trunk vertices cannot reference a branch')
        elif not isinstance(branch, str) or branch not in parents:
            raise ValueError('branch and leaf vertices require a valid branch')
    trunk_z = [z for z, kind in zip(elevations, kinds) if kind == 'trunk']
    if not trunk_z:
        raise ValueError('at least one trunk vertex is required')
    base = min(trunk_z)
    top = max(elevations)
    span = top - base
    try:
        finite_span = math.isfinite(span)
    except OverflowError:
        finite_span = False
    if not finite_span or span <= 0 or min(elevations) < base:
        raise ValueError('vertices must be at or above the base with positive height')
    phases = {key: _phase(key) for key in parents}
    channels = []
    for z, kind, branch in zip(elevations, kinds, branch_ids):
        height = float((z - base) / span)
        channels.append((height * height, phases[branch] if branch is not None else 0.0,
                         1.0 if kind == 'leaf' else 0.0, height))
    samples = []
    for time in times:
        # Reduce exact ratios before rounding the normalized phase to a float.
        time_num, time_den = time.as_integer_ratio()
        phase_num = (time_num * period_den) % (period_num * time_den)
        angle = math.tau * (phase_num / (period_num * time_den))
        frame = []
        for bend, phase, flutter, height in channels:
            sway = amplitude * bend * (math.sin(angle) + 0.3 * math.sin(2 * angle + math.tau * phase))
            flicker = amplitude * 0.15 * height * flutter * math.sin(3 * angle + math.tau * phase)
            frame.append((sway, flicker, 0.0))
        samples.append(frame)
    return channels, samples
