"""Sample world-space foot targets; this does not solve IK or bake animation.

Coordinates are metres, +Y up, and time is in seconds.  The path callable
returns world (x, z) for any time needed, including touchdown times before or
beyond the sample range. Leg offsets are fixed world XZ offsets from the root;
turning them with the heading is the caller's responsibility. Presets use the
explicit anatomical labels below. Contacts are clipped to the sampled time
range and are half-open [start, end).
"""
import math


# Phase is (time / stride_duration + offset) modulo one. Stance begins at 0.
_PHASES = {
    'walk': {'FL': 0., 'HR': .25, 'FR': .5, 'HL': .75},
    'trot': {'FL': 0., 'HR': 0., 'FR': .5, 'HL': .5},
    'tripod': {'FL': 0., 'MR': 0., 'HL': 0.,
               'FR': .5, 'ML': .5, 'HR': .5},
}


def _finite(value, label):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{label} must be finite') from exc
    if not math.isfinite(value):
        raise ValueError(f'{label} must be finite')
    return value


def _pair(value, label):
    try:
        x, z = value
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{label} must contain x and z') from exc
    return _finite(x, label), _finite(z, label)


def sample_gait(*, path, legs, pattern, times, stride_duration, duty_factor,
                swing_height, ground_height=None):
    """Return samples and clipped stance contacts for a quadruped or hexapod.

    `legs` maps FL/FR/HL/HR (and ML/MR for tripod) to XZ offsets.
    Swing follows a cycloidal horizontal progression and raised cosine arc;
    terrain under the current swing target is a floor. Terrain must be a
    deterministic heightfield callable; this floor cannot anticipate obstacles
    between samples. The caller must provide a path covering adjacent touchdowns.
    """
    if pattern not in _PHASES or not isinstance(legs, dict) or set(legs) != set(_PHASES[pattern]):
        raise ValueError('pattern requires its complete anatomical leg set')
    if not callable(path) or (ground_height is not None and not callable(ground_height)):
        raise ValueError('path and ground height must be callable')
    stride = _finite(stride_duration, 'stride duration')
    duty = _finite(duty_factor, 'duty factor')
    height = _finite(swing_height, 'swing height')
    if stride <= 0 or not 0 < duty < 1 or height < 0:
        raise ValueError('invalid gait timing or swing height')
    try:
        times = [_finite(t, 'sample time') for t in times]
    except TypeError as exc:
        raise ValueError('times must be iterable') from exc
    if not times or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('sample times must be nonempty and strictly increasing')
    offsets = {leg: _pair(legs[leg], 'leg offset') for leg in _PHASES[pattern]}
    phases = _PHASES[pattern]
    ground = ground_height if ground_height is not None else lambda x, z: 0.

    def touchdown(leg, cycle):
        return (cycle - phases[leg]) * stride

    def release(leg, cycle):
        return touchdown(leg, cycle) + duty * stride

    def cycle_at(leg, time):
        cycle = math.floor(time / stride + phases[leg])
        while time < touchdown(leg, cycle):
            cycle -= 1
        while time >= touchdown(leg, cycle + 1):
            cycle += 1
        return cycle

    def anchor(leg, cycle):
        time = touchdown(leg, cycle)
        x, z = _pair(path(time), 'path result')
        dx, dz = offsets[leg]
        x, z = x + dx, z + dz
        return (x, _finite(ground(x, z), 'ground height'), z)

    samples = []
    for time in times:
        targets, stance = {}, {}
        for leg in phases:
            cycle = cycle_at(leg, time)
            end_stance = release(leg, cycle)
            planted = time < end_stance
            start = anchor(leg, cycle)
            if planted:
                target = start
            else:
                end = anchor(leg, cycle + 1)
                u = (time - end_stance) / (touchdown(leg, cycle + 1) - end_stance)
                progress = u - math.sin(2 * math.pi * u) / (2 * math.pi)
                x = start[0] + (end[0] - start[0]) * progress
                z = start[2] + (end[2] - start[2]) * progress
                y = start[1] + (end[1] - start[1]) * progress
                y += height * (1 - math.cos(2 * math.pi * u)) / 2
                target = (x, max(y, _finite(ground(x, z), 'ground height')), z)
            targets[leg], stance[leg] = target, planted
        samples.append({'time': time, 'targets': targets, 'stance': stance})

    contacts = []
    first, last = times[0], times[-1]
    for leg in phases:
        first_cycle = cycle_at(leg, first)
        last_cycle = cycle_at(leg, last)
        for cycle in range(first_cycle, last_cycle + 1):
            start = touchdown(leg, cycle)
            end = release(leg, cycle)
            clipped_start, clipped_end = max(start, first), min(end, last)
            if clipped_start < clipped_end:
                contacts.append({'leg': leg, 'start': clipped_start,
                                 'end': clipped_end, 'target': anchor(leg, cycle)})
    contacts.sort(key=lambda contact: (contact['start'], contact['leg']))
    return {'samples': samples, 'contacts': contacts}
