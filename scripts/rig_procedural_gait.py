"""Sample foot targets and bake them into native rig animation clips.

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
        return (cycle - phases[leg] + duty) * stride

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


def bake_gait_clip(rig, gait, leg_chains, *, identifier, root_path, fps=24,
                   max_residual=0.002):
    """Solve sampled targets and return a validated native ``AnimationClip``.

    ``leg_chains`` explicitly maps every sampled anatomical leg label to an
    existing IK chain id on ``rig``. ``root_path`` is a callable returning the
    world-space XYZ root translation for a sample time. Times in the sampled
    gait are shifted so the first key is zero; contact intervals are shifted by
    the same amount. Unreachable stance plants raise ``ValueError`` naming the
    leg, sample time, residual, and chain.
    """
    import numpy as np
    from rig_animation import clip_from_poses
    from rig_ik import solve_ik
    from rig_skeleton import neutral_pose

    if not isinstance(gait, dict) or not isinstance(leg_chains, dict):
        raise ValueError('gait and leg chain bindings must be mappings')
    samples = gait.get('samples')
    if not isinstance(samples, list) or len(samples) < 2:
        raise ValueError('gait must contain at least two samples')
    if not callable(root_path):
        raise ValueError('root_path must be a callable returning world XYZ')
    tolerance = _finite(max_residual, 'maximum IK residual')
    rate = _finite(fps, 'frame rate')
    if tolerance < 0 or rate <= 0:
        raise ValueError('maximum IK residual must be nonnegative and frame rate positive')

    times = [_finite(sample.get('time'), 'sample time') for sample in samples]
    if times[0] < 0 or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('gait sample times must be nonnegative and strictly increasing')
    origin = times[0]
    duration = times[-1] - origin
    if duration <= 0:
        raise ValueError('gait duration must be positive')

    legs = set(samples[0].get('targets', {}))
    if not legs or any(set(sample.get('targets', {})) != legs for sample in samples):
        raise ValueError('every gait sample must contain the same nonempty target leg set')
    if set(leg_chains) != legs:
        missing, extra = sorted(legs - set(leg_chains)), sorted(set(leg_chains) - legs)
        details = []
        if missing:
            details.append('missing bindings for legs ' + ', '.join(missing))
        if extra:
            details.append('bindings for unsampled legs ' + ', '.join(extra))
        raise ValueError('; '.join(details))

    chain_table = {chain['id']: chain for chain in
                   rig.manifest.get('controllers', {}).get('ik', [])}
    bound_chains = {}
    for leg, chain_id in leg_chains.items():
        if chain_id not in chain_table:
            raise ValueError(f'leg {leg} at time {times[0]:g}s is bound to missing '
                             f'IK chain {chain_id!r}')
        bound_chains[leg] = chain_table[chain_id]

    poses = []
    root_bone = rig.skeleton['root']
    for sample, absolute_time in zip(samples, times):
        pose = neutral_pose(rig.skeleton, f'{identifier}-{absolute_time:g}')
        root = np.asarray(root_path(absolute_time), dtype=float)
        if root.shape != (3,) or not np.all(np.isfinite(root)):
            raise ValueError(f'root path at time {absolute_time:g} must return finite XYZ')
        pose['bones'].setdefault(root_bone, {})['translation'] = root.tolist()
        for leg in sorted(legs):
            planted = bool(sample.get('stance', {}).get(leg, False))
            try:
                target = np.asarray([_finite(value, f'{leg} target')
                                     for value in sample['targets'][leg]], dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f'{leg} target must contain finite XYZ') from exc
            if target.shape != (3,):
                raise ValueError(f'{leg} target must contain finite XYZ')
            try:
                result = solve_ik(rig.skeleton, pose, bound_chains[leg], target,
                                  constraints=rig.manifest.get('controllers', {}).get('constraints', []))
            except ValueError as exc:
                if planted:
                    raise ValueError(f'failed plant solve for leg {leg} at time '
                                     f'{absolute_time:g}s (chain {bound_chains[leg]["id"]}): '
                                     f'{exc}') from exc
                raise
            if planted and (not result.reachable or not result.converged or
                            result.residual_m > tolerance):
                raise ValueError(f'unreachable plant for leg {leg} at time {absolute_time:g}s '
                                 f'(chain {bound_chains[leg]["id"]}, residual '
                                 f'{result.residual_m:.6g} m)')
            pose = result.pose
        poses.append(pose)

    contacts = []
    for index, contact in enumerate(gait.get('contacts', [])):
        leg = contact.get('leg')
        if leg not in bound_chains:
            raise ValueError(f'contact {index} references unbound leg {leg!r}')
        start = max(0., _finite(contact['start'], 'contact start') - origin)
        end = min(duration, _finite(contact['end'], 'contact end') - origin)
        if start >= end:
            continue
        try:
            target = [_finite(value, f'{leg} contact target') for value in contact['target']]
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{leg} contact target must contain finite XYZ') from exc
        if len(target) != 3:
            raise ValueError(f'{leg} contact target must contain finite XYZ')
        contacts.append(dict(schema_version=1, id=f'{identifier}:{leg}:{index}',
                             chain=bound_chains[leg]['id'], start=start, end=end,
                             target=list(target), kind='foot'))

    relative_times = [time - origin for time in times]
    return clip_from_poses(rig, identifier, relative_times, poses, fps=rate,
                           loop=False, contacts=contacts, root_motion='embedded')
