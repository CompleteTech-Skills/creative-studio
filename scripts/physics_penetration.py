"""Read-only sampled-geometry penetration diagnostics for completed solver states.

This check measures admitted centered sphere/box proxies at exact solver steps.
It does not verify a cache, execute a solver, or publish results.
"""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math

from physics_rigid import overlap
from physics_timing import clock, rational


MAX_BODIES = 128
MAX_STEPS = 100_000
MAX_PAIR_STEPS = 1_000_000
DEFAULT_PENETRATION_TOLERANCE = 1e-4


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _finite_vector(value, size):
    return (type(value) is list and len(value) == size and
            all(type(x) in (int, float) and math.isfinite(x) for x in value))


def _invalid(message):
    raise ValueError(message)


def inspect(world, solver_states, penetration_tolerance=DEFAULT_PENETRATION_TOLERANCE):
    """Inspect solver samples and report the first sampled excessive overlap.

    `world` is the exact rigid world used for the solve and `solver_states` is
    its `hatch-physics-solver-states` document. A penetration greater than the
    explicit tolerance fails; contact at the threshold remains clean.
    """
    if (type(penetration_tolerance) not in (int, float) or
            not math.isfinite(penetration_tolerance) or penetration_tolerance < 0):
        _invalid('Penetration tolerance must be finite and nonnegative.')
    if type(world) is not dict or type(solver_states) is not dict:
        _invalid('World and solver states must be objects.')
    bodies = world.get('bodies')
    if type(bodies) is not list or not 1 <= len(bodies) <= MAX_BODIES:
        _invalid('World body count is outside the diagnostic bound.')
    if hashlib.sha256(_canonical(world)).hexdigest() != solver_states.get('world_sha256'):
        _invalid('Solver states do not match the world hash.')
    try:
        schedule = clock(world)
        step = Fraction(schedule['effective_solver_step']['numerator'],
                        schedule['effective_solver_step']['denominator'])
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError('World has no valid exact physics_timing clock.') from exc
    if (set(solver_states) != {'schema_version', 'kind', 'world_sha256', 'effective_step', 'samples'} or
            solver_states['schema_version'] != 1 or
            solver_states['kind'] != 'hatch-physics-solver-states' or
            solver_states['effective_step'] != schedule['effective_solver_step']):
        _invalid('Solver-state identity or exact effective step is invalid.')
    samples = solver_states['samples']
    if type(samples) is not list or len(samples) != schedule['solver_steps'] + 1 or len(samples) > MAX_STEPS:
        _invalid('Solver-state sample count exceeds or differs from the complete clock.')
    identifiers = []
    for body in bodies:
        if (type(body) is not dict or type(body.get('id')) is not str or not body['id'] or
                body.get('category') != 'rigid-body' or body.get('mode') not in ('static', 'dynamic', 'kinematic') or
                body.get('parent') is not None):
            _invalid('World body identity or rigid profile is malformed.')
        transform = body.get('transform')
        if (type(transform) is not dict or set(transform) != {'translation', 'rotation'} or
                not _finite_vector(transform['translation'], 3) or not _finite_vector(transform['rotation'], 4) or
                abs(math.sqrt(sum(x*x for x in transform['rotation'])) - 1) > 1e-4):
            _invalid('World body transform is invalid.')
        identifiers.append(body['id'])
        colliders = body.get('colliders')
        if type(colliders) is not list or len(colliders) != 1 or type(colliders[0]) is not dict:
            _invalid('Only one centered collider with default filtering is supported.')
        collider = colliders[0]
        if (set(collider) != {'shape', 'sensor', 'group', 'mask', 'transform'} or
                collider['sensor'] is not False or collider['group'] != 1 or collider['mask'] != 2**32-1 or
                collider['transform'] != dict(translation=[0, 0, 0], rotation=[0, 0, 0, 1])):
            _invalid('Only centered nonsensor colliders with the adapter default filter are supported.')
        shape = collider['shape']
        if type(shape) is not dict or shape.get('type') not in ('box', 'sphere'):
            _invalid('Only centered boxes and spheres are supported.')
        if shape['type'] == 'box':
            if (set(shape) != {'type', 'size'} or not _finite_vector(shape.get('size'), 3) or
                    min(shape['size']) < .001 or max(shape['size']) > 1000):
                _invalid('Box dimensions are invalid.')
        elif (set(shape) != {'type', 'radius'} or type(shape.get('radius')) not in (int, float) or
              not math.isfinite(shape['radius']) or not .001 <= shape['radius'] <= 1000):
            _invalid('Sphere radius is invalid.')
    if len(set(identifiers)) != len(identifiers):
        _invalid('World body identities are not unique.')
    pairs = len(bodies) * (len(bodies) - 1) // 2
    if pairs * len(samples) > MAX_PAIR_STEPS:
        _invalid('Pair-step work exceeds the diagnostic bound.')

    validated = []
    for index, sample in enumerate(samples):
        if type(sample) is not dict or set(sample) != {'step', 'bodies'} or type(sample['step']) is not int or sample['step'] != index:
            _invalid('Solver samples are missing, reordered, or malformed.')
        poses = sample['bodies']
        if type(poses) is not list or len(poses) != len(bodies):
            _invalid('Solver sample body count differs from the world.')
        current = []
        for identifier, pose in zip(identifiers, poses):
            if (type(pose) is not dict or set(pose) != {'id', 'translation', 'rotation'} or
                    pose['id'] != identifier or not _finite_vector(pose['translation'], 3) or
                    not _finite_vector(pose['rotation'], 4)):
                _invalid('Solver sample body identity or transform is invalid.')
            norm = math.sqrt(sum(x*x for x in pose['rotation']))
            if abs(norm - 1) > 1e-4:
                _invalid('Solver sample rotation is not a finite unit quaternion.')
            current.append(pose)
        validated.append(current)

    for index, current in enumerate(validated):
        for i in range(len(bodies)):
            for j in range(i + 1, len(bodies)):
                first = deepcopy(bodies[i]); first['transform'] = current[i]
                second = deepcopy(bodies[j]); second['transform'] = current[j]
                depth = overlap(first, second)
                if depth > penetration_tolerance:
                    return dict(kind='sampled-geometry-penetration', status='penetration',
                        world_sha256=solver_states['world_sha256'], pair=[identifiers[i], identifiers[j]],
                        body_ids=[identifiers[i], identifiers[j]], depth=depth, measured_depth=depth,
                        first_failing_step=index,
                        last_valid_time=(rational((index-1)*step) if index else None),
                        failing_time=rational(index*step),
                        penetration_tolerance=penetration_tolerance,
                        remediation='Review the contact setup and solver step size; this sampled proxy check does not establish continuous solver behavior.',
                        label='sampled geometry only')
    return dict(kind='sampled-geometry-penetration', status='clear',
        world_sha256=solver_states['world_sha256'], pair=None, body_ids=[], depth=0.0, measured_depth=0.0,
        first_failing_step=None, last_valid_time=rational((len(samples)-1)*step),
        penetration_tolerance=penetration_tolerance,
        label='sampled geometry only')
