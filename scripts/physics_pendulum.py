"""Bounded numerical ideal pendulum using the PhysicsJoint hinge contract.

This scalar model has one static pivot, one point-mass bob and a massless arm.
It is not a general rigid-body solver.
"""
from copy import deepcopy
from fractions import Fraction
import math
from collections.abc import Mapping, Sequence

from physics_timing import clock

MAX_DURATION = Fraction(3600)
MAX_STEPS = 500_000
MAX_SAMPLES = 100_000
_TOL = 1e-9


def _vector(value, name):
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        raise ValueError(f'invalid {name}')
    try:
        result = tuple(float(component) for component in value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'invalid {name}') from exc
    if not all(math.isfinite(component) and abs(component) <= 1e9 for component in result):
        raise ValueError(f'invalid {name}')
    return result


def _quat(value, name):
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 4:
        raise ValueError(f'invalid {name}')
    try:
        q = tuple(float(component) for component in value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'invalid {name}') from exc
    norm = math.hypot(*q)
    if not math.isfinite(norm) or abs(norm - 1.0) > 1e-6:
        raise ValueError(f'invalid {name}')
    return tuple(component / norm for component in q)


def _rotate(q, vector):
    x, y, z, w = q
    vx, vy, vz = vector
    uv = (y*vz-z*vy, z*vx-x*vz, x*vy-y*vx)
    uuv = (y*uv[2]-z*uv[1], z*uv[0]-x*uv[2], x*uv[1]-y*uv[0])
    return tuple(vector[i] + 2*(w*uv[i] + uuv[i]) for i in range(3))


def _multiply(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw*bx+ax*bw+ay*bz-az*by,
            aw*by-ax*bz+ay*bw+az*bx,
            aw*bz+ax*by-ay*bx+az*bw,
            aw*bw-ax*bx-ay*by-az*bz)


def _axis_rotation(axis, angle):
    sine = math.sin(angle / 2)
    return (axis[0]*sine, axis[1]*sine, axis[2]*sine, math.cos(angle / 2))


def _world_anchor(body, local):
    position = _vector(body['transform']['translation'], 'body translation')
    rotation = _quat(body['transform']['rotation'], 'body rotation')
    point = _rotate(rotation, _vector(local['translation'], 'joint anchor'))
    return tuple(position[i] + point[i] for i in range(3))


def _fraction(value, name):
    if isinstance(value, bool):
        raise ValueError(f'invalid {name}')
    try:
        result = value if isinstance(value, Fraction) else Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f'invalid {name}') from exc
    if result <= 0 or result > MAX_DURATION:
        raise ValueError(f'invalid {name}')
    return result


def _rational(value):
    value = Fraction(value)
    return {'numerator': value.numerator, 'denominator': value.denominator}


def _unit(vector, name):
    length = math.hypot(*vector)
    if not math.isfinite(length) or length <= 1e-12:
        raise ValueError(f'invalid {name}')
    return tuple(component / length for component in vector)


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _add(a, b):
    return tuple(x+y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _scale(a, amount):
    return tuple(component*amount for component in a)


def _record_body(body, translation, rotation, linear_velocity):
    return {'id': body['id'], 'translation': list(translation),
            'rotation': list(rotation), 'linear_velocity': list(linear_velocity)}


def simulate_pendulum(*, bodies, joints, gravity, fixed_step, output_rate, duration):
    """Simulate one ideal pendulum and return rationally sampled world poses.

    ``PhysicsJoint.axis`` is expressed in body_a (the static pivot)'s local
    coordinates. Body-local anchors must initially coincide in world space.
    The bob's center of mass is a point mass at the end of a massless arm.
    Semi-implicit Euler runs at ``fixed_step``; ``physics_timing.clock`` maps
    output frames onto completed states without changing that solver schedule.
    """
    step = _fraction(fixed_step, 'fixed_step')
    rate = _fraction(output_rate, 'output_rate')
    duration = _fraction(duration, 'duration')
    if (not isinstance(bodies, Sequence) or len(bodies) != 2
            or not isinstance(joints, Sequence) or len(joints) != 1):
        raise ValueError('one pivot, one bob and one hinge are required')
    if any(not isinstance(body, Mapping) for body in bodies) or not isinstance(joints[0], Mapping):
        raise ValueError('invalid assembly records')
    pivot, bob = bodies
    joint = joints[0]
    if (pivot.get('id') == bob.get('id') or pivot.get('mode') != 'static'
            or bob.get('mode') != 'dynamic' or pivot.get('authority') != 'static'
            or bob.get('authority') != 'physics'):
        raise ValueError('assembly requires a static pivot and dynamic bob')
    if joint.get('type') != 'hinge' or (joint.get('body_a'), joint.get('body_b')) != (pivot.get('id'), bob.get('id')):
        raise ValueError('hinge body IDs do not match the assembly')
    if pivot.get('colliders') or bob.get('colliders'):
        raise ValueError('collisions are unsupported by the ideal pendulum')
    if joint.get('collide_connected') is not False:
        raise ValueError('connected-body collisions are unsupported')
    if joint.get('motor_velocity') != 0 or joint.get('motor_max_force') != 0:
        raise ValueError('hinge drives are unsupported')
    if 'break_force' in joint:
        raise ValueError('hinge break settings are unsupported')
    if joint.get('stiffness') != 0 or joint.get('damping') != 0:
        raise ValueError('hinge stiffness and damping are unsupported')
    limits = joint.get('limits')
    try:
        full_limits = (isinstance(limits, Sequence) and not isinstance(limits, (str, bytes))
                       and len(limits) == 2
                       and math.isclose(float(limits[0]), -math.pi, abs_tol=1e-9)
                       and math.isclose(float(limits[1]), math.pi, abs_tol=1e-9))
    except (TypeError, ValueError, OverflowError):
        full_limits = False
    if not full_limits:
        raise ValueError('hinge limits are unsupported')

    pivot_position = _vector(pivot['transform']['translation'], 'pivot translation')
    pivot_rotation = _quat(pivot['transform']['rotation'], 'pivot rotation')
    bob_position = _vector(bob['transform']['translation'], 'bob translation')
    bob_rotation = _quat(bob['transform']['rotation'], 'bob rotation')
    anchor_a, anchor_b = joint.get('anchor_a'), joint.get('anchor_b')
    if not isinstance(anchor_a, Mapping) or not isinstance(anchor_b, Mapping):
        raise ValueError('invalid body-local anchors')
    for anchor in (anchor_a, anchor_b):
        _vector(anchor.get('translation'), 'joint anchor')
        _quat(anchor.get('rotation'), 'joint anchor rotation')
    pivot_hinge = _world_anchor(pivot, anchor_a)
    bob_hinge = _world_anchor(bob, anchor_b)
    if math.dist(pivot_hinge, bob_hinge) > _TOL * max(1.0, math.dist(pivot_hinge, pivot_position)):
        raise ValueError('body-local hinge anchors do not coincide initially')

    axis_input = _vector(joint.get('axis'), 'hinge axis')
    if abs(math.hypot(*axis_input) - 1.0) > 1e-5:
        raise ValueError('hinge axis must be a normalized unambiguous direction')
    axis_local = _unit(axis_input, 'hinge axis')
    axis = _unit(_rotate(pivot_rotation, axis_local), 'world hinge axis')
    mass_record = bob.get('mass')
    if not isinstance(mass_record, Mapping):
        raise ValueError('dynamic bob mass is required')
    mass = mass_record.get('kilograms')
    if isinstance(mass, bool) or not isinstance(mass, (int, float)) or not math.isfinite(mass) or mass <= 0:
        raise ValueError('dynamic bob mass must be positive')
    center_local = _vector(mass_record.get('center_of_mass', (0, 0, 0)), 'center of mass')
    center = _add(bob_position, _rotate(bob_rotation, center_local))
    arm = _sub(center, pivot_hinge)
    length = math.hypot(*arm)
    if not math.isfinite(length) or length <= 1e-9:
        raise ValueError('pendulum arm length must be positive')
    if abs(_dot(arm, axis)) > 1e-8 * length:
        raise ValueError('hinge axis and arm define an ambiguous plane')
    gravity_vector = _vector(gravity, 'world gravity')
    gravity_plane = _sub(gravity_vector, _scale(axis, _dot(gravity_vector, axis)))
    gravity_plane_magnitude = math.hypot(*gravity_plane)
    if gravity_plane_magnitude <= 1e-12:
        raise ValueError('gravity has no component in the hinge plane')
    down = _scale(gravity_plane, 1 / gravity_plane_magnitude)
    arm_unit = _scale(arm, 1 / length)
    initial_angle = math.atan2(_dot(axis, _cross(down, arm_unit)), _dot(down, arm_unit))

    linear_initial = _vector(bob.get('linear_velocity', (0, 0, 0)), 'bob linear velocity')
    if math.hypot(*linear_initial) > 1e-12:
        raise ValueError('initial linear velocity is unsupported')
    angular_initial = _vector(bob.get('angular_velocity', (0, 0, 0)), 'bob angular velocity')
    if math.dist(angular_initial, _scale(axis, _dot(angular_initial, axis))) > 1e-10:
        raise ValueError('initial angular velocity must follow the hinge axis')
    omega = _dot(angular_initial, axis)
    if (math.hypot(*_vector(pivot.get('linear_velocity', (0, 0, 0)), 'pivot linear velocity')) > 1e-12
            or math.hypot(*_vector(pivot.get('angular_velocity', (0, 0, 0)), 'pivot angular velocity')) > 1e-12):
        raise ValueError('static pivot velocity must be zero')

    output_count = (duration * rate).numerator // (duration * rate).denominator + 1
    ratio = duration / step
    step_count = ratio.numerator // ratio.denominator + bool(ratio % 1)
    if output_count > MAX_SAMPLES or step_count > MAX_STEPS:
        raise ValueError('pendulum work limit exceeded')
    timing_world = {'fps': _rational(rate), 'frame_range': {'start': 0, 'end': output_count},
                    'solver': {'backend': 'pendulum-native', 'fixed_step': _rational(step), 'substeps': 1}}
    timing = clock(timing_world)
    times = [Fraction(item['time']['numerator'], item['time']['denominator'])
             for item in timing['sample_brackets']
             if Fraction(item['time']['numerator'], item['time']['denominator']) <= duration]
    integration_count = max(step_count, max((math.ceil(time / step) for time in times), default=0))

    angles, omegas = [initial_angle], [omega]
    angle, current_omega = initial_angle, omega
    for _ in range(integration_count):
        arm_now = _rotate(_axis_rotation(axis, angle - initial_angle), arm)
        angular_acceleration = _dot(axis, _cross(arm_now, gravity_vector)) / (length * length)
        current_omega += angular_acceleration * float(step)
        angle += current_omega * float(step)
        angles.append(angle)
        omegas.append(current_omega)

    def pose(theta, angular_velocity):
        delta = theta - initial_angle
        turn = _axis_rotation(axis, delta)
        orientation = _multiply(turn, bob_rotation)
        center_position = _add(pivot_hinge, _rotate(turn, arm))
        translation = _sub(center_position, _rotate(orientation, center_local))
        linear_velocity = _cross(_scale(axis, angular_velocity), _sub(center_position, pivot_hinge))
        return translation, orientation, linear_velocity

    samples = []
    for bracket in timing['sample_brackets']:
        timestamp = Fraction(bracket['time']['numerator'], bracket['time']['denominator'])
        if timestamp > duration:
            continue
        lower, upper = bracket['lower'], bracket['upper']
        alpha = Fraction(bracket['alpha']['numerator'], bracket['alpha']['denominator'])
        theta = angles[lower] + (angles[upper] - angles[lower]) * float(alpha)
        sample_omega = omegas[lower] + (omegas[upper] - omegas[lower]) * float(alpha)
        bob_t, bob_q, bob_v = pose(theta, sample_omega)
        samples.append({'time': _rational(timestamp), 'bodies': [
            _record_body(pivot, pivot_position, pivot_rotation, (0., 0., 0.)),
            _record_body(bob, bob_t, bob_q, bob_v),
        ]})

    physical = [{'id': body['id'], 'mode': body['mode'], 'mass': deepcopy(body.get('mass'))}
                for body in (pivot, bob)]
    return {'body_ids': [pivot['id'], bob['id']], 'physical_parameters': physical,
            'gravity': list(gravity_vector), 'arm_length': length,
            'solver': {'integrator': 'semi-implicit-euler', 'fixed_step': _rational(step),
                       'output_rate': _rational(rate), 'duration': _rational(duration),
                       'steps': integration_count, 'sample_count': len(samples),
                       'clock': timing}, 'samples': samples}
