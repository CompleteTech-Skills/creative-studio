"""Attach joint-side dynamics profiles to an in-memory MJCF ElementTree.

The profile's torque (Nm), velocity (rad/s), PD gains, damping, armature
and friction loss are joint-side quantities. Gear is motor radians per joint
radian. MJCF actuator length and velocity are gear times joint position and
velocity, and joint torque is gear times actuator force. Therefore actuator
force limits are joint torque / gear, and PD gains are joint gains / gear**2.
Position controls use geared radians, velocity controls geared rad/s, and
motor controls motor-side Nm. Passive joint properties are not geared again.
Emitted values must preserve joint-side quantities within 1e-12 relative error.
The same tolerance applies to joint bounds in radians used for position control.

Positive damping requires damper, and positive friction loss requires both
frictionloss and constraint. Disabling limit or constraint leaves position
controls unbounded. Otherwise bounds follow the joint's range. When autolimits
is disabled, a target joint with a range must specify limited as true or false.
Velocity controls are bounded by the profile's speed. Actuation and the default
actuator group 0 must be enabled. Bounded controls also require MJCF control
clamping to be enabled. MJCF position and motor
actuators do not impose a joint velocity ceiling: max_velocity_rad_s is only a
control bound in velocity mode. No simulation or model generation is done.

Joint defaults, main actuator defaults and indirect existing actuator
transmissions are rejected. Explicit keyframe controls are
also rejected because adding actuators changes their required length. Nonzero
joint springdamper settings are rejected because they can override damping.
The original tree is never modified, including on failure. MJCF include files
and replicate blocks containing target joints must be expanded first.
Active joint actuator force ranges must contain the profile's torque range.
With actuator gravity compensation enabled, an active joint force range must
match the profile torque in both directions to bound the combined force.
"""
import copy
import math
import xml.etree.ElementTree as ET
from decimal import Context, Decimal, InvalidOperation, MAX_EMAX, MIN_EMIN, localcontext

from robotics_sim_contracts import validate


_CONTEXT = Context(prec=50, Emin=MIN_EMIN, Emax=MAX_EMAX)


def _number(value):
    return format(value, '.17g')


def _within_tolerance(actual, requested):
    return abs(actual - requested) <= abs(requested) * Decimal('1e-12')


def _scaled(value, gear=1, power=1, *, angle_scale=1):
    """Convert to an MJCF float and check the result in joint-side units."""
    # Use the emitted gear value, but retain the original input precision until
    # after scaling. A fixed context also isolates this from caller settings.
    with localcontext(_CONTEXT):
        gear = Decimal(gear)
        requested = Decimal(value) * Decimal(angle_scale)
        converted = float(requested * gear ** power)
        if not math.isfinite(converted) or (value != 0 and converted == 0):
            raise ValueError('unrepresentable actuator value')
        # A nonzero subnormal can still overshoot a limit. Undo the gearing
        # in Decimal so force * gear is compared without another float rounding.
        actual = Decimal(converted) * gear ** (-power)
        if not _within_tolerance(actual, requested):
            raise ValueError('unrepresentable actuator value')
    return converted


def _gain(value, gear):
    return _number(_scaled(value, gear, -2))


def _joint_range(joint, autolimits):
    limited = joint.get('limited', 'auto')
    bounds = joint.get('range')
    if limited not in ('true', 'false', 'auto'):
        raise ValueError('invalid joint limited setting')
    if limited == 'auto' and bounds is not None and autolimits == 'false':
        raise ValueError('joint range requires explicit limited when autolimits is false')
    if limited == 'true' and bounds is None:
        raise ValueError('limited joint has no range')
    return None if limited == 'false' else bounds


def _position_range(bounds, angle, gear):
    try:
        precise = [Decimal(x) for x in bounds.split()]
        values = [float(x) for x in precise]
    except InvalidOperation as exc:
        raise ValueError('invalid joint range') from exc
    if len(values) != 2 or not all(map(math.isfinite, values)) or values[0] >= values[1]:
        raise ValueError('invalid joint range')

    # MJCF parses each bound as a float before converting degrees to radians.
    # Gearing the original decimals can hide rounding at either step.
    scale = math.pi / 180 if angle == 'degree' else 1
    radians = [x * scale for x in values]
    if radians[0] >= radians[1]:
        raise ValueError('unrepresentable joint range')
    with localcontext(_CONTEXT):
        for original, effective in zip(precise, radians):
            if not _within_tolerance(Decimal(effective), original * Decimal(scale)):
                raise ValueError('unrepresentable joint range')

    scaled = [_scaled(x, gear, angle_scale=scale) for x in precise]
    if scaled[0] >= scaled[1]:
        raise ValueError('unrepresentable control range')
    return ' '.join(_number(x) for x in scaled)


def _check_joint_force_range(joint, autolimits, torque):
    limited = joint.get('actuatorfrclimited', 'auto')
    bounds = joint.get('actuatorfrcrange')
    gravcomp = joint.get('actuatorgravcomp', 'false')
    if gravcomp not in ('true', 'false'):
        raise ValueError('invalid joint actuatorgravcomp setting')
    if limited not in ('true', 'false', 'auto'):
        raise ValueError('invalid joint actuatorfrclimited setting')
    if limited == 'auto' and bounds is not None and autolimits == 'false':
        raise ValueError('joint actuatorfrcrange requires explicit actuatorfrclimited when autolimits is false')
    if limited == 'false' or (limited == 'auto' and bounds is None):
        if gravcomp == 'true':
            raise ValueError('actuatorgravcomp requires matching joint actuatorfrcrange')
        return
    if bounds is None:
        raise ValueError('limited joint has no actuatorfrcrange')
    try:
        values = [float(x) for x in bounds.split()]
    except ValueError as exc:
        raise ValueError('invalid joint actuatorfrcrange') from exc
    if (len(values) != 2 or not all(map(math.isfinite, values))
            or values[0] >= values[1]):
        raise ValueError('invalid joint actuatorfrcrange')
    # The profile requires the full torque in both directions.
    capacity = min(-values[0], values[1])
    if Decimal.from_float(capacity) < torque:
        raise ValueError('joint actuatorfrcrange conflicts with profile torque')
    if gravcomp == 'true' and (Decimal.from_float(-values[0]) != torque
                               or Decimal.from_float(values[1]) != torque):
        raise ValueError('actuatorgravcomp requires matching joint actuatorfrcrange')


def attach_actuators(tree, profile):
    """Return a deep copy of an MJCF ElementTree with profile actuators added.

    Targets must be unique named hinge joints in worldbody. Existing direct
    controllers for a target, indirect controllers, unexpanded includes and
    inherited joint or main actuator defaults are rejected.
    """
    validate(profile)
    if profile['kind'] != 'actuator-dynamics-profile':
        raise ValueError('expected actuator-dynamics-profile')
    if not isinstance(tree, ET.ElementTree) or tree.getroot().tag != 'mujoco':
        raise ValueError('expected MJCF ElementTree')
    root = tree.getroot()
    if root.findall('.//include'):
        raise ValueError('expand MJCF includes first')
    if any('ctrl' in key.attrib for keyframe in root.findall('keyframe')
           for key in keyframe.findall('key')):
        raise ValueError('explicit keyframe ctrl must be removed before attachment')
    if any(default.find('joint') is not None for default in root.iter('default')):
        raise ValueError('joint defaults must be expanded first')
    # All actuator shortcuts share one general actuator default. Classless
    # controllers inherit the main class only, never its nested subclasses.
    actuator_defaults = {
        'general', 'motor', 'position', 'velocity', 'intvelocity', 'damper',
        'cylinder', 'muscle', 'adhesion', 'dcmotor', 'plugin', 'pid', 'orientation',
    }
    if any(child.tag in actuator_defaults for default in root.findall('default')
           for child in default):
        raise ValueError('main actuator defaults must be expanded first')
    world = root.findall('worldbody')
    if len(world) != 1:
        raise ValueError('expected one worldbody')
    sections = root.findall('actuator')
    if len(sections) > 1:
        raise ValueError('ambiguous actuator sections')
    targets = {item['joint_id'] for item in profile['joints']}
    for replicate in world[0].iter('replicate'):
        if any(j.tag in ('joint', 'freejoint') and j.get('name') in targets
               for j in replicate.iter()):
            raise ValueError('expand MJCF replicate blocks containing target joints first')
    if sections:
        for controller in sections[0]:
            joint = controller.get('joint') or controller.get('jointinparent')
            if joint is None:
                raise ValueError('indirect actuator transmission is ambiguous')
            if joint in targets:
                raise ValueError('conflicting controller for ' + joint)
    flags = {}
    disabled_groups = ''
    for option in root.findall('option'):
        disabled_groups = option.get('actuatorgroupdisable', disabled_groups)
        for flag in option.findall('flag'):
            flags.update(flag.attrib)
    if flags.get('actuation') == 'disable':
        raise ValueError('profile controllers require actuation enabled')
    if 0 in map(int, disabled_groups.split()):
        raise ValueError('actuatorgroupdisable disables actuator group 0')
    constraints = flags.get('constraint') != 'disable'
    limits_enabled = constraints and flags.get('limit') != 'disable'
    friction_enabled = constraints and flags.get('frictionloss') != 'disable'

    angle = 'degree'
    autolimits = 'true'
    for compiler in root.findall('compiler'):
        angle = compiler.get('angle', angle)
        autolimits = compiler.get('autolimits', autolimits)
        if angle not in ('degree', 'radian'):
            raise ValueError('invalid compiler angle')
        if autolimits not in ('true', 'false'):
            raise ValueError('invalid autolimits')

    # Work on a private copy even while checking later joints or conversions.
    result = copy.deepcopy(tree)
    output = result.getroot()
    output_world = output.find('worldbody')
    section = output.find('actuator')
    if section is None:
        section = ET.SubElement(output, 'actuator')
    for item in profile['joints']:
        name = item['joint_id']
        matches = [j for j in output_world.iter()
                   if j.tag in ('joint', 'freejoint') and j.get('name') == name]
        if len(matches) != 1 or matches[0].tag != 'joint' or matches[0].get('type', 'hinge') != 'hinge':
            raise ValueError('missing, ambiguous, or non-hinge joint: ' + name)
        joint = matches[0]
        bounds = _joint_range(joint, autolimits)
        if item['damping'] > 0 and flags.get('damper') == 'disable':
            raise ValueError('positive damping requires damper enabled')
        if item['friction_loss'] > 0 and not friction_enabled:
            raise ValueError('positive friction loss requires frictionloss and constraint enabled')
        try:
            torque = Decimal(item['max_torque_nm'])
            _check_joint_force_range(joint, autolimits, torque)
            springdamper = joint.get('springdamper')
            if springdamper is not None:
                try:
                    pair = [Decimal(x) for x in springdamper.split()]
                    if len(pair) != 2 or any(not x.is_finite() or x != 0 for x in pair):
                        raise ValueError('unsupported joint springdamper')
                except InvalidOperation as exc:
                    raise ValueError('invalid joint springdamper') from exc
            gear = _scaled(item['gear_ratio'])
            force = _scaled(torque, gear, -1)
            attrs = {'joint': name, 'gear': _number(gear), 'forcelimited': 'true',
                     'forcerange': _number(-force) + ' ' + _number(force)}
            mode = item['control_mode']
            if mode == 'position':
                attrs.update(kp=_gain(item['kp'], gear), kv=_gain(item['kv'], gear))
                if bounds is not None and limits_enabled:
                    attrs.update(ctrllimited='true', ctrlrange=_position_range(bounds, angle, gear))
                else:
                    attrs['ctrllimited'] = 'false'
            elif mode == 'velocity':
                speed = _scaled(item['max_velocity_rad_s'], gear, 1)
                attrs.update(kv=_gain(item['kv'], gear), ctrllimited='true',
                             ctrlrange=_number(-speed) + ' ' + _number(speed))
            else:
                attrs.update(ctrllimited='true', ctrlrange=_number(-force) + ' ' + _number(force))
            if attrs['ctrllimited'] == 'true' and flags.get('clampctrl') == 'disable':
                raise ValueError('bounded controls require clampctrl enabled')
            joint.set('damping', _number(_scaled(item['damping'])))
            joint.set('armature', _number(_scaled(item['armature'])))
            joint.set('frictionloss', _number(_scaled(item['friction_loss'])))
            ET.SubElement(section, {'torque': 'motor'}.get(mode, mode), attrs)
        except (OverflowError, ZeroDivisionError) as exc:
            raise ValueError('unrepresentable actuator settings') from exc
    return result
