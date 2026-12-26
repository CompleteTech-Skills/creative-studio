"""Robotics simulation v1 contracts: actuators, link inertia and synthetic datasets.

Importing this module loads only the standard library. Validation checks shape,
bounds and internal consistency. It writes no MJCF or SDF, starts no simulator
and renders nothing, and a declared value is a claim, not a measurement.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math
import unicodedata

from rig_contracts import COORDINATES, arr, obj
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
ACTUATORS, INERTIALS, DATASET = KINDS = (
    'actuator-dynamics-profile', 'link-inertial-profile', 'synthetic-dataset-spec')
CONTROL_MODES = ('position', 'velocity', 'torque')
MODALITIES = ('rgb', 'depth_m_f32', 'semantic_mask', 'instance_mask', 'coco_bbox_2d', 'bbox_3d')
LIMITS = dict(joints=1024, links=1024, categories=1024, instances=65535, distractors=1024,
              image_side_px=16384, image_pixels=2**26, file_bytes=1024**3, extensions=32)
# Units of the fields whose names carry none. Every document that uses them repeats this table.
JOINT_UNITS = {
    'revolute': dict(kp='N*m/rad', kv='N*m*s/rad', damping='N*m*s/rad', armature='kg*m^2', friction_loss='N*m'),
    'prismatic': dict(kp='N/m', kv='N*s/m', damping='N*s/m', armature='kg', friction_loss='N')}
JOINT_CAPS = {'revolute': ('max_torque_nm', 'max_velocity_rad_s'), 'prismatic': ('max_force_n', 'max_velocity_m_s')}
# How the six inertia numbers are meant; ixy is the matrix element, which is minus the integral of x*y.
INERTIA_CONVENTION = dict(origin='center-of-mass', axes='link', products='matrix-elements')
# Same axes as camera3d_math. Robotics libraries often use a camera that looks along +Z with +Y down.
CAMERA_AXES = dict(right='+X', up='+Y', view='-Z')
ANNOTATIONS = dict(
    pixel_origin='top-left-corner-of-top-left-pixel',
    depth='meters-along-view-axis', depth_no_surface_m=0, mask_background_id=0,
    bbox_2d='x-y-width-height-in-pixels-around-visible-instance-mask-pixels',
    bbox_3d='eight-oriented-box-corners-in-meters-in-world-axes')
# Relative slack for inertia written with about six significant digits.
TOLERANCE = 1e-5
_STAGE = 'robotics-sim'
_END = r'(?![\s\S])'


def _nullable(schema):
    return dict(schema, type=[schema['type'], 'null'])


@lru_cache(maxsize=1)
def _definitions():
    identifier = dict(type='string', pattern=r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}' + _END)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)' + _END)
    label = dict(type='string', minLength=1, maxLength=128, pattern=r'^[^\x00-\x1f\x7f\ud800-\udfff]+' + _END)
    # Relative and slash-separated. No component ends in a dot or space, which also excludes "." and "..".
    character = r'[^/\\:<>"|?*\x00-\x1f\x7f\ud800-\udfff'
    component = character + ']*' + character + r' .]'
    path = dict(type='string', minLength=1, maxLength=1024,
                pattern='^(?!~)' + component + '(?:/' + component + ')*' + _END)
    file = obj(dict(path=path, sha256=dict(type='string', pattern='^[0-9a-f]{64}' + _END),
                    bytes=dict(type='integer', minimum=1, maximum=LIMITS['file_bytes'])))

    def number(low, high, meaning):
        return dict(type='number', minimum=low, maximum=high, description=meaning)

    def positive(meaning, high=1e9):
        # A floor instead of "above zero", so that dividing by a value cannot overflow.
        return number(1e-9, high, meaning)

    def vector(low, high, meaning, size=3):
        return dict(arr(dict(type='number', minimum=low, maximum=high), size, size), description=meaning)

    def interval(schema, meaning):
        return dict(obj(dict(minimum=schema, maximum=schema)), description=meaning)

    def box(meaning):
        return interval(vector(-1e6, 1e6, 'Corner in meters.'), meaning)

    def integer(low, high, meaning):
        return dict(type='integer', minimum=low, maximum=high, description=meaning)

    def document(kind, fields):
        fields = dict(schema_version=dict(type='integer', const=1), kind={'const': kind},
                      id=identifier, version=version, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        return obj(dict(fields, extensions=arr(obj(dict(namespace=identifier, payload=file)), 0, LIMITS['extensions'])),
                   list(fields))

    gain = 'at the joint, in the unit that `units` gives for this joint type'
    joint = obj(dict(
        joint=identifier, joint_type={'enum': list(JOINT_CAPS)}, control_mode={'enum': list(CONTROL_MODES)},
        max_torque_nm=positive('Revolute joints: largest torque at the joint, in newton meters.'),
        max_velocity_rad_s=positive('Revolute joints: largest speed of the joint, in radians per second.'),
        max_force_n=positive('Prismatic joints: largest force at the joint, in newtons.'),
        max_velocity_m_s=positive('Prismatic joints: largest speed of the joint, in meters per second.'),
        kp=_nullable(positive('Position gain ' + gain + '. Null unless control_mode is position.')),
        kv=_nullable(number(0, 1e9, 'Velocity gain ' + gain + '. Null when control_mode is torque.')),
        damping=_nullable(number(0, 1e9, 'Passive damping ' + gain + '. Null when not known.')),
        armature=_nullable(number(0, 1e9, 'Rotor inertia already reflected through the gearbox, ' + gain +
                                  '. Null when not known.')),
        gear_ratio=_nullable(positive('Motor turns per joint turn (revolute) or motor radians per meter '
                                      '(prismatic). Already applied to every other field. Null when not known.', 1e6)),
        friction_loss=_nullable(number(0, 1e9, 'Dry friction ' + gain + '. Null when not known.'))),
        ['joint', 'joint_type', 'control_mode', 'kp', 'kv', 'damping', 'armature', 'gear_ratio', 'friction_loss'])

    def when(field, value, then):
        return {'if': {'properties': {field: {'const': value}}, 'required': [field]}, 'then': then}

    joint['allOf'] = [
        *(when('joint_type', kind, dict(required=list(caps), properties={
            name: {'not': {}} for other in JOINT_CAPS.values() if other != caps for name in other}))
          for kind, caps in JOINT_CAPS.items()),
        when('control_mode', 'position', dict(properties=dict(kp={'type': 'number'}, kv={'type': 'number'}))),
        when('control_mode', 'velocity', dict(properties=dict(kp={'type': 'null'},
                                                              kv=dict(type='number', minimum=1e-9)))),
        when('control_mode', 'torque', dict(properties=dict(kp={'type': 'null'}, kv={'type': 'null'})))]
    actuators = document(ACTUATORS, dict(
        model=_nullable(file), units={'const': JOINT_UNITS}, joints=arr(joint, 1, LIMITS['joints'])))

    moment = number(0, 1e12, 'Diagonal element in kg*m^2.')
    product = number(-1e12, 1e12, 'Off-diagonal matrix element in kg*m^2.')
    link = obj(dict(
        link=identifier, mass_kg=positive('Mass in kilograms.'),
        center_of_mass_m=vector(-1e6, 1e6, 'Center of mass in meters, in the link frame.'),
        inertia_kg_m2=obj(dict(ixx=moment, iyy=moment, izz=moment, ixy=product, ixz=product, iyz=product)),
        bounds_m=_nullable(box('Box around the massive geometry in meters, in the link frame. Null when not known.'))))
    inertials = document(INERTIALS, dict(
        model=_nullable(file), coordinate_system={'const': COORDINATES},
        inertia_convention={'const': INERTIA_CONVENTION}, links=arr(link, 1, LIMITS['links'])))

    side = integer(1, LIMITS['image_side_px'], 'Image side in pixels.')
    focal = positive('Focal length in pixels.')
    center = number(0, LIMITS['image_side_px'], 'Principal point in pixels from the top-left image corner.')
    camera = obj(dict(
        axes={'const': CAMERA_AXES},
        intrinsics=obj(dict(model={'const': 'pinhole'}, width_px=side, height_px=side,
                            fx_px=focal, fy_px=focal, cx_px=center, cy_px=center)),
        extrinsics=dict(obj(dict(
            translation_m=vector(-1e6, 1e6, 'Camera position in meters, in world axes.'),
            rotation_xyzw=vector(-1, 1, 'Unit quaternion, camera axes to world axes.', 4))),
            description='Camera-to-world transform.'),
        near_m=positive('Near clipping distance in meters.', 1e6),
        far_m=positive('Far clipping distance in meters.', 1e6)))
    label_id = integer(1, 65535, 'Value in the mask; 0 is the background.')
    category = integer(1, 65535, 'Category ID and value in the semantic mask; 0 is the background.')
    unit = dict(type='number', minimum=0, maximum=1)
    turn = dict(type='number', minimum=0, maximum=math.pi)
    randomization = obj(dict(
        object_offset_m=_nullable(box('Offset added to each object position, in meters, in world axes.')),
        object_rotation_max_rad=_nullable(dict(turn, description='Largest extra object rotation, in radians.')),
        base_color_linear=_nullable(interval(arr(unit, 3, 3), 'Linear RGB base color.')),
        roughness=_nullable(interval(unit, 'Perceptual roughness.')),
        light_direction_max_rad=_nullable(dict(turn, description='Largest light direction change, in radians.')),
        light_temperature_k=_nullable(interval(dict(type='number', minimum=1000, maximum=40000),
                                               'Light color temperature in kelvin.')),
        light_intensity_scale=_nullable(interval(positive('Factor on the authored intensity.', 1e6),
                                                 'Factor on the authored light intensity.')),
        camera=_nullable(obj(dict(
            target_m=vector(-1e6, 1e6, 'Point that the camera looks at, in meters, in world axes.'),
            distance_m=interval(positive('Distance in meters.', 1e6), 'Camera distance from the target.'),
            azimuth_rad=interval(number(-2 * math.pi, 2 * math.pi, 'Angle in radians.'),
                                 'Angle around +Y, from +Z toward +X.'),
            # Looking straight up or down leaves the image rotation undefined.
            elevation_rad=interval(number(-1.57, 1.57, 'Angle in radians.'), 'Angle above the horizontal plane.')))),
        distractors=_nullable(obj(dict(
            count=interval(integer(0, LIMITS['distractors'], 'Objects per frame.'), 'Extra objects per frame.'),
            region_m=box('Box that holds every distractor, in meters, in world axes.'),
            clearance_m=number(0, 1e6, 'Least gap to every labeled object, in meters.'),
            category_id=_nullable(category))))))
    dataset = document(DATASET, dict(
        scene=_nullable(file), coordinate_system={'const': COORDINATES}, camera=camera,
        modalities=dict(arr({'enum': list(MODALITIES)}, 1, len(MODALITIES)), uniqueItems=True),
        annotations={'const': ANNOTATIONS},
        minimum_visible_fraction=dict(unit, description='Visible pixels divided by the pixels the object would cover '
                                      'alone. Objects below this get no box.'),
        categories=arr(obj(dict(category_id=category, name=label)), 0, LIMITS['categories']),
        instances=arr(obj(dict(node=identifier, instance_id=label_id, category_id=category)), 0, LIMITS['instances']),
        randomization=_nullable(randomization)))
    return {ACTUATORS: actuators, INERTIALS: inertials, DATASET: dataset}


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch ' + kind + ' v1',
        'description': 'Structural validation only; runtime also checks references, ranges, physics and paths.',
        **deepcopy(document)} for kind, document in _definitions().items()}


def file_references(value):
    """Return (location, record) for every payload a valid document declares."""
    files = [('/' + name, value[name]) for name in ('model', 'scene') if value.get(name) is not None]
    return files + [(f'/extensions/{index}/payload', item['payload'])
                    for index, item in enumerate(value.get('extensions', []))]


def _check(condition, code, message, where, **details):
    # Report the place in the document, never a name from it: a name may be private.
    require(condition, 'ROBOTICS_' + code, message, asset=where, stage=_STAGE, **details)


def _unique(items, field, where):
    seen = set()
    for index, item in enumerate(items):
        _check(item[field] not in seen, 'DUPLICATE', 'This value must be unique in its list.',
               f'{where}/{index}/{field}')
        seen.add(item[field])
    return seen


def _ordered(value, where):
    """Require minimum <= maximum in every interval below value."""
    if isinstance(value, dict):
        if set(value) == {'minimum', 'maximum'}:
            low, high = value['minimum'], value['maximum']
            pairs = zip(low, high) if isinstance(low, list) else [(low, high)]
            _check(all(a <= b for a, b in pairs), 'RANGE', 'A minimum is above its maximum.', where)
        for name, child in value.items():
            _ordered(child, f'{where}/{name}')


def principal_moments(inertia):
    """Return the three principal moments, smallest first, of an inertia_kg_m2 record."""
    a = [[inertia[name] for name in row] for row in
         (('ixx', 'ixy', 'ixz'), ('ixy', 'iyy', 'iyz'), ('ixz', 'iyz', 'izz'))]
    scale = max(abs(item) for row in a for item in row)
    if scale == 0:
        return [0., 0., 0.]
    a = [[item / scale for item in row] for row in a]
    # Jacobi rotations, because NumPy is optional here. Convergence is quadratic; five sweeps are usual.
    for _ in range(32):
        if math.hypot(a[0][1], a[0][2], a[1][2]) < 1e-18:
            break
        for p, q in ((0, 1), (0, 2), (1, 2)):
            angle = math.atan2(2 * a[p][q], a[q][q] - a[p][p]) / 2
            c, s = math.cos(angle), math.sin(angle)
            for k in range(3):
                a[k][p], a[k][q] = c * a[k][p] - s * a[k][q], s * a[k][p] + c * a[k][q]
            for k in range(3):
                a[p][k], a[q][k] = c * a[p][k] - s * a[q][k], s * a[p][k] + c * a[q][k]
    return sorted(a[i][i] * scale for i in range(3))


def _actuators(value):
    _unique(value['joints'], 'joint', '/joints')


def _inertials(value):
    _unique(value['links'], 'link', '/links')
    for index, link in enumerate(value['links']):
        where, inertia = f'/links/{index}', link['inertia_kg_m2']
        low, middle, high = principal_moments(inertia)
        _check(low > 1e-12 * high, 'INERTIA', 'The inertia matrix must be positive definite.',
               where + '/inertia_kg_m2', observed=[low, middle, high])
        _check(low + middle >= high * (1 - TOLERANCE), 'INERTIA',
               'The two smaller principal moments must add up to at least the largest one.',
               where + '/inertia_kg_m2', observed=[low, middle, high])
        bounds = link['bounds_m']
        if bounds is None:
            continue
        _ordered(bounds, where + '/bounds_m')
        trace = inertia['ixx'] + inertia['iyy'] + inertia['izz']
        for axis, name in enumerate(('ixx', 'iyy', 'izz')):
            below = link['center_of_mass_m'][axis] - bounds['minimum'][axis]
            above = bounds['maximum'][axis] - link['center_of_mass_m'][axis]
            slack = TOLERANCE * (bounds['maximum'][axis] - bounds['minimum'][axis])
            _check(min(below, above) >= -slack, 'INERTIA', 'The center of mass is outside the bounds.',
                   where + '/center_of_mass_m')
            # Mass between two planes varies along their normal by at most below * above (Bhatia-Davis).
            # Millimeter inertia, or a matrix that was not rotated with its link, breaks this limit.
            spread = trace / 2 - inertia[name]
            _check(spread <= link['mass_kg'] * max(below, 0) * max(above, 0) + TOLERANCE * trace, 'INERTIA',
                   'Mass this size cannot have this inertia inside the bounds; check units and axes.',
                   where + '/inertia_kg_m2')


def _dataset(value):
    camera, wanted = value['camera'], set(value['modalities'])
    intrinsics = camera['intrinsics']
    width, height = intrinsics['width_px'], intrinsics['height_px']
    _check(width * height <= LIMITS['image_pixels'], 'LIMIT', 'The image has too many pixels.', '/camera/intrinsics',
           expected=LIMITS['image_pixels'], observed=width * height)
    for center, side in (('cx_px', width), ('cy_px', height)):
        _check(intrinsics[center] <= side, 'CAMERA', 'The principal point is outside the image.',
               '/camera/intrinsics/' + center, expected=side, observed=intrinsics[center])
    _check(abs(math.hypot(*camera['extrinsics']['rotation_xyzw']) - 1) <= 1e-6, 'CAMERA',
           'The rotation must be a unit quaternion.', '/camera/extrinsics/rotation_xyzw')
    _check(camera['near_m'] < camera['far_m'], 'CAMERA', 'The near distance must be below the far distance.',
           '/camera/near_m')
    # The 2D box is read from the instance mask, so a dataset without the mask could not be checked.
    _check('coco_bbox_2d' not in wanted or 'instance_mask' in wanted, 'MODALITY',
           'coco_bbox_2d needs instance_mask, because its boxes are measured on that mask.', '/modalities')
    _check(bool(value['instances']) or wanted <= {'rgb', 'depth_m_f32'}, 'MODALITY',
           'Masks and boxes need at least one labeled instance.', '/instances')
    categories = _unique(value['categories'], 'category_id', '/categories')
    _unique(value['categories'], 'name', '/categories')
    for field in ('node', 'instance_id'):
        _unique(value['instances'], field, '/instances')
    used = [(f'/instances/{index}/category_id', item['category_id']) for index, item in enumerate(value['instances'])]
    randomization = value['randomization']
    if randomization is not None:
        _ordered(randomization, '/randomization')
        if randomization['distractors'] is not None:
            used.append(('/randomization/distractors/category_id', randomization['distractors']['category_id']))
    for where, category in used:
        _check(category is None or category in categories, 'REFERENCE', 'This category is not in the category list.',
               where)


def _schema_error(value, schema):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('ROBOTICS_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=_STAGE) from exc
    # JSON Schema calls 3.0 an integer, but it cannot be used as a mask value or a list index.
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    return next(validators.extend(Draft202012Validator, type_checker=strict)(schema).iter_errors(value), None)


def validate_contract(value):
    """Validate strict shape and internal consistency; never read files or start a tool."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(isinstance(kind, str) and kind in KINDS, 'ROBOTICS_KIND', 'Expected a versioned robotics document.',
            stage=_STAGE, expected=list(KINDS))
    error = _schema_error(value, schemas()[kind + '.schema.json'])
    if error:
        # Library messages repeat the rejected value or field name, which may be a local path.
        # Only a missing field's name comes from the schema.
        message, expected = 'This value is not valid here.', {error.validator: error.validator_value}
        if error.validator == 'required':
            message, expected = error.message, None
        elif error.validator == 'additionalProperties':
            message, expected = 'This object has an unknown field.', list(error.schema['properties'])
        elif error.validator == 'not':
            message, expected = 'This field belongs to the other joint type.', None
        raise RigError('ROBOTICS_SCHEMA', message, stage=_STAGE, expected=expected,
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    {ACTUATORS: _actuators, INERTIALS: _inertials, DATASET: _dataset}[kind](value)
    aliases, records = {}, {}
    for where, item in file_references(value):
        path = item['path']
        try:
            portable_name(path)
        except RigError:
            raise RigError('ROBOTICS_PATH', 'This file name is not portable.', stage=_STAGE, asset=where) from None
        alias = unicodedata.normalize('NFC', path).casefold()
        _check(path == unicodedata.normalize('NFC', path) and aliases.setdefault(alias, path) == path, 'PATH',
               'Paths must use Unicode NFC and must not case-collide.', where)
        _check(records.setdefault(path, item) == item, 'HASH_CONFLICT', 'The same path has another record.', where)
    return value
