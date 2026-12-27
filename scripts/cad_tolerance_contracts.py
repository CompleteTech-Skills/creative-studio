"""Datum frame, geometric tolerance and tolerance stack-up v1 contracts; importing them loads only the standard library.

Validation checks shape, bounds and internal consistency. It measures no part, adds up no
stack-up, draws no callout and does not show that a part meets a drawing standard.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math

from camera3d_contracts import ID, PATH, SHA, VERSION as SEMVER, arr, enum, integer, nullable, obj, portable_path
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
STAGE = 'cad-tolerance'
FEATURES, STACKUP = KINDS = ('gdt-feature-spec', 'tolerance-stackup-spec')
PLANE, CYLINDER = GEOMETRIES = ('plane', 'cylindrical_face')
SURFACES = ('hole', 'shaft')
ZONES = ('diametral', 'bilateral', 'unilateral')
# For each characteristic, the zones that each geometry can have.
CHARACTERISTICS = dict(
    flatness={PLANE: ('bilateral',)},
    perpendicularity={PLANE: ('bilateral',), CYLINDER: ('diametral',)},
    parallelism={PLANE: ('bilateral',), CYLINDER: ('diametral',)},
    concentricity={CYLINDER: ('diametral',)},
    true_position={CYLINDER: ('diametral',)},
    profile_surface={PLANE: ('bilateral', 'unilateral'), CYLINDER: ('bilateral', 'unilateral')})
LOCATED = ('concentricity', 'true_position', 'profile_surface')
MODIFIERS = ('MMC', 'LMC', 'RFS')
# These follow the size of a hole or shaft, so MMC and LMC have a meaning for them.
SIZE_DEPENDENT = ('perpendicularity', 'parallelism', 'true_position')
UNILATERAL_SIDES = ('adds_material', 'removes_material')
# I, O and Q are easily read as 1 and 0.
DATUM_LABELS = tuple('ABCDEFGHJKLMNPRSTUVWXYZ')
DISTRIBUTIONS = ('normal', 'uniform', 'triangular')
LIMITS = dict(features=256, control_frames=16, datums=3, contributors=256, sample_count=100_000, length_m=1000,
              tolerance_m=.1, cpk_target=10, extensions=32, file_bytes=256 * 1024 ** 2, total_bytes=1024 ** 3)
SMALLEST_LENGTH_M = 1e-6
# Two samples are the fewest that have a spread.
MIN_SAMPLES = 2
# Directions with six decimals pass. The sine of an angle below this counts as zero.
DIRECTION_TOLERANCE = 1e-5
# Axes that are closer than this are one axis.
SAME_AXIS_M = 1e-6
# Every record repeats its block, so a reader never has to guess a unit, an axis or a reference.
CONVENTIONS = {
    FEATURES: dict(unit='meter', axes='right-handed-x-right-y-up-z-forward', plane_normal='out-of-the-material',
                   size='diameter', diametral_zone='tolerance_m-is-the-diameter-around-the-axis',
                   other_zones='tolerance_m-is-the-full-width', datums='primary-secondary-tertiary',
                   datum_size='regardless-of-feature-size'),
    STACKUP: dict(unit='meter', axes='right-handed-x-right-y-up-z-forward',
                  gap='sum-of-sign-times-length-along-gap_direction', negative_gap='interference',
                  minus_tol_m='amount-below-nominal-as-a-positive-number',
                  distributions='independent-and-symmetric-about-the-middle-of-the-limits',
                  normal='limits-at-three-standard-deviations-and-not-cut-off')}


@lru_cache(maxsize=1)
def _definitions():
    file = obj(dict(path=PATH, sha256=SHA, bytes=integer(1, LIMITS['file_bytes'])))

    def number(low, high, meaning):
        return dict(type='number', minimum=low, maximum=high, description=meaning)

    def positive(meaning):
        return number(SMALLEST_LENGTH_M, LIMITS['length_m'], meaning)

    def tolerance(meaning):
        return number(0, LIMITS['tolerance_m'], meaning)

    def vector(limit, meaning):
        return dict(arr(dict(type='number', minimum=-limit, maximum=limit), 3, 3), description=meaning)

    def point(meaning):
        return vector(LIMITS['length_m'], meaning)

    def direction(meaning):
        return vector(1, meaning + ' A vector of length 1, within 0.00001.')

    def described(schema, meaning):
        return dict(schema, description=meaning)

    def document(kind, fields):
        fields = dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': kind}, id=ID, version=SEMVER,
                      conventions={'const': CONVENTIONS[kind]}, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        extensions = arr(obj(dict(namespace=ID, payload=file)), 0, LIMITS['extensions'])
        return obj(dict(fields, extensions=extensions), fields)

    # The pattern of part IDs in Model3D and OpenCAD records.
    part = dict(type='string', pattern=r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}(?![\s\S])')
    label = enum(*DATUM_LABELS)
    plane = obj(dict(
        type={'const': PLANE}, origin_m=point('Any point of the plane.'),
        normal=direction('Points out of the material.')))
    cylinder = obj(dict(
        type={'const': CYLINDER},
        surface=described(enum(*SURFACES), 'hole is an inner surface. shaft is an outer one, such as a pin.'),
        origin_m=point('Middle of one end, on the axis.'),
        axis=direction('Points along the axis from origin_m to the other end.'),
        length_m=positive('Distance between the two ends.'),
        diameter=obj(dict(
            nominal_m=positive('Diameter in the CAD model. It may lie outside the limits, as for many fits.'),
            minimum_m=positive('Smallest diameter that passes.'),
            maximum_m=positive('Largest diameter that passes. At least minimum_m.')))))
    control_frame = obj(dict(
        characteristic=enum(*CHARACTERISTICS), zone=enum(*ZONES),
        tolerance_m=tolerance('Diameter of a diametral zone, or full width of any other zone. '
                              '0 needs MMC or LMC.'),
        unilateral_side=described(nullable(enum(*UNILATERAL_SIDES)),
                                  'Where the whole width of a unilateral zone lies. Null for every other zone.'),
        material_modifier=described(enum(*MODIFIERS), 'RFS means that the tolerance does not depend on the size.'),
        datums=described(arr(label, 0, LIMITS['datums']), 'Primary, secondary and tertiary. Empty for flatness.')))
    feature = obj(dict(
        id=ID, datum_label=described(nullable(label), 'Letter of this feature as a datum. Null when it is none.'),
        geometry={'oneOf': [plane, cylinder]}, control_frames=arr(control_frame, 0, LIMITS['control_frames'])))
    contributor = obj(dict(
        id=ID, part_id=described(nullable(part), 'Part that has this dimension. Null when it belongs to no part.'),
        nominal_m=number(0, LIMITS['length_m'], 'Length without its sign. 0 for an offset that should not exist.'),
        plus_tol_m=tolerance('How far the length may exceed nominal_m.'),
        minus_tol_m=tolerance('How far the length may fall below nominal_m, as a positive number.'),
        sign=described(dict(type='integer', enum=[1, -1]), '1 where the chain runs along direction, -1 against it.'),
        direction=direction('Line along which the length is measured.'),
        distribution=enum(*DISTRIBUTIONS)))
    limit = nullable(dict(type='number', minimum=-LIMITS['length_m'], maximum=LIMITS['length_m']))
    return {
        FEATURES: document(FEATURES, dict(
            part_id=described(part, 'The one part that has these features.'),
            features=arr(feature, 1, LIMITS['features']))),
        STACKUP: document(STACKUP, dict(
            gap_direction=direction('Direction in which the gap is measured.'),
            contributors=arr(contributor, 1, LIMITS['contributors']),
            min_gap_m=described(limit, 'Smallest gap that works. Null when there is no limit.'),
            max_gap_m=described(limit, 'Largest gap that works. Null when there is no limit.'),
            cpk_target=number(.01, LIMITS['cpk_target'], 'Smallest Cpk of the gap that passes.'),
            sample_count=described(integer(MIN_SAMPLES, LIMITS['sample_count']), 'Assemblies in a Monte-Carlo run.'),
            seed=described(integer(0, 2 ** 32 - 1), 'The only source of randomness.')))}


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Hatch {kind} v1',
        'description': 'Structural validation only; runtime checks datums, zones, directions, sizes, limits and files.',
        **deepcopy(document)} for kind, document in _definitions().items()}


def file_references(value):
    """Return (location, record) for each file a structurally valid document declares."""
    return [(f'/extensions/{index}/payload', item['payload'])
            for index, item in enumerate(value.get('extensions', []))]


def _check(condition, code, message, where, **details):
    require(condition, 'CAD_TOLERANCE_' + code, message, asset=where, stage=STAGE, **details)


# Vectors are lists or tuples of three numbers.

def _dot(left, right):
    return math.fsum(a * b for a, b in zip(left, right))


def _along(start, direction, distance):
    return tuple(a + b * distance for a, b in zip(start, direction))


def _unit(vector):
    length = math.hypot(*vector)
    return tuple(part / length for part in vector)


def _without(vector, direction):
    """Remove the part of vector that runs along direction."""
    return _along(vector, direction, -_dot(vector, direction))


def _parallel(left, right):
    return math.hypot(*_without(left, right)) <= DIRECTION_TOLERANCE


def _square(left, right):
    return abs(_dot(left, right)) <= DIRECTION_TOLERANCE


def _direction(vector, where):
    length = math.hypot(*vector)
    _check(abs(length - 1) <= DIRECTION_TOLERANCE, 'DIRECTION',
           'This direction needs a length of 1. Divide each number by the length, and keep all decimals.', where,
           expected=1, observed=length)


def _element(geometry):
    """Return the type, a point and the direction of the plane or axis that a feature stands for."""
    if geometry['type'] == PLANE:
        return PLANE, tuple(geometry['origin_m']), _unit(geometry['normal'])
    axis = _unit(geometry['axis'])
    return CYLINDER, _along(geometry['origin_m'], axis, geometry['length_m'] / 2), axis


def _axes(datums, turn):
    """Return the x, y and z axes; turn is what _roles found for the x axis."""
    z = datums[0][2]
    if turn is None:
        # No datum stops a turn about z, so x is only a fixed choice: the part axis that is most square to z.
        x = min(((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), key=lambda axis: abs(_dot(axis, z)))
    else:
        first, second = turn
        x = datums[second][2] if first is None else _along(datums[second][1], datums[first][1], -1)
    x = _unit(_without(x, z))
    y = (z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0])
    return x, y, z


def _roles(datums, where):
    """Decide from the nominal geometry which datum gives which part of the frame.

    Return (turn, fixed). turn says where x comes from: None, (None, index) for a direction or
    (first, second) for the line between two parallel axes. fixed has for x, y and z the index of
    the datum that sets the origin along it, or None.
    """
    for index, (_, _, direction) in enumerate(datums):
        _check(all(_parallel(direction, other) or _square(direction, other) for _, _, other in datums[:index]),
               'DATUM', 'The datums of one frame must be parallel or square to each other.', f'{where}/{index}')
    z, turn = datums[0][2], None
    for index, (kind, point, direction) in enumerate(datums):
        if turn is None and _square(direction, z):
            turn = (None, index)
        elif turn is None and kind == CYLINDER:
            # Every direction so far is along z.
            turn = next(((first, index) for first, (other, start, _) in enumerate(datums[:index]) if other == CYLINDER
                         and math.hypot(*_without(_along(point, start, -1), z)) > SAME_AXIS_M), None)
    fixed = []
    for axis in _axes(datums, turn):
        # A plane sets the origin along its normal. An axis sets it in both directions square to itself.
        fixed.append(next((index for index, (kind, _, direction) in enumerate(datums)
                           if (_parallel if kind == PLANE else _square)(direction, axis)), None))
    used = {turn[1] if turn else 0, *fixed}
    for index in range(1, len(datums)):
        _check(index in used, 'DATUM', 'This datum adds nothing to the ones before it. Leave it out.',
               f'{where}/{index}')
    return turn, fixed


def _by_label(value):
    return {item['datum_label']: item['geometry'] for item in value['features'] if item['datum_label'] is not None}


def datum_frame(value, datums, measured=None):
    """Return (origin, (x, y, z)) of the frame that an ordered list of datum letters defines.

    value is a valid gdt-feature-spec. Without measured, the frame is the nominal one. Otherwise
    measured maps each letter to the (point, direction) of the plane or axis fitted to a real part,
    in any position: the mean of the points of a plane, the middle of the length of an axis, and
    the direction with the same sense as in the record. Which datum gives which part of the frame
    always follows from the nominal geometry, so noise cannot change it.
    """
    geometries = _by_label(value)
    nominal = [_element(geometries[label]) for label in datums]
    turn, fixed = _roles(nominal, '/datums')
    if measured is not None:
        nominal = [(kind, tuple(measured[label][0]), _unit(measured[label][1]))
                   for label, (kind, _, _) in zip(datums, nominal)]
    axes = _axes(nominal, turn)
    origin = (0., 0., 0.)
    for axis, index in zip(axes, fixed):
        # Along a free direction the origin is level with the primary datum's point, which no result may depend on.
        origin = _along(origin, axis, _dot(axis, nominal[index or 0][1]))
    return origin, axes


def virtual_condition_m(geometry, control_frame):
    """Return the diameter of the fixed boundary of a hole or shaft, or None with RFS.

    With MMC it is the go gauge: a hole stays outside it, and a shaft stays inside it. With LMC
    the material does: a hole stays inside it, and a shaft stays outside it.
    """
    modifier, tolerance = control_frame['material_modifier'], control_frame['tolerance_m']
    if modifier == 'RFS':
        return None
    size = geometry['diameter']
    if (geometry['surface'] == 'hole') == (modifier == 'MMC'):
        return size['minimum_m'] - tolerance
    return size['maximum_m'] + tolerance


def sensitivity(value, contributor):
    """Return how much the gap of a valid stack-up grows when the length of a contributor grows by 1."""
    return contributor['sign'] * _dot(_unit(contributor['direction']), _unit(value['gap_direction']))


def contributor_statistics(contributor):
    """Return the mean and the standard deviation of the length of a contributor in meters."""
    plus, minus = contributor['plus_tol_m'], contributor['minus_tol_m']
    divisor = dict(normal=3, uniform=math.sqrt(3), triangular=math.sqrt(6))[contributor['distribution']]
    return contributor['nominal_m'] + (plus - minus) / 2, (plus + minus) / 2 / divisor


def _unique(items, name, message, prefix):
    seen = set()
    for index, item in enumerate(items):
        if item[name] is not None:
            _check(item[name] not in seen, 'DUPLICATE', message, f'{prefix}/{index}/{name}')
            seen.add(item[name])


def _references(value):
    """Check the letters of every frame, before any geometry."""
    after = {item['datum_label']: {label for frame in item['control_frames'] for label in frame['datums']}
             for item in value['features'] if item['datum_label'] is not None}

    def leads_to(start, goal):
        seen, waiting = set(), [start]
        while waiting:
            label = waiting.pop()
            if label == goal:
                return True
            if label not in seen:
                seen.add(label)
                waiting += after.get(label, ())
        return False

    for number, item in enumerate(value['features']):
        for position, frame in enumerate(item['control_frames']):
            place, datums = f'/features/{number}/control_frames/{position}/datums', frame['datums']
            if frame['characteristic'] == 'flatness':
                _check(not datums, 'DATUM', 'Flatness compares a surface with itself, so it takes no datums.', place)
            else:
                _check(bool(datums), 'DATUM', 'This characteristic needs at least one datum.', place)
            for index, label in enumerate(datums):
                _check(label not in datums[:index], 'DUPLICATE', 'A frame names each datum once.', f'{place}/{index}')
                _check(label in after, 'DATUM', 'No feature of this record is this datum.', f'{place}/{index}')
                _check(item['datum_label'] is None or not leads_to(label, item['datum_label']), 'CYCLE',
                       'This datum depends on the feature that refers to it.', f'{place}/{index}')


def _related(kind, element, primary):
    """Tell whether a feature is nominally parallel or perpendicular to its primary datum."""
    # The normal of a plane is square to every line in it, so a plane and an axis swap the two tests.
    same = element[0] == primary[0]
    return (_parallel if (kind == 'parallelism') == same else _square)(element[2], primary[2])


def _control_frame(geometry, frame, geometries, where):
    characteristic, zone, tolerance = frame['characteristic'], frame['zone'], frame['tolerance_m']
    zones = CHARACTERISTICS[characteristic].get(geometry['type'])
    _check(zones is not None, 'FRAME', 'This characteristic does not apply to this geometry.',
           where + '/characteristic', expected=list(CHARACTERISTICS[characteristic]))
    _check(zone in zones, 'ZONE', 'This characteristic has another zone on this geometry.', where + '/zone',
           expected=list(zones))
    _check((frame['unilateral_side'] is not None) == (zone == 'unilateral'), 'ZONE',
           'A unilateral zone needs its side; every other zone has none, so there it must be null.',
           where + '/unilateral_side')
    modifier = frame['material_modifier']
    if modifier == 'RFS':
        _check(tolerance > 0, 'ZONE', 'Without MMC or LMC no real part can meet a tolerance of 0.',
               where + '/tolerance_m')
    else:
        _check(geometry['type'] == CYLINDER and characteristic in SIZE_DEPENDENT, 'MODIFIER',
               'MMC and LMC apply only to the direction or true position of a hole or shaft.',
               where + '/material_modifier', expected=['RFS'])
        size = geometry['diameter']
        _check(tolerance > 0 or size['minimum_m'] < size['maximum_m'], 'ZONE',
               'A tolerance of 0 needs a range of sizes to grow with.', where + '/tolerance_m')
        _check(virtual_condition_m(geometry, frame) > 0, 'ZONE',
               'The tolerance uses up the whole diameter, so no boundary is left.', where + '/tolerance_m')
    if not frame['datums']:
        return
    datums, place = [_element(geometries[label]) for label in frame['datums']], where + '/datums'
    turn, fixed = _roles(datums, place)
    axes, element = _axes(datums, turn), _element(geometry)
    kind, point, direction = element
    steady = turn is not None or _parallel(direction, axes[2])
    if characteristic not in LOCATED:
        _check(_related(characteristic, element, datums[0]), 'DATUM', 'In the nominal part, this feature is not '
               + ('parallel' if characteristic == 'parallelism' else 'perpendicular') + ' to its primary datum.',
               place + '/0')
        # A round zone has to know its direction. A flat one may turn as far as the datums allow.
        _check(kind == PLANE or steady, 'DATUM', 'The datums leave the direction of this axis open. Add one.', place)
        return
    axis_apart = [math.hypot(*_without(_along(point, start, -1), other)) if of == CYLINDER
                  and _parallel(direction, other) else math.inf for of, start, other in datums]
    if characteristic == 'concentricity':
        _check(min(axis_apart) <= SAME_AXIS_M, 'DATUM', 'Concentricity needs a datum with the same axis in the '
               'nominal part.', place)
    for axis, index in zip(axes, fixed):
        # The feature may slide only within itself: a plane in its plane, a cylinder along its axis.
        steady &= index is not None or (_square if kind == PLANE else _parallel)(direction, axis)
    # When nothing stops a turn about z, only a cylinder around that axis stays where it is.
    steady &= turn is not None or kind == PLANE or min(axis_apart) <= SAME_AXIS_M
    _check(steady, 'DATUM', 'The datums do not fix where this feature belongs. Add one.', place)


def _features(value):
    items = value['features']
    _unique(items, 'id', 'Feature IDs must be unique.', '/features')
    _unique(items, 'datum_label', 'Two features cannot be the same datum.', '/features')
    for number, item in enumerate(items):
        geometry, place = item['geometry'], f'/features/{number}/geometry'
        name = 'normal' if geometry['type'] == PLANE else 'axis'
        _direction(geometry[name], f'{place}/{name}')
        if geometry['type'] == CYLINDER:
            size = geometry['diameter']
            _check(size['minimum_m'] <= size['maximum_m'], 'SIZE', 'The largest diameter is below the smallest.',
                   place + '/diameter/maximum_m', expected=dict(minimum=size['minimum_m']), observed=size['maximum_m'])
    _references(value)
    geometries = _by_label(value)
    for number, item in enumerate(items):
        seen = []
        for position, frame in enumerate(item['control_frames']):
            where = f'/features/{number}/control_frames/{position}'
            _control_frame(item['geometry'], frame, geometries, where)
            key = (frame['characteristic'], frame['datums'])
            _check(key not in seen, 'DUPLICATE', 'This feature already has this characteristic with these datums.',
                   where)
            seen.append(key)


def _stackup(value):
    _direction(value['gap_direction'], '/gap_direction')
    contributors = value['contributors']
    _unique(contributors, 'id', 'Contributor IDs must be unique.', '/contributors')
    for index, item in enumerate(contributors):
        _direction(item['direction'], f'/contributors/{index}/direction')
    low, high = value['min_gap_m'], value['max_gap_m']
    _check(low is not None or high is not None, 'GAP', 'The gap needs at least one limit.', '/min_gap_m')
    _check(low is None or high is None or low < high, 'GAP', 'The largest gap must exceed the smallest.', '/max_gap_m',
           expected=dict(above=low), observed=high)
    _check(any(item['plus_tol_m'] + item['minus_tol_m'] > 0 and abs(sensitivity(value, item)) > DIRECTION_TOLERANCE
               for item in contributors), 'GAP', 'No contributor with a tolerance changes the gap.', '/contributors')


_SEMANTICS = {FEATURES: _features, STACKUP: _stackup}


def _chosen(error):
    """Follow an error of nullable() or the geometry choice into the branch that the value belongs to."""
    while error.validator in ('anyOf', 'oneOf'):
        branch = 0  # The value is not null, or nullable() would have accepted it.
        if error.validator == 'oneOf':
            given = error.instance.get('type') if isinstance(error.instance, dict) else None
            if given not in GEOMETRIES:
                return error, True
            branch = GEOMETRIES.index(given)
        error = next(item for item in error.context if item.schema_path[0] == branch)
    return error, False


def _schema_check(value, kind):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('CAD_TOLERANCE_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    # JSON Schema calls 4.0 an integer, but a consumer cannot count with it. Decimals do not mix with floats.
    strict = Draft202012Validator.TYPE_CHECKER.redefine_many(dict(
        integer=lambda checker, item: type(item) is int,
        number=lambda checker, item: isinstance(item, (int, float)) and not isinstance(item, bool)))
    validator = validators.extend(Draft202012Validator, type_checker=strict)(schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('CAD_TOLERANCE_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from exc
    if error is None:
        return
    # Library messages repeat the rejected value or field name, which may be a local path.
    # Every name used here comes from the schema.
    error, untyped = _chosen(error)
    where, message = '/' + '/'.join(map(str, error.absolute_path)), 'This value is not valid here.'
    expected = {error.validator: error.validator_value}
    if untyped:
        where, message, expected = where + '/type', 'A geometry needs one of these types.', dict(enum=list(GEOMETRIES))
    elif error.validator == 'required':
        message = 'This object lacks a required field.'
        expected = dict(required=[name for name in error.validator_value if name not in error.instance])
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', dict(properties=list(error.schema['properties']))
    elif error.validator == 'pattern':
        expected = None  # A long expression would not help.
    raise RigError('CAD_TOLERANCE_SCHEMA', message, stage=STAGE, asset=where, expected=expected)


def _files(value):
    files = {}
    for where, item in file_references(value):
        try:
            portable_path(item['path'])
            portable_name(item['path'])  # Also refuses names that are not valid UTF-8.
        except ValueError:
            raise RigError('CAD_TOLERANCE_PATH', 'Use a relative path that is portable to every system.', stage=STAGE,
                           asset=where) from None
        first = files.setdefault(item['path'].casefold(), item)
        _check(first == item, 'PATH', 'Two records disagree about one file, or their paths differ only in case.', where)
    total = sum(item['bytes'] for item in files.values())
    _check(total <= LIMITS['total_bytes'], 'LIMIT', 'The declared files are too large together.', '/',
           expected=LIMITS['total_bytes'], observed=total)


def validate_contract(value):
    """Validate strict shape and internal consistency; never read a file or measure a part."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'CAD_TOLERANCE_KIND', 'Expected one of the two CAD tolerance record kinds.', stage=STAGE,
            expected=list(KINDS))
    _schema_check(value, kind)
    _SEMANTICS[kind](value)
    _files(value)
    return value
