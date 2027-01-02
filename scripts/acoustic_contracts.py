"""Acoustic material, room and room impulse response v1 contracts; importing them loads only the standard library.

Validation checks shape, bounds and internal consistency. It traces no ray and makes no sound.
Silent video has no part in these records and stays without audio.
"""
from __future__ import annotations

from copy import deepcopy
from decimal import Context, Decimal, Inexact, ROUND_HALF_UP, localcontext
from functools import lru_cache
import math

from camera3d_contracts import ID, PATH, SHA, VERSION as SEMVER, arr, enum, integer, nullable, obj, portable_path
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
STAGE = 'acoustic'
TABLE, ROOM, IMPULSE = KINDS = ('acoustic-material-table', 'acoustic-room-spec', 'room-impulse-spec')
# The record that a record of each kind refers to, by field name.
LINKS = {ROOM: ('material_table', TABLE), IMPULSE: ('room', ROOM)}
BANDS_HZ = (125, 250, 500, 1000, 2000, 4000)
# Named by coordinate, because left and right depend on who looks. y_min is the floor.
SURFACES = ('x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max')
GEOMETRIES = SHOEBOX, ENCLOSURE = ('shoebox', 'scene3d_enclosure')
SPEED_OF_SOUND_M_S = 343.0
HEAD_RADIUS_M = .0875
# The usual rates that hold the whole 4000 Hz band, which ends at 5657 Hz.
SAMPLE_RATES = (16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 176400, 192000)
SAMPLE_BYTES = {'int16': 2, 'float32': 4}
SAMPLE_FORMATS = tuple(SAMPLE_BYTES)
WAV_HEADER_MIN_BYTES = 44
# The channels of each output, in file order.
OUTPUT_MODES = {'pressure_mono': ('pressure',), 'stereo_vbap': ('left', 'right'), 'binaural_hrtf': ('left', 'right'),
                'ambisonics_foa': ('W', 'Y', 'Z', 'X')}
LIMITS = dict(materials=256, side_m=200, shortest_side_m=60, reflection_order=5, ray_count=50_000, duration_s=60,
              rt60_s=1000, enclosure_nodes=256, extensions=32, record_bytes=1024 ** 2,
              file_bytes=512 * 1024 ** 2, total_bytes=1024 ** 3)
SMALLEST_SIDE_M = .1
# A source on a wall is its own mirror image, and at the listener its pressure would be infinite.
CLEARANCE_M = .01
# The source must clear the binaural head surface by 0.01 m.
BINAURAL_CLEARANCE_M = .0975
UNIT_TOLERANCE = 1e-6
# A stated reverberation time may be rounded to a millisecond or to three digits.
RT60_TOLERANCE = .01
RT60_TOLERANCE_S = .001
# Every record repeats its block, so a reader never has to guess a unit, an axis or a reference.
CONVENTIONS = {
    TABLE: dict(bands_hz=list(BANDS_HZ), absorption='share-of-arriving-energy-that-does-not-return',
                scattering='share-of-returning-energy-that-leaves-the-mirror-direction',
                incidence='average-over-all-directions'),
    ROOM: dict(unit='meter', axes='right-handed-y-up-z-forward', surfaces='named-by-coordinate-y_min-is-the-floor',
               source='radiates-equally-in-all-directions', listener_right='forward-cross-up',
               speed_of_sound_m_s=SPEED_OF_SOUND_M_S),
    IMPULSE: dict(bands_hz=list(BANDS_HZ), time_zero='sample-0-is-the-moment-of-emission',
                  pressure='1-is-the-pressure-1-meter-from-the-source-in-the-open',
                  ambisonics='first-order-ACN-SN3D', ambisonic_axes='X-forward-Y-left-Z-up-of-the-listener',
                  direction='toward-the-place-the-sound-comes-from')}
_SMOOTH = (.02, .02, .03, .03, .04, .05)
# Absorption and scattering in the order of BANDS_HZ, then where the absorption comes from.
_STANDARD = dict(
    concrete=((.01, .01, .015, .02, .02, .02), _SMOOTH, 'Concrete or tile floor, common handbook values.'),
    hardwood=((.04, .04, .07, .06, .06, .07), _SMOOTH, 'Parquet glued to concrete, common handbook values.'),
    glass=((.18, .06, .04, .03, .02, .02), _SMOOTH, 'Large pane of 6 mm plate glass, common handbook values.'),
    carpet=((.02, .06, .14, .37, .60, .65), (.02, .05, .10, .10, .15, .20),
            'Heavy carpet on concrete, common handbook values.'),
    acoustic_foam=((.11, .30, .91, 1, .99, 1), (.05, .05, .10, .20, .40, .60),
                   'Wedge foam of 51 mm, published ASTM C423 test. The test gave 1.05 at 1000 Hz, stored as 1.'),
    heavy_drapery=((.14, .35, .55, .72, .70, .65), (.05, .10, .20, .30, .40, .50),
                   'Molleton curtain, 18 oz per square yard, common handbook values.'),
    plaster=((.013, .015, .02, .03, .04, .05), _SMOOTH, 'Smooth plaster on tile or brick, common handbook values.'))


@lru_cache(maxsize=1)
def _definitions():
    file = obj(dict(path=PATH, sha256=SHA, bytes=integer(1, LIMITS['file_bytes'])))

    def described(schema, meaning):
        return dict(schema, description=meaning)

    def number(low, high, meaning):
        return dict(type='number', minimum=low, maximum=high, description=meaning)

    def vector(low, high, meaning):
        return described(arr(dict(type='number', minimum=low, maximum=high), 3, 3), meaning)

    def bands(high, meaning):
        size = len(BANDS_HZ)
        return described(arr(dict(type='number', minimum=0, maximum=high), size, size),
                         meaning + ' One number for each of bands_hz.')

    def link(meaning):
        return described(obj(dict(path=PATH, sha256=SHA, bytes=integer(1, LIMITS['record_bytes']))), meaning)

    def document(kind, fields):
        fields = dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': kind}, id=ID, version=SEMVER,
                      conventions={'const': CONVENTIONS[kind]}, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        extensions = arr(obj(dict(namespace=ID, payload=file)), 0, LIMITS['extensions'])
        return obj(dict(fields, extensions=extensions), fields)

    position = vector(-1e6, 1e6, 'x, y and z in the coordinates of the room.')
    material = obj(dict(
        id=ID, absorption=bands(1, 'Share of the arriving energy that does not come back into the room.'),
        scattering=bands(1, 'Share of the energy that does come back that leaves the mirror direction.'),
        source=dict(type='string', minLength=1, maxLength=512,
                    description='Where the numbers come from, for a person to read.')))
    geometry = obj(dict(
        type=described(enum(*GEOMETRIES), 'shoebox is entered by hand. scene3d_enclosure uses the inner faces of '
                       'the Scene3D room.'),
        min_corner_m=vector(-1e6, 1e6, 'Inner corner with the smallest room x, y and z; also the Scene3D yaw pivot.'),
        size_m=vector(SMALLEST_SIDE_M, LIMITS['side_m'],
                      'Distances between opposite inner faces along room x, y and z. At least one side must be at '
                      f'most {LIMITS["shortest_side_m"]} m.'),
        scene=described(nullable(obj(dict(
            file=file, node_ids=arr(ID, 1, LIMITS['enclosure_nodes']),
            turn_deg=number(-180, 180, 'Room-to-Scene3D yaw about +Y at min_corner_m, turning +Z toward +X.')))),
                        'The scene and the nodes that enclose the room. Null for a shoebox.')))
    air = obj(dict(
        temperature_c=number(-20, 50, 'Degrees Celsius. The speed of sound does not follow it.'),
        relative_humidity_percent=number(10, 100, 'Relative humidity.'),
        pressure_kpa=number(50, 120, 'Air pressure. 101.325 at sea level.')))
    return {
        TABLE: document(TABLE, dict(materials=arr(material, 1, LIMITS['materials']))),
        ROOM: document(ROOM, dict(
            geometry=geometry, material_table=link('The acoustic-material-table that has the materials.'),
            surfaces=described(obj({name: ID for name in SURFACES}), 'The material of each side of the box.'),
            air=described(nullable(air), 'Loss in the air by ISO 9613-1. Null for no loss.'),
            source=obj(dict(position_m=position)),
            listener=obj(dict(
                position_m=position, forward=vector(-1, 1, 'Unit direction the listener faces, in room coordinates.'),
                up=vector(-1, 1, 'Unit direction to the top of the head, in room coordinates, perpendicular to forward.'))),
            reflection_order=described(integer(1, LIMITS['reflection_order']),
                                       'Most mirror reflections of one path from the image sources.'),
            ray_count=described(integer(0, LIMITS['ray_count']), 'Random rays for the late tail. 0 for no tail.'),
            seed=described(integer(0, 2 ** 32 - 1), 'The only source of randomness.'))),
        IMPULSE: document(IMPULSE, dict(
            room=link('The acoustic-room-spec that this response belongs to.'),
            sample_rate=dict(type='integer', enum=list(SAMPLE_RATES)),
            duration_s=number(.001, LIMITS['duration_s'], 'Length of the response, from the moment of emission.'),
            output_mode=enum(*OUTPUT_MODES),
            channels=described(arr(enum(*dict.fromkeys(sum(OUTPUT_MODES.values(), ()))), 1, 4),
                               'The channels of output_mode, in file order.'),
            sample_format=enum(*SAMPLE_FORMATS),
            peak_dbfs=described(nullable(dict(type='number', minimum=-60, maximum=0)),
                                'Level of the largest sample of all channels. Null keeps the true pressure.'),
            predicted_rt60=obj(dict(
                sabine_s=bands(LIMITS['rt60_s'], 'Reverberation time after Sabine, in seconds.'),
                eyring_s=bands(LIMITS['rt60_s'], 'Reverberation time after Eyring, in seconds.'))),
            wav_ref=described(nullable(file), 'The finished WAV, with space for all frames and a header. Null before it is made.'),
            applied_gain_db=described(nullable(dict(type='number', minimum=-200, maximum=200)),
                                      'What was added to the true pressure for wav_ref. Null without one.')))}


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Hatch {kind} v1',
        'description': 'Structural validation only; runtime checks positions, directions, names, times and files.',
        **deepcopy(document)} for kind, document in _definitions().items()}


def standard_materials():
    """Return a fresh acoustic-material-table with the seven standard surfaces."""
    return dict(schema_version=1, kind=TABLE, id='standard-materials', version='1.0.0',
                conventions=deepcopy(CONVENTIONS[TABLE]),
                materials=[dict(id=name, absorption=list(absorption), scattering=list(scattering),
                                source=source + ' Scattering is an estimate.')
                           for name, (absorption, scattering, source) in _STANDARD.items()])


def file_references(value):
    """Return (location, record) for each file a structurally valid document declares."""
    files = [('/' + name, value.get(name)) for name in ('material_table', 'room', 'wav_ref')]
    if value['kind'] == ROOM and value['geometry']['scene'] is not None:
        files.append(('/geometry/scene/file', value['geometry']['scene']['file']))
    files += [(f'/extensions/{index}/payload', item['payload'])
              for index, item in enumerate(value.get('extensions', []))]
    return [(where, item) for where, item in files if item is not None]


class AcousticJsonFloat(float):
    """Keep the decimal spelling for exact range checks and frame/arrival rounding."""

    def __new__(cls, token):
        value = super().__new__(cls, token)
        value.decimal_token = token
        return value


def _decimal_token(value):
    return value.decimal_token if isinstance(value, AcousticJsonFloat) else str(value)


def _decimal_order(token):
    """Return a canonical (sign, scale, digits) key for a finite decimal string without expanding huge exponents."""
    text = token.strip()
    negative = text.startswith('-')
    if negative or text.startswith('+'):
        text = text[1:]
    mantissa, _, exponent = text.lower().partition('e')
    whole, _, fraction = mantissa.partition('.')
    raw = whole + fraction
    stripped = raw.lstrip('0')
    if not stripped:
        return 0, 0, ''
    digits = stripped.rstrip('0')
    shift = len(whole) - (len(raw) - len(stripped)) - 1
    if exponent:
        # Add the shift to the exponent itself. This costs only as many digits
        # as were written, even when two distinct tiny values both round to zero.
        context = Context(prec=len(exponent) + 10, Emax=LIMITS['record_bytes'] + 10)
        scale = context.add(Decimal(exponent), shift)
    else:
        scale = shift
    return (-1 if negative else 1), scale, digits


def _compare_number(left, right):
    if not isinstance(left, AcousticJsonFloat) and not isinstance(right, AcousticJsonFloat):
        return -1 if left < right else (1 if left > right else 0)
    left_sign, left_scale, left_digits = _decimal_order(_decimal_token(left))
    right_sign, right_scale, right_digits = _decimal_order(_decimal_token(right))
    if left_sign != right_sign:
        return -1 if left_sign < right_sign else 1
    if left_sign == 0:
        return 0
    if (left_scale, left_digits) == (right_scale, right_digits):
        return 0
    smaller = (left_scale, left_digits) < (right_scale, right_digits)
    if left_sign > 0:
        return -1 if smaller else 1
    return 1 if smaller else -1


def _equal_json(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return _compare_number(left, right) == 0
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_equal_json(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal_json(left[k], right[k]) for k in left)
    return type(left) is type(right) and left == right


def _log_reflection(absorption):
    """Keep the exact decimal complement near 1 even when binary rounding or underflow would distort it."""
    if isinstance(absorption, AcousticJsonFloat) and absorption >= .5:
        _, scale, digits = _decimal_order(absorption.decimal_token)
        if scale != -1:
            return -math.inf
        # Each leading nine divides the remaining reflection by ten. The tail starts below .9.
        nines = len(digits) - len(digits.lstrip('9'))
        tail = float('0.' + digits[nines:nines + 20])
        return math.log1p(-tail) - nines * math.log(10)
    return math.log1p(-absorption) if absorption < 1 else -math.inf


def sample_count(duration_s, sample_rate):
    """Round a decimal duration to the nearest frame, with an exact half rounded up."""
    seconds = Decimal(_decimal_token(duration_s))
    # Keep even long JSON decimals exact through multiplication, independent of the caller's decimal context.
    precision = len(seconds.as_tuple().digits) + len(str(sample_rate))
    with localcontext(Context(prec=precision, rounding=ROUND_HALF_UP)):
        return int((seconds * sample_rate).to_integral_value())


def room_coordinates(geometry, scene_vector, *, direction=False):
    """Convert a Scene3D position or direction to the enclosure frame of a valid geometry."""
    if geometry['scene'] is None:
        return tuple(scene_vector)
    pivot = (0, 0, 0) if direction else geometry['min_corner_m']
    x, y, z = (value - origin for value, origin in zip(scene_vector, pivot))
    yaw = math.radians(geometry['scene']['turn_deg'])
    cosine, sine = math.cos(yaw), math.sin(yaw)
    room_x = pivot[0] + cosine * x - sine * z
    room_z = pivot[2] + sine * x + cosine * z
    if direction:
        # Yaw preserves horizontal length. Bound roundoff near the axes so
        # a unit direction cannot rotate one float past the schema's ±1.
        radius = math.hypot(x, z)
        room_x = min(max(room_x, -radius), radius)
        room_z = min(max(room_z, -radius), radius)
    return room_x, pivot[1] + y, room_z


def air_attenuation_db_per_m(air):
    """Return the loss in air for each band after ISO 9613-1, at the nominal center frequency."""
    if air is None:
        return [0.] * len(BANDS_HZ)
    kelvin = air['temperature_c'] + 273.15
    warmth, pressure = kelvin / 293.15, air['pressure_kpa'] / 101.325
    # Molar concentration of water vapor in percent; 273.16 K is the triple point.
    water = air['relative_humidity_percent'] * 10 ** (4.6151 - 6.8346 * (273.16 / kelvin) ** 1.261) / pressure
    oxygen_hz = pressure * (24 + 4.04e4 * water * (.02 + water) / (.391 + water))
    nitrogen_hz = pressure * warmth ** -.5 * (9 + 280 * water * math.exp(-4.170 * (warmth ** (-1 / 3) - 1)))
    return [8.686 * hz ** 2 * (1.84e-11 / pressure * warmth ** .5 + warmth ** -2.5 * (
        .01275 * math.exp(-2239.1 / kelvin) / (oxygen_hz + hz ** 2 / oxygen_hz)
        + .1068 * math.exp(-3352 / kelvin) / (nitrogen_hz + hz ** 2 / nitrogen_hz))) for hz in BANDS_HZ]


def predicted_rt60(room, table):
    """Return sabine_s and eyring_s for a valid room and its table: the time to fall by 60 dB in each band.

    Both assume that sound fills the room evenly. A band without any loss gives infinity.
    """
    materials = {item['id']: item['absorption'] for item in table['materials']}
    width, height, depth = room['geometry']['size_m']
    areas = dict(x=height * depth, y=width * depth, z=width * height)
    total = 2 * math.fsum(areas.values())
    # Sound meets a wall c * total / (4 * volume) times a second, and 60 dB are 6 * ln(10) in energy.
    scale = 24 * math.log(10) / SPEED_OF_SOUND_M_S * width * height * depth

    def seconds(area):
        return scale / area if area > 0 else math.inf

    result = dict(sabine_s=[], eyring_s=[])
    for band, loss_db in enumerate(air_attenuation_db_per_m(room['air'])):
        absorbed = math.fsum(areas[name[0]] * materials[room['surfaces'][name]][band] for name in SURFACES)
        mean = absorbed / total
        air_area = 4 * width * height * depth * loss_db * math.log(10) / 10
        result['sabine_s'].append(seconds(absorbed + air_area))
        if mean < .5:
            eyring = seconds(-total * math.log1p(-mean) + air_area)
        else:
            # Sum area-weighted reflections relative to the largest term to avoid underflow.
            logs = [math.log(areas[name[0]] / total) + _log_reflection(materials[room['surfaces'][name]][band])
                    for name in SURFACES]
            largest = max(logs)
            if largest == -math.inf:
                eyring = 0.
            else:
                log_ratio = largest + math.log(math.fsum(math.exp(term - largest) for term in logs))
                eyring = seconds(-total * log_ratio + air_area)
        result['eyring_s'].append(eyring)
    return result


def _check(condition, code, message, where, **details):
    require(condition, 'ACOUSTIC_' + code, message, asset=where, stage=STAGE, **details)


def _unique(items, message, where):
    seen = set()
    for index, item in enumerate(items):
        _check(item not in seen, 'DUPLICATE', message, where.format(index))
        seen.add(item)


def _cross(left, right):
    x, y, z = left
    a, b, c = right
    return y * c - z * b, z * a - x * c, x * b - y * a


def _table(value):
    _unique([item['id'] for item in value['materials']], 'Two materials have the same id.', '/materials/{}/id')


def _decimal_vector(vector, where):
    # Bound the work even if a tiny JSON token has an enormous negative exponent.
    tokens = map(_decimal_token, vector)
    try:
        values = tuple(Context(prec=len(t), Emin=-LIMITS['record_bytes'], traps=[Inexact]).create_decimal(t)
                       for t in tokens)
    except Inexact:
        raise RigError('ACOUSTIC_LIMIT', 'Coordinate precision exceeds the record budget.',
                       stage=STAGE, asset=where) from None
    return tuple(v if v else Decimal(0) for v in values)


def _geometry_context(*vectors):
    # Products need twice the fractional places. Coordinates and twice the
    # sample rate are at most 10^6, so 30 integer digits cover scaled squares.
    places = max(0, *(-v.as_tuple().exponent for vector in vectors for v in vector))
    return localcontext(Context(prec=30 + 2 * places, Emin=-30 - 2 * places))


def _decimal_offset(room, prefix=''):
    source, listener = (_decimal_vector(room[name]['position_m'], f'{prefix}/{name}/position_m')
                        for name in ('source', 'listener'))
    with _geometry_context(source, listener):
        return tuple(a - b for a, b in zip(source, listener))


def _check_distance(delta, minimum, message, where):
    with _geometry_context(delta):
        _check(sum(d * d for d in delta) >= Decimal(str(minimum)) ** 2, 'POSITION', message, where,
               expected=dict(minimum_distance_m=minimum), observed=math.hypot(*delta))


def _center_arrival_fits(delta, frames, rate):
    with _geometry_context(delta):
        # A tie at frames - 1/2 rounds to the first missing frame. Compare
        # squares to avoid rounding the square root or the propagation time.
        squared = sum(d * d for d in delta)
        return squared * (2 * rate) ** 2 < ((2 * frames - 1) * int(SPEED_OF_SOUND_M_S)) ** 2


def _room(value):
    geometry = value['geometry']
    _check((geometry['type'] == ENCLOSURE) == (geometry['scene'] is not None), 'GEOMETRY',
           'A scene3d_enclosure needs its scene; a shoebox has none, so it must be null.', '/geometry/scene')
    if geometry['scene'] is not None:
        _unique(geometry['scene']['node_ids'], 'A node encloses the room only once.', '/geometry/scene/node_ids/{}')
    size = geometry['size_m']
    _check(any(_compare_number(side, LIMITS['shortest_side_m']) <= 0 for side in size), 'GEOMETRY',
           f'At least one side of the room must be at most {LIMITS["shortest_side_m"]} m.', '/geometry/size_m',
           expected=dict(maximum_shortest_side_m=LIMITS['shortest_side_m']), observed=min(size))
    corner = _decimal_vector(geometry['min_corner_m'], '/geometry/min_corner_m')
    sides = _decimal_vector(size, '/geometry/size_m')
    clearance = Decimal(str(CLEARANCE_M))
    for name in ('source', 'listener'):
        place = f'/{name}/position_m'
        position = _decimal_vector(value[name]['position_m'], place)
        with _geometry_context(corner, sides, position):
            for axis, (start, side, here) in enumerate(zip(corner, sides, position)):
                low, high = start + clearance, start + side - clearance
                _check(low <= here <= high, 'OUTSIDE',
                       'This position is outside the room or too close to a wall.', f'{place}/{axis}',
                       expected=dict(minimum=float(low), maximum=float(high)), observed=float(here))
    _check_distance(_decimal_offset(value), CLEARANCE_M, 'The source is too close to the listener.',
                    '/source/position_m')
    forward, up = (_decimal_vector(value['listener'][name], '/listener/' + name) for name in ('forward', 'up'))
    tolerance = Decimal(str(UNIT_TOLERANCE))
    with _geometry_context(forward, up):
        for name, vector in (('forward', forward), ('up', up)):
            squared = sum(d * d for d in vector)
            _check((1 - tolerance) ** 2 <= squared <= (1 + tolerance) ** 2, 'DIRECTION',
                   'A direction must have length 1.', '/listener/' + name, expected=1, observed=math.hypot(*vector))
        _check(abs(sum(a * b for a, b in zip(forward, up))) <= tolerance, 'DIRECTION',
               'up must be at a right angle to forward.', '/listener/up')


def _impulse(value):
    _check(value['channels'] == list(OUTPUT_MODES[value['output_mode']]), 'CHANNELS',
           'These are not the channels of output_mode, or not in file order.', '/channels',
           expected=list(OUTPUT_MODES[value['output_mode']]))
    times = value['predicted_rt60']
    for band, (sabine, eyring) in enumerate(zip(times['sabine_s'], times['eyring_s'])):
        _check(_compare_number(eyring, sabine) <= 0, 'RT60', 'The time after Eyring never exceeds the one after Sabine.',
               f'/predicted_rt60/eyring_s/{band}', expected=dict(maximum=sabine), observed=eyring)
    _check(value['sample_format'] != 'int16' or value['peak_dbfs'] is not None, 'LEVEL',
           'int16 cannot hold a pressure above 1, so it needs peak_dbfs.', '/peak_dbfs')
    gain = value['applied_gain_db']
    _check((gain is None) == (value['wav_ref'] is None), 'LEVEL',
           'applied_gain_db belongs to a finished file: both are null or none is.', '/applied_gain_db')
    _check(gain is None or value['peak_dbfs'] is not None or _compare_number(gain, 0) == 0, 'LEVEL',
           'Without peak_dbfs the file keeps the true pressure, so the gain is 0.', '/applied_gain_db', expected=0,
           observed=gain)
    wav = value['wav_ref']
    if wav is not None:
        frames = sample_count(value['duration_s'], value['sample_rate'])
        minimum = WAV_HEADER_MIN_BYTES + frames * len(value['channels']) * SAMPLE_BYTES[value['sample_format']]
        _check(wav['bytes'] >= minimum, 'WAV_SIZE', 'The WAV is too small to hold its declared samples and a header.',
               '/wav_ref/bytes', expected=dict(minimum=minimum), observed=wav['bytes'])


_SEMANTICS = {TABLE: _table, ROOM: _room, IMPULSE: _impulse}


def check_room(room, table):
    """Check a valid room against the valid table it names; return predicted_rt60."""
    known = {item['id'] for item in table['materials']}
    for name in SURFACES:
        _check(room['surfaces'][name] in known, 'MATERIAL', 'The material table has no material with this id.',
               '/surfaces/' + name)
    result = predicted_rt60(room, table)
    for band, seconds in enumerate(result['sabine_s']):
        _check(seconds <= LIMITS['rt60_s'], 'RT60', 'Almost nothing in this room absorbs sound in one of the bands, '
               'so it would never fall silent.', '/surfaces', expected=dict(maximum_rt60_s=LIMITS['rt60_s']),
               observed=dict(band_hz=BANDS_HZ[band]))
    return result


def check_impulse(impulse, room, table):
    """Check a valid room impulse response record against its valid room and table."""
    for name, times in check_room(room, table).items():
        for band, (stated, found) in enumerate(zip(impulse['predicted_rt60'][name], times)):
            tolerance = max(RT60_TOLERANCE * found, RT60_TOLERANCE_S)
            _check(_compare_number(stated, found - tolerance) >= 0 and
                   _compare_number(stated, found + tolerance) <= 0, 'RT60',
                   'This is not the time that follows from the room.', f'/predicted_rt60/{name}/{band}',
                   expected=found, observed=stated)
    delta = _decimal_offset(room, '/room#')
    delay = _last_direct_distance(delta, room['listener'], impulse['output_mode']) / SPEED_OF_SOUND_M_S
    rate = impulse['sample_rate']
    frames = sample_count(impulse['duration_s'], rate)
    if impulse['output_mode'] == 'binaural_hrtf':
        fits = math.floor(delay * rate + .5) < frames
    else:
        fits = _center_arrival_fits(delta, frames, rate)
    _check(fits, 'DURATION',
           'The response ends before all direct arrivals fit.', '/duration_s',
           expected=dict(above=delay), observed=impulse['duration_s'])


def _last_direct_distance(delta, listener, mode):
    offset = tuple(float(value) for value in delta)
    distance = math.hypot(*offset)
    if mode != 'binaural_hrtf':
        return distance
    _check_distance(delta, BINAURAL_CLEARANCE_M, 'The source is too close to the binaural head.',
                    '/room#/source/position_m')
    right = _cross(listener['forward'], listener['up'])
    # The farther ear always lies in shadow. atan2 retains a small off-axis
    # angle even when the normalized dot product rounds to exactly -1.
    projection = math.fsum(a * b for a, b in zip(offset, right))
    angle = math.atan2(math.hypot(*_cross(offset, right)), -abs(projection))
    tangent_angle = math.acos(HEAD_RADIUS_M / distance)
    return math.sqrt(distance ** 2 - HEAD_RADIUS_M ** 2) + HEAD_RADIUS_M * (angle - tangent_angle)


def _schema_check(value, kind):
    try:
        from jsonschema import Draft202012Validator, ValidationError, validators
    except ImportError as exc:
        raise RigError('ACOUSTIC_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    # JSON Schema calls 48000.0 an integer, but a consumer cannot count with it. Decimals do not mix with floats.
    strict = Draft202012Validator.TYPE_CHECKER.redefine_many(dict(
        integer=lambda checker, item: type(item) is int,
        number=lambda checker, item: isinstance(item, (int, float)) and not isinstance(item, bool)))

    def minimum(validator, low, instance, schema):
        if validator.is_type(instance, 'number') and _compare_number(instance, low) < 0:
            yield ValidationError('Value is below the minimum.')

    def maximum(validator, high, instance, schema):
        if validator.is_type(instance, 'number') and _compare_number(instance, high) > 0:
            yield ValidationError('Value is above the maximum.')

    def const(validator, expected, instance, schema):
        if not _equal_json(instance, expected):
            yield ValidationError('Value does not match the constant.')

    def enum_validator(validator, options, instance, schema):
        if not any(_equal_json(instance, option) for option in options):
            yield ValidationError('Value is not one of the allowed choices.')

    validator = validators.extend(
        Draft202012Validator,
        validators=dict(minimum=minimum, maximum=maximum, const=const, enum=enum_validator),
        type_checker=strict)(schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('ACOUSTIC_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from exc
    if error is None:
        return
    while error.validator == 'anyOf':  # Only nullable fields use it, and the value is not null.
        error = next(item for item in error.context if item.schema_path[0] == 0)
    # Library messages repeat the rejected value or field name, which may be a local path.
    # Every name used here comes from the schema.
    message, expected = 'This value is not valid here.', {error.validator: error.validator_value}
    if error.validator == 'required':
        message = 'This object lacks a required field.'
        expected = dict(required=[name for name in error.validator_value if name not in error.instance])
    elif error.validator == 'additionalProperties':
        message, expected = 'This object has an unknown field.', dict(properties=list(error.schema['properties']))
    elif error.validator == 'pattern':
        expected = None  # A long expression would not help.
    raise RigError('ACOUSTIC_SCHEMA', message, stage=STAGE,
                   asset='/' + '/'.join(map(str, error.absolute_path)), expected=expected)


def declare_file(files, item, where):
    """Register one portable declaration, retaining the first location of each distinct file."""
    key = item['path'].casefold()
    # A file on one system cannot also be a directory on another.
    _check(not any(key.startswith(other + '/') or other.startswith(key + '/') for other in files),
           'PATH', 'A name is used for both a file and a directory.', where)
    _, first = files.setdefault(key, (where, item))
    _check(first == item, 'PATH', 'Two records disagree about one file, or their paths differ only in case.', where)
    return key


def check_file_budget(files):
    total = sum(item['bytes'] for _, item in files.values())
    _check(total <= LIMITS['total_bytes'], 'LIMIT', 'The declared files are too large together.', '/',
           expected=LIMITS['total_bytes'], observed=total)


def _files(value):
    files = {}
    for where, item in file_references(value):
        try:
            path = portable_path(item['path'])
            # Windows ignores spaces before the extension when matching device names.
            for part in path.parts:
                stem, dot, extension = part.partition('.')
                if stem.endswith(' '):
                    portable_path(stem.rstrip(' ') + dot + extension)
            portable_name(item['path'])  # Also refuses names that are not valid UTF-8.
        except ValueError:
            raise RigError('ACOUSTIC_PATH', 'Use a relative path that is portable to every system.', stage=STAGE,
                           asset=where) from None
        declare_file(files, item, where)
    check_file_budget(files)


def validate_contract(value):
    """Validate strict shape and internal consistency; never read a file, trace a ray or make sound."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'ACOUSTIC_KIND', 'Expected one of the three acoustic record kinds.', stage=STAGE,
            expected=list(KINDS))
    _schema_check(value, kind)
    _SEMANTICS[kind](value)
    _files(value)
    return value
