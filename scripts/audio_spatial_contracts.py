"""Beat grid, 3D sound scene and ambient soundscape v1 contracts; importing them loads only the standard library.

Validation checks shape, bounds and internal consistency. It opens no sound, finds no beat
and mixes nothing. Silent video has no part in these records and stays without audio.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import math

from camera3d_contracts import ID, PATH, SHA, VERSION as SEMVER, arr, enum, integer, nullable, obj, portable_path
from rig_errors import RigError, finite_json, require

VERSION = '1.0.0'
STAGE = 'audio-spatial'
BEAT_GRID, SCENE, SOUNDSCAPE = KINDS = ('audio-beat-grid', 'spatial-audio-scene', 'ambient-soundscape-spec')
# The usual rates within the 8000 to 192000 Hz that the 2D production mixer accepts.
SAMPLE_RATES = (8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 176400, 192000)
TEMPO_SOURCES = ('detected', 'authored')
SNAP_POLICIES = ('nearest', 'next_downbeat')
# The channels of each output, in file order. Ambisonics is first order, ACN order, SN3D.
OUTPUT_MODES = {'binaural_hrtf': ('left', 'right'), 'stereo_vbap': ('left', 'right'),
                'ambisonics_foa': ('W', 'Y', 'Z', 'X')}
# Ambisonic axes in terms of the listener. The listener's right is forward x up.
AMBISONIC_AXES = {'X': 'forward', 'Y': 'left', 'Z': 'up'}
SPEED_OF_SOUND_M_S = 343.0
HEAD_RADIUS_M = .0875
# What air_absorption 1 means: about the loss in air at 20 degrees Celsius and 70 % humidity.
AIR_REFERENCE_HZ = 4000
AIR_LOSS_DB_PER_M = .023
BEDS = ('wind', 'rain', 'room_tone', 'ocean_surf')
NOISE_COLORS = ('white', 'pink', 'brown')
SAMPLE_FORMATS = ('int16', 'float32')
# 60000 beats are an hour at the highest tempo, and 512 MiB is the largest WAV of the 2D mixer.
LIMITS = dict(seconds=3600, beats=60000, trajectory_keys=10000, emitters=64, layers=16, extensions=32,
              turn_deg=179, file_bytes=512 * 1024 ** 2, total_bytes=1024 ** 3)
TEMPO_SLACK = .05
UNIT_TOLERANCE = 1e-6


@lru_cache(maxsize=1)
def _definitions():
    file = obj(dict(path=PATH, sha256=SHA, bytes=integer(1, LIMITS['file_bytes'])))

    def number(low, high):
        return dict(type='number', minimum=low, maximum=high)

    def choice(*values):
        return dict(type='integer', enum=list(values))

    second, position = number(0, LIMITS['seconds']), arr(number(-1e6, 1e6), 3, 3)
    length, axis = number(.001, LIMITS['seconds']), arr(number(-1, 1), 3, 3)
    level, frequency = number(-120, 0), number(.001, max(SAMPLE_RATES) / 2)

    def trajectory(**fields):
        return arr(obj(dict(time_s=second, position_m=position, **fields)), 1, LIMITS['trajectory_keys'])

    def document(kind, fields):
        fields = dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': kind}, id=ID, version=SEMVER,
                      sample_rate=choice(*SAMPLE_RATES), **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        return obj(dict(fields, extensions=arr(obj(dict(namespace=ID, payload=file)), 0, LIMITS['extensions'])),
                   fields)

    return {
        BEAT_GRID: document(BEAT_GRID, dict(
            wav_ref=nullable(file), tempo_source=enum(*TEMPO_SOURCES), bpm=number(1, 1000),
            time_signature=obj(dict(numerator=integer(1, 64), denominator=choice(1, 2, 4, 8, 16, 32))),
            beat_times_s=arr(second, 1, LIMITS['beats']),
            downbeats=arr(integer(0, LIMITS['beats'] - 1), 0, LIMITS['beats']),
            snap_policy=enum(*SNAP_POLICIES))),
        SCENE: document(SCENE, dict(
            duration_s=length, output_mode=enum(*OUTPUT_MODES),
            listener=obj(dict(trajectory=trajectory(forward=axis, up=axis))),
            emitters=arr(obj(dict(
                id=ID, wav_ref=file, start_s=second, gain_db=number(-120, 24),
                # A floor instead of "above zero", so that dividing by the distance cannot overflow.
                ref_distance_m=number(1e-6, 1e6), rolloff=number(0, 10), air_absorption=number(0, 100),
                doppler_scale=number(0, 10), trajectory=trajectory())), 1, LIMITS['emitters']))),
        SOUNDSCAPE: document(SOUNDSCAPE, dict(
            channels=choice(1, 2), sample_format=enum(*SAMPLE_FORMATS), seed=integer(0, 2 ** 32 - 1),
            duration_s=length, loop_crossfade_s=length,
            layers=arr(obj(dict(
                id=ID, bed=enum(*BEDS), level_dbfs=level, noise_color=enum(*NOISE_COLORS),
                low_cut_hz=nullable(frequency), high_cut_hz=nullable(frequency),
                swell=nullable(obj(dict(rate_hz=number(1e-6, 100),
                                        depth=dict(type='number', exclusiveMinimum=0, maximum=1)))),
                droplets_per_s=nullable(number(.001, 10000)),
                tone=nullable(obj(dict(frequency_hz=frequency, level_dbfs=level))))), 1, LIMITS['layers'])))}


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Hatch {kind} v1',
        'description': 'Structural validation only; runtime checks order, tempo, directions, speeds and files.',
        **deepcopy(document)} for kind, document in _definitions().items()}


def file_references(value):
    """Return (location, record) for each file a structurally valid document declares."""
    files = [('/wav_ref', value.get('wav_ref'))]
    files += [(f'/emitters/{index}/wav_ref', item['wav_ref']) for index, item in enumerate(value.get('emitters', []))]
    files += [(f'/extensions/{index}/payload', item['payload'])
              for index, item in enumerate(value.get('extensions', []))]
    return [(where, item) for where, item in files if item is not None]


def _check(condition, code, message, where, **details):
    require(condition, 'AUDIO_SPATIAL_' + code, message, asset=where, stage=STAGE, **details)


def _increasing(values, where, message):
    for index, (before, after) in enumerate(zip(values, values[1:]), 1):
        _check(before < after, 'ORDER', message, where.format(index))


def _unique(items, where):
    seen = set()
    for index, item in enumerate(items):
        _check(item['id'] not in seen, 'DUPLICATE', 'Two entries of this list have the same id.',
               f'{where}/{index}/id')
        seen.add(item['id'])


def _beat_grid(value):
    times, downbeats = value['beat_times_s'], value['downbeats']
    _check(value['wav_ref'] is not None or value['tempo_source'] == 'authored', 'SOURCE',
           'A detected grid must name the WAV file it was detected in.', '/wav_ref')
    _increasing(times, '/beat_times_s/{}', 'Every beat must come after the one before it.')
    _increasing(downbeats, '/downbeats/{}', 'Downbeats must be in order, each one once.')
    _check(not downbeats or downbeats[-1] < len(times), 'ORDER',
           'A downbeat is a position in beat_times_s, counted from 0; there is no such beat.',
           f'/downbeats/{len(downbeats) - 1}', expected=dict(below=len(times)))
    _check(bool(downbeats) or value['snap_policy'] != 'next_downbeat', 'SNAP',
           'Snapping to the next downbeat needs at least one downbeat.', '/snap_policy')
    # The tempo may vary, so the grid only has to contain it. This catches half and double tempo.
    gaps = [after - before for before, after in zip(times, times[1:])]
    beat = 60 / value['bpm']
    _check(not gaps or min(gaps) * (1 - TEMPO_SLACK) <= beat <= max(gaps) * (1 + TEMPO_SLACK), 'TEMPO',
           'bpm must lie between the slowest and the fastest tempo of beat_times_s.', '/bpm')
    bars = [after - before for before, after in zip(downbeats, downbeats[1:])]
    _check(not bars or min(bars) <= value['time_signature']['numerator'] <= max(bars), 'BAR',
           'The beats per bar must lie between the shortest and the longest bar of downbeats.',
           '/time_signature/numerator')


def _keys(keys, duration, where):
    _increasing([key['time_s'] for key in keys], where + '/{}/time_s',
                'Every key must be later than the one before it.')
    _check(keys[-1]['time_s'] <= duration, 'TIME', 'The last key lies after the end of the scene.',
           f'{where}/{len(keys) - 1}/time_s')


def _dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def _cross(left, right):
    (a, b, c), (d, e, f) = left, right
    return b * f - c * e, c * d - a * f, a * e - b * d


def _velocities(keys, tag):
    """Return (time, tag, velocity from that time on); a position moves in a straight line between keys."""
    steps = [(before['time_s'], tag, [(end - start) / (after['time_s'] - before['time_s'])
                                      for start, end in zip(before['position_m'], after['position_m'])])
             for before, after in zip(keys, keys[1:])]
    return steps + [(keys[-1]['time_s'], tag, [0., 0., 0.])]


def _below_speed_of_sound(listener, emitter):
    """Compare the relative speed at every moment, because both can move at once."""
    current = [[0., 0., 0.], [0., 0., 0.]]
    steps = sorted(_velocities(listener, 0) + _velocities(emitter['trajectory'], 1), key=lambda step: step[0])
    for index, (time, tag, velocity) in enumerate(steps):
        current[tag] = velocity
        if index + 1 < len(steps) and steps[index + 1][0] == time:
            continue
        # A tiny gap between keys can overflow to infinity or NaN, which must not pass.
        if not math.dist(*current) * emitter['doppler_scale'] < SPEED_OF_SOUND_M_S:
            return False
    return True


def _scene(value):
    keys, where = value['listener']['trajectory'], '/listener/trajectory'
    _keys(keys, value['duration_s'], where)
    axes = []
    for index, key in enumerate(keys):
        forward, up = key['forward'], key['up']
        for name in ('forward', 'up'):
            _check(abs(_dot(key[name], key[name]) - 1) <= UNIT_TOLERANCE, 'DIRECTION',
                   'A direction must have length 1.', f'{where}/{index}/{name}')
        _check(abs(_dot(forward, up)) <= UNIT_TOLERANCE, 'DIRECTION', 'up must be at a right angle to forward.',
               f'{where}/{index}/up')
        axes.append((forward, up, _cross(forward, up)))
    # Half a turn between two keys could go either way around.
    limit = 1 + 2 * math.cos(math.radians(LIMITS['turn_deg']))
    for index, (before, after) in enumerate(zip(axes, axes[1:]), 1):
        _check(sum(map(_dot, before, after)) >= limit, 'TURN',
               'The listener turns too far between two keys to tell which way. Add a key in between.',
               f'{where}/{index}', expected=dict(maximum_deg=LIMITS['turn_deg']))
    _unique(value['emitters'], '/emitters')
    for index, emitter in enumerate(value['emitters']):
        place = f'/emitters/{index}'
        _check(emitter['start_s'] < value['duration_s'], 'TIME', 'The sound would start after the end of the scene.',
               place + '/start_s')
        _keys(emitter['trajectory'], value['duration_s'], place + '/trajectory')
        _check(emitter['doppler_scale'] == 0 or _below_speed_of_sound(keys, emitter), 'SPEED',
               'The emitter and the listener move at or above the speed of sound relative to each other. '
               'Correct the keys, lower doppler_scale or start a new scene at a cut.', place + '/trajectory',
               expected=dict(relative_speed_times_doppler_scale_below_m_s=SPEED_OF_SOUND_M_S))


def _soundscape(value):
    duration, half = value['duration_s'], value['sample_rate'] / 2
    _check(value['loop_crossfade_s'] <= duration, 'LOOP', 'The crossfade is longer than the loop.', '/loop_crossfade_s')
    _unique(value['layers'], '/layers')
    for index, layer in enumerate(value['layers']):
        place, low, high = f'/layers/{index}', layer['low_cut_hz'], layer['high_cut_hz']
        swell, swell_hz = layer['swell'], layer['swell'] and layer['swell']['rate_hz']
        tone_hz = layer['tone'] and layer['tone']['frequency_hz']
        for name, frequency in (('low_cut_hz', low), ('high_cut_hz', high), ('tone/frequency_hz', tone_hz)):
            _check(frequency is None or frequency < half, 'FREQUENCY',
                   'A frequency must be below half the sample rate.', f'{place}/{name}', expected=dict(below_hz=half))
        _check(low is None or high is None or low < high, 'FREQUENCY', 'low_cut_hz must be below high_cut_hz.',
               place + '/low_cut_hz')
        for name, rate in (('tone/frequency_hz', tone_hz), ('swell/rate_hz', swell_hz)):
            # A synthesizer rounds to whole cycles. The slack accepts 0.333 for a period of three seconds.
            _check(rate is None or rate * duration >= .99, 'LOOP',
                   'The loop is too short for one whole cycle, so it could not repeat without a jump.',
                   f'{place}/{name}')
        _check((layer['droplets_per_s'] is not None) == (layer['bed'] == 'rain'), 'LAYER',
               'Rain needs droplets_per_s; every other bed has none, so it must be null.', place + '/droplets_per_s')
        _check(swell is not None or layer['bed'] != 'ocean_surf', 'LAYER', 'Ocean surf needs a swell for its waves.',
               place + '/swell')


_SEMANTICS = {BEAT_GRID: _beat_grid, SCENE: _scene, SOUNDSCAPE: _soundscape}


def _schema_check(value, kind):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('AUDIO_SPATIAL_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    # JSON Schema calls 48000.0 an integer, but a consumer cannot use it as a sample rate or an index.
    strict = Draft202012Validator.TYPE_CHECKER.redefine('integer', lambda checker, item: type(item) is int)
    validator = validators.extend(Draft202012Validator, type_checker=strict)(schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('AUDIO_SPATIAL_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from exc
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
    raise RigError('AUDIO_SPATIAL_SCHEMA', message, stage=STAGE,
                   asset='/' + '/'.join(map(str, error.absolute_path)), expected=expected)


def validate_contract(value):
    """Validate strict shape and internal consistency; never read files or make sound."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'AUDIO_SPATIAL_KIND', 'Expected one of the three audio record kinds.', stage=STAGE,
            expected=list(KINDS))
    _schema_check(value, kind)
    _SEMANTICS[kind](value)
    files = {}
    for where, item in file_references(value):
        try:
            portable_path(item['path'])
        except ValueError:
            raise RigError('AUDIO_SPATIAL_PATH', 'Use a relative path that is portable to every system.', stage=STAGE,
                           asset=where) from None
        first = files.setdefault(item['path'].casefold(), item)
        _check(first == item, 'PATH', 'Two records disagree about one file, or their paths differ only in case.', where)
    total = sum(item['bytes'] for item in files.values())
    _check(total <= LIMITS['total_bytes'], 'LIMIT', 'The declared files are too large together.', '/',
           expected=LIMITS['total_bytes'], observed=total)
    return value
