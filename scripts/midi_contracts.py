"""MIDI sequence, synth patch and score arrangement v1 contracts; importing them loads only the standard library.

Validation checks shape, bounds and internal consistency. It reads no MIDI file and makes no
sound. Silent video has no part in these records and stays without audio.
"""
from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext
from fractions import Fraction
from functools import lru_cache
import math

from camera3d_contracts import ID, PATH, SHA, VERSION as SEMVER, arr, enum, integer, nullable, obj, portable_path
from rig_errors import RigError, finite_json, portable_name, require

VERSION = '1.0.0'
STAGE = 'midi'
SEQUENCE, PATCH, ARRANGEMENT = KINDS = ('midi-sequence-spec', 'synth-patch-spec', 'score-arrangement-spec')
# The record of issue #1066 that a sequence can follow. Only its kind is read here.
BEAT_GRID = 'audio-beat-grid'
MAX_EVENTS = 50_000
# The rates of the other audio records.
SAMPLE_RATES = (8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 176400, 192000)
SAMPLE_FORMATS = ('int16', 'float32')
DENOMINATORS = (1, 2, 4, 8, 16, 32)
ENGINES = ADDITIVE, FM, SUBTRACTIVE, STRING, DRUMS = (
    'additive', 'two_op_fm', 'subtractive_svf', 'karplus_strong', 'drum_kit')
WAVEFORMS = ('saw', 'square')
DRUM_SOUNDS = ('kick', 'snare', 'hihat')
OUTPUT_MODES = {'stereo': ('left', 'right')}
ENDINGS = LOOP, RING_OUT = ('loop', 'ring_out')
MIDDLE_C = 60
A4 = 69
MICROSECONDS = 60_000_000  # In a minute.
# A MIDI file counts at most 4 * 7 bits of ticks between two events.
LIMITS = dict(events=MAX_EVENTS, tracks=64, parts=64, length_ticks=0x0FFFFFFF, seconds=3600, partials=64,
              max_voices=32, name_characters=128, extensions=32, record_bytes=8 * 1024 ** 2,
              file_bytes=512 * 1024 ** 2, total_bytes=1024 ** 3)
# Tonics in the order of fifths, from seven flats to a major scale's seven sharps and on to A sharp minor.
TONICS = ('Cb', 'Gb', 'Db', 'Ab', 'Eb', 'Bb', 'F', 'C', 'G', 'D', 'A', 'E', 'B', 'F#', 'C#', 'G#', 'D#', 'A#')
# Semitones above the tonic, and how many sharps the signature has more than that of the major key.
SCALES = dict(major=((0, 2, 4, 5, 7, 9, 11), 0), minor=((0, 2, 3, 5, 7, 8, 10), -3),
              harmonic_minor=((0, 2, 3, 5, 7, 8, 11), -3), dorian=((0, 2, 3, 5, 7, 9, 10), -2),
              phrygian=((0, 1, 3, 5, 7, 8, 10), -4), lydian=((0, 2, 4, 6, 7, 9, 11), 1),
              mixolydian=((0, 2, 4, 5, 7, 9, 10), -1), major_pentatonic=((0, 2, 4, 7, 9), 0),
              minor_pentatonic=((0, 3, 5, 7, 10), -3))
FALL = math.log(1000)  # A fall of 60 dB.
# A voice that has to make room for a new note fades out in this time.
STOLEN_VOICE_FADE_S = .005
# Every record repeats its block, so a reader never has to guess what a number counts.
CONVENTIONS = {
    SEQUENCE: dict(time_zero='tick-0-is-second-0', tempo='quarter-notes-per-minute-as-whole-microseconds-per-quarter',
                   middle_c=MIDDLE_C, channels='0-to-15', programs='0-to-127', note_end='first-tick-after-the-note'),
    PATCH: dict(pitch='equal-temperament-with-a4-at-pitch-69', velocity='amplitude-is-(velocity/127)^(2*sensitivity)',
                envelope='straight-attack-then-60-dB-falls-that-end-on-time',
                voice_level='ideal-wave-between-minus-1-and-1'),
    ARRANGEMENT: dict(time_zero='sample-0-is-tick-0', level='1-is-full-scale',
                      pan='left-squared-plus-right-squared-is-the-voice-squared',
                      controllers_and_programs='not-applied-unless-a-field-says-otherwise')}


@lru_cache(maxsize=1)
def _definitions():
    file = obj(dict(path=PATH, sha256=SHA, bytes=integer(1, LIMITS['file_bytes'])))

    def described(schema, meaning):
        return dict(schema, description=meaning)

    def number(low, high, meaning):
        return dict(type='number', minimum=low, maximum=high, description=meaning)

    def whole(low, high, meaning):
        return dict(integer(low, high), description=meaning)

    def link(meaning):
        return described(obj(dict(path=PATH, sha256=SHA, bytes=integer(1, LIMITS['record_bytes']))), meaning)

    def document(kind, fields):
        conventions = {'const': CONVENTIONS[kind]}
        if kind == SEQUENCE:
            # Numeric equality in const alone accepts 60.0 and decimals rounded to 60.
            conventions['properties'] = {'middle_c': {'type': 'integer'}}
        fields = dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': kind}, id=ID, version=SEMVER,
                      conventions=conventions, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        extensions = arr(obj(dict(namespace=ID, payload=file)), 0, LIMITS['extensions'])
        return obj(dict(fields, extensions=extensions), fields)

    tick = whole(0, LIMITS['length_ticks'], 'Ticks from the start of the sequence.')
    channel = whole(0, 15, 'As in the file, counted from 0. Channel 10 of a device, the drums, is 9.')
    pitch = whole(0, 127, 'Middle C is 60, and each step is a semitone.')

    def events(meaning, minimum=0, **fields):
        return described(arr(obj(dict(tick=tick, **fields)), minimum, MAX_EVENTS), meaning)

    def seconds(low, high, meaning):
        return number(low, high, meaning + ' In seconds.')

    name = {'type': 'string', 'minLength': 1, 'maxLength': LIMITS['name_characters'],
            'not': {'pattern': r'[\u0000-\u001f\u007f-\u009f\u2028\u2029\ud800-\udfff]'}}
    track = obj(dict(
        id=ID, name=described(nullable(name), 'One line of Unicode text without control characters, or null.'),
        notes=events('Notes in the order of tick, then channel, then pitch.',
                     duration_ticks=whole(1, LIMITS['length_ticks'], 'Length of the note until it is released.'),
                     channel=channel, pitch=pitch,
                     velocity=whole(1, 127, 'How hard the note is struck. In MIDI, 0 would end a note.')),
        controls=events('Controller changes in the order of tick. They are kept, not applied.', channel=channel,
                        controller=whole(0, 119, 'Controller number. 120 to 127 are commands and not controllers.'),
                        value=whole(0, 127, 'The new value.')),
        programs=events('Program changes in the order of tick. They are kept and choose no patch.', channel=channel,
                        program=whole(0, 127, 'As in the file, counted from 0. Program 1 of a printed list is 0.'))))
    tempo = events('Tempo changes in the order of tick, the first one at tick 0.', 1,
                   bpm=number(4, 1000, 'Quarter notes per minute, whatever the time signature.'))
    meter = events('Time signatures in the order of tick, the first one at tick 0. Each one starts a bar.', 1,
                   numerator=whole(1, 64, 'Beats in a bar.'),
                   denominator=dict(type='integer', enum=list(DENOMINATORS),
                                    description='The note that is one beat: 4 for a quarter, 8 for an eighth.'))
    adsr = obj(dict(
        attack_s=seconds(.001, 4, 'From silence to full level.'),
        decay_s=seconds(.001, 20, 'From full level to the sustain level.'),
        sustain_level=number(0, 1, 'Share of full level, as amplitude, that is held until the note ends.'),
        release_s=seconds(.001, 10, 'From the end of the note to silence.')))
    ratio = 'Times the frequency of the note.'
    hertz = number(20, 20_000, 'In hertz.')
    drum = obj(dict(
        pitch=pitch, sound=enum(*DRUM_SOUNDS),
        tone=described(nullable(obj(dict(start_hz=hertz, end_hz=hertz,
                                         sweep_s=seconds(.001, 10, 'From start_hz to end_hz.')))),
                       'The falling tone of a kick or a snare. Null for a hihat, which is noise.'),
        decay_s=seconds(.01, 10, 'From the hit to silence, however long the note is.'),
        gain_db=number(-60, 0, 'Level of this sound within the kit.')))
    part = obj(dict(
        track=described(ID, 'The id of a track of the sequence.'),
        channel=described(nullable(integer(0, 15)), 'Only the notes on this channel, or null for the whole track.'),
        patch=link('The synth-patch-spec that plays these notes.'),
        gain_db=number(-120, 24, 'Added to the level of the voices.'),
        pan=number(-1, 1, '-1 is all left, 0 the middle and 1 all right, as the listener hears it.')))
    return {
        SEQUENCE: document(SEQUENCE, dict(
            ppqn=whole(48, 960, 'Ticks in a quarter note.'),
            length_ticks=whole(1, LIMITS['length_ticks'], 'Length of the piece, silence at the end included.'),
            tempo_events=tempo, time_signatures=meter,
            keys=events('Keys in the order of tick. Empty when no key is known. A key forbids no note.',
                        tonic=enum(*TONICS), scale=enum(*SCALES)),
            tracks=arr(track, 1, LIMITS['tracks']),
            beat_grid=described(nullable(obj(dict(
                file=link('The audio-beat-grid that this sequence follows.'),
                tick_0_s=number(-LIMITS['seconds'], LIMITS['seconds'],
                                'Where tick 0 lies in the time of the grid, in seconds.')))),
                'The beats of a recording that the sequence follows, or null.'))),
        PATCH: document(PATCH, dict(
            engine=described(enum(*ENGINES), 'The field of the same name holds its settings; the other four are null.'),
            max_voices=whole(1, LIMITS['max_voices'], 'Notes that one part can sound at once, releases included.'),
            velocity_sensitivity=number(0, 1, '0 plays every note at full level, 1 as sound banks for MIDI do.'),
            a4_hz=described(nullable(dict(type='number', minimum=380, maximum=480)),
                            'Frequency of pitch 69, usually 440. Null for a drum kit.'),
            envelope=described(nullable(adsr), 'Level of a note over time. Null for a drum kit.'),
            filter=described(nullable(obj(dict(
                cutoff_hz=number(20, 20_000, 'In hertz, the same for every note.'),
                resonance_q=number(.5, 20, 'Gain at the cutoff. 0.7071 gives no peak.')))),
                'Low-pass filter of subtractive_svf. Null for every other engine.'),
            additive=nullable(obj(dict(partials=arr(obj(dict(
                ratio=number(.125, 64, ratio),
                level=dict(type='number', exclusiveMinimum=0, maximum=1,
                           description='Amplitude next to the other partials.'))), 1, LIMITS['partials'])))),
            two_op_fm=nullable(obj(dict(
                modulator_ratio=number(.125, 32, ratio),
                modulation_index=number(0, 20, 'Largest shift of the phase, in radians.')))),
            subtractive_svf=nullable(obj(dict(waveform=enum(*WAVEFORMS)))),
            karplus_strong=nullable(obj(dict(
                ring_s=seconds(.05, 60, 'Longest time in which the fundamental of a held string falls by 60 dB.'),
                brightness=number(0, 1, '1 keeps overtones as long as the fundamental, 0 is the classic string.')))),
            drum_kit=nullable(obj(dict(drums=arr(drum, 1, 128)))))),
        ARRANGEMENT: document(ARRANGEMENT, dict(
            sequence=link('The midi-sequence-spec to play.'),
            parts=arr(part, 1, LIMITS['parts']),
            sample_rate=dict(type='integer', enum=list(SAMPLE_RATES)), sample_format=enum(*SAMPLE_FORMATS),
            output_mode=enum(*OUTPUT_MODES),
            ending=described(enum(*ENDINGS), 'loop wraps tails to the start. ring_out keeps the whole sequence '
                             'and every selected note’s full release or drum decay, even after voice stealing.'),
            peak_dbfs=described(nullable(dict(type='number', minimum=-60, maximum=0)),
                                'Level of the largest sample of both channels. Null leaves the level alone.'),
            seed=whole(0, 2 ** 32 - 1, 'The only source of randomness.')))}


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Hatch {kind} v1',
        'description': 'Structural validation only; runtime checks order, overlaps, bars, keys, engines and files.',
        **deepcopy(document)} for kind, document in _definitions().items()}


def file_references(value):
    """Return (location, record, kind) for each file a structurally valid document declares.

    kind is None for a file whose content has no meaning here.
    """
    files = []
    if value['kind'] == SEQUENCE and value['beat_grid'] is not None:
        files.append(('/beat_grid/file', value['beat_grid']['file'], BEAT_GRID))
    if value['kind'] == ARRANGEMENT:
        files.append(('/sequence', value['sequence'], SEQUENCE))
        files += [(f'/parts/{index}/patch', part['patch'], PATCH) for index, part in enumerate(value['parts'])]
    return files + [(f'/extensions/{index}/payload', item['payload'], None)
                    for index, item in enumerate(value.get('extensions', []))]


# Time


class MidiFloat(float):
    """Keep the JSON spelling for timing while supporting ordinary float arithmetic elsewhere."""

    __slots__ = ('token',)

    def __new__(cls, token):
        value = super().__new__(cls, token)
        value.token = token
        return value


def _decimal_token(value):
    return value.token if isinstance(value, MidiFloat) else str(value)


def _decimal(value):
    """Return an exact Decimal for comparing numbers, preserving MidiFloat JSON tokens."""
    if isinstance(value, MidiFloat):
        token = value.token
    elif type(value) is int:
        return Decimal(value)
    else:
        token = str(value)
    try:
        return Decimal(token)
    except InvalidOperation:
        # Finite JSON floats only overflow Decimal's exponent on extreme exponents:
        # all-zero mantissas are exact 0; non-zero mantissas underflow toward +-0.
        mantissa = token.lower().split('e', 1)[0]
        if not any(ch in '123456789' for ch in mantissa):
            return Decimal(0)
        return Decimal('-1e-1000') if token.startswith('-') else Decimal('1e-1000')


def tempo_microseconds(bpm):
    """Return the whole microseconds in a quarter note that a tempo stands for; a half rounds up."""
    token = _decimal_token(bpm)
    # Keep the sum exact, including all nine digits of twice the microseconds per minute.
    # Divide only once, discarding the remainder after adding half the denominator.
    with localcontext() as context:
        context.prec = len(token) + 9
        tempo = Decimal(token)
        return int((2 * MICROSECONDS + tempo) // (2 * tempo))


class Clock:
    """Turn the ticks of a valid sequence into seconds and samples, exactly and without adding up errors."""

    def __init__(self, sequence):
        self._ticks = [event['tick'] for event in sequence['tempo_events']]
        self._tempos = [tempo_microseconds(event['bpm']) for event in sequence['tempo_events']]
        self._second = sequence['ppqn'] * 1_000_000
        # Ticks times microseconds per quarter note stay whole numbers of any size.
        self._starts = [0]
        for before, after, tempo in zip(self._ticks, self._ticks[1:], self._tempos):
            self._starts.append(self._starts[-1] + (after - before) * tempo)

    def _units(self, tick):
        index = bisect_right(self._ticks, tick) - 1
        return self._starts[index] + (tick - self._ticks[index]) * self._tempos[index]

    def seconds(self, tick):
        """Return the time of a tick in seconds."""
        return self._units(tick) / self._second

    def sample(self, tick, sample_rate):
        """Return the sample nearest to a tick; a half rounds up."""
        return (2 * self._units(tick) * sample_rate + self._second) // (2 * self._second)


def sample_count(duration_s, sample_rate):
    """Return the whole number of samples nearest to a length; a half rounds up."""
    token = _decimal_token(duration_s)
    with localcontext() as context:
        context.prec = len(token) + len(str(sample_rate))
        samples = Decimal(token) * sample_rate
        return int(samples.to_integral_value(rounding=ROUND_HALF_UP))


def bar_starts(sequence):
    """Yield the tick of every bar line of a valid sequence. Every time signature starts a new bar."""
    signatures = sequence['time_signatures']
    ends = [item['tick'] for item in signatures[1:]] + [sequence['length_ticks']]
    for item, end in zip(signatures, ends):
        yield from range(item['tick'], end, item['numerator'] * 4 * sequence['ppqn'] // item['denominator'])


# Pitch and level


def note_frequency_hz(pitch, a4_hz=440.):
    """Return the frequency of a MIDI pitch in equal temperament."""
    return a4_hz * 2 ** ((pitch - A4) / 12)


def key_sharps(tonic, scale):
    """Return the sharps of a key signature, or minus the flats. A MIDI file has room for -7 to 7."""
    return TONICS.index(tonic) - TONICS.index('C') + SCALES[scale][1]


def scale_pitch_classes(tonic, scale):
    """Return the notes of a key as pitch modulo 12, the tonic first."""
    first = 7 * (TONICS.index(tonic) - TONICS.index('C'))
    return [(first + step) % 12 for step in SCALES[scale][0]]


def velocity_gain(velocity, sensitivity):
    """Return the amplitude of a velocity from 1 to 127."""
    return (velocity / 127) ** (2 * sensitivity)


def fall(share):
    """Return a fall from 1 to 0 that has the shape of a 60 dB decay and ends exactly at share 1."""
    return 1. if share <= 0 else 0. if share >= 1 else math.expm1(FALL * (1 - share)) / math.expm1(FALL)


def envelope_gain(envelope, held_s, time_s):
    """Return the amplitude of a note at a time after its start, when it is released after held_s."""
    if time_s < 0:
        return 0.
    now, sustain = min(time_s, held_s), envelope['sustain_level']
    if now < envelope['attack_s']:
        level = now / envelope['attack_s']
    else:
        level = sustain + (1 - sustain) * fall((now - envelope['attack_s']) / envelope['decay_s'])
    return level if time_s <= held_s else level * fall((time_s - held_s) / envelope['release_s'])


def pan_gains(pan):
    """Return the amplitude of left and right. Their squares add up to 1."""
    return math.sin((1 - pan) * math.pi / 4), math.sin((1 + pan) * math.pi / 4)


# Rules


def _check(condition, code, message, where, **details):
    require(condition, 'MIDI_' + code, message, asset=where, stage=STAGE, **details)


def _unique(items, message, where):
    seen = set()
    for index, item in enumerate(items):
        _check(item not in seen, 'DUPLICATE', message, where.format(index))
        seen.add(item)


def _ordered(events, length, where, strict):
    """Check that a list of events rises and ends within the sequence."""
    before = -1
    for index, event in enumerate(events):
        tick, place = event['tick'], f'{where}/{index}/tick'
        _check(before < tick or before == tick and not strict, 'ORDER', 'Events must be in the order of tick'
               + (', and only one of this list can be at a tick.' if strict else '.'), place,
               expected=dict(above=before) if strict else dict(minimum=before), observed=tick)
        before = tick
    _check(before <= length, 'LENGTH', 'This event lies after the end of the sequence.',
           f'{where}/{len(events) - 1}/tick', expected=dict(maximum=length), observed=before)


def _notes(notes, length, where):
    before, sounding = (-1, 0, 0), {}
    for index, note in enumerate(notes):
        place, key = f'{where}/{index}', (note['channel'], note['pitch'])
        order, end = (note['tick'], *key), note['tick'] + note['duration_ticks']
        # Without this, two equal notes would already overlap.
        _check(before <= order, 'ORDER', 'Notes must be in the order of tick, then channel, then pitch.', place)
        _check(sounding.get(key, 0) <= note['tick'], 'OVERLAP', 'The same note on the same channel is still held. '
               'A MIDI file could not tell which of the two ends.', place + '/tick',
               expected=dict(minimum=sounding.get(key, 0)), observed=note['tick'])
        _check(end <= length, 'LENGTH', 'This note ends after the end of the sequence.', place + '/duration_ticks',
               expected=dict(maximum=length - note['tick']), observed=note['duration_ticks'])
        before, sounding[key] = order, end


def _sequence(value):
    length, tracks = value['length_ticks'], value['tracks']
    lists = [value[name] for name in ('tempo_events', 'time_signatures', 'keys')]
    lists += [track[name] for track in tracks for name in ('notes', 'controls', 'programs')]
    count = sum(map(len, lists))
    _check(count <= MAX_EVENTS, 'LIMIT', 'The lists of this sequence hold too many events together.', '/',
           expected=dict(maximum=MAX_EVENTS), observed=count)
    for name in ('tempo_events', 'time_signatures'):
        _check(value[name][0]['tick'] == 0, 'START', 'The first entry must be at tick 0.', f'/{name}/0/tick',
               expected=0, observed=value[name][0]['tick'])
    for name in ('tempo_events', 'time_signatures', 'keys'):
        _ordered(value[name], length, '/' + name, True)
    for index, item in enumerate(value['time_signatures']):
        _check(4 * value['ppqn'] % item['denominator'] == 0, 'METER',
               'A beat of this time signature is not a whole number of ticks.', f'/time_signatures/{index}/denominator',
               expected=dict(divisor_of=4 * value['ppqn']), observed=item['denominator'])
    for index, key in enumerate(value['keys']):
        sharps = key_sharps(key['tonic'], key['scale'])
        _check(abs(sharps) <= 7, 'KEY', 'This key would need more than seven sharps or flats. Use its other name.',
               f'/keys/{index}/tonic', expected=dict(sharps_or_flats_maximum=7), observed=abs(sharps))
    _unique([track['id'] for track in tracks], 'Two tracks have the same id.', '/tracks/{}/id')
    for index, track in enumerate(tracks):
        _notes(track['notes'], length, f'/tracks/{index}/notes')
        for name in ('controls', 'programs'):
            _ordered(track[name], length, f'/tracks/{index}/{name}', False)
    clock = Clock(value)
    seconds = clock.seconds(length)
    _check(clock._units(length) <= LIMITS['seconds'] * clock._second, 'DURATION', 'The sequence is too long.',
           '/length_ticks', expected=dict(maximum_s=LIMITS['seconds']), observed=dict(seconds=seconds))


def _patch(value):
    engine = value['engine']
    for name in ENGINES:
        _check((value[name] is not None) == (name == engine), 'ENGINE',
               'Exactly the field that is named after the engine has settings; the others are null.', '/' + name)
    for name in ('a4_hz', 'envelope'):
        _check((value[name] is None) == (engine == DRUMS), 'ENGINE',
               'Every engine but the drum kit needs this field; for a drum kit it must be null.', '/' + name)
    _check((value['filter'] is not None) == (engine == SUBTRACTIVE), 'ENGINE',
           'subtractive_svf needs its filter; every other engine has none, so it must be null.', '/filter')
    if engine == ADDITIVE:
        ratios = [item['ratio'] for item in value[ADDITIVE]['partials']]
        for index, (before, after) in enumerate(zip(ratios, ratios[1:]), 1):
            _check(_decimal(before) < _decimal(after), 'ORDER',
                   'Partials must be in the order of ratio, each ratio once.',
                   f'/{ADDITIVE}/partials/{index}/ratio', expected=dict(above=before), observed=after)
    if engine == DRUMS:
        drums = value[DRUMS]['drums']
        _unique([item['pitch'] for item in drums], 'Two drums have the same pitch.', f'/{DRUMS}/drums/{{}}/pitch')
        for index, item in enumerate(drums):
            tone, place = item['tone'], f'/{DRUMS}/drums/{index}/tone'
            _check((tone is None) == (item['sound'] == 'hihat'), 'DRUM',
                   'A kick and a snare need a tone; a hihat has none, so it must be null.', place)
            _check(tone is None or _decimal(tone['end_hz']) <= _decimal(tone['start_hz']), 'DRUM',
                   'The tone of a drum cannot rise.', place + '/end_hz',
                   **({} if tone is None else dict(expected=dict(maximum=tone['start_hz']),
                                                   observed=tone['end_hz'])))


def _arrangement(value):
    seen = {}
    for index, part in enumerate(value['parts']):
        channels = seen.setdefault(part['track'], set())
        _check(not channels or None not in channels | {part['channel']} and part['channel'] not in channels,
               'DUPLICATE', 'Two parts would play the same notes.', f'/parts/{index}')
        channels.add(part['channel'])
    _check(value['sample_format'] != 'int16' or value['peak_dbfs'] is not None, 'LEVEL',
           'int16 cannot hold a level above 1, so it needs peak_dbfs.', '/peak_dbfs')


_SEMANTICS = {SEQUENCE: _sequence, PATCH: _patch, ARRANGEMENT: _arrangement}


def _pitch_below_half(pitch, tuning, half):
    frequency = note_frequency_hz(pitch, tuning)
    if not math.isclose(frequency, half):
        return frequency < half
    # Raising both positive sides to the twelfth power removes the irrational root.
    return Fraction(_decimal(tuning)) ** 12 * Fraction(2) ** (pitch - A4) < Fraction(half) ** 12


def check_arrangement(arrangement, sequence, patches):
    """Check a valid arrangement against its valid sequence and the valid patch of each part, in the order of parts.

    Return the length of the sound and how many notes it plays and leaves out.
    """
    rate, clock = arrangement['sample_rate'], Clock(sequence)
    half, tracks = rate / 2, {track['id']: track['notes'] for track in sequence['tracks']}
    length = clock.sample(sequence['length_ticks'], rate)
    last, played = length, 0
    for index, (part, patch) in enumerate(zip(arrangement['parts'], patches, strict=True)):
        place = f'/parts/{index}'
        _check(part['track'] in tracks, 'TRACK', 'The sequence has no track with this id.', place + '/track')
        notes = tracks[part['track']]
        channel = part['channel']
        if channel is not None:
            selected = [note for note in notes if note['channel'] == channel]
            if not selected:
                _check(False, 'CHANNEL', 'Choose a channel with notes on this track or null for the whole track.',
                       place + '/channel', expected=sorted({note['channel'] for note in notes}), observed=channel)
            notes = selected
        played += len(notes)
        if patch['engine'] == DRUMS:
            drums = {item['pitch']: item for item in patch[DRUMS]['drums']}
            decays = {pitch: sample_count(item['decay_s'], rate) for pitch, item in drums.items()}
            for note in notes:
                _check(note['pitch'] in drums, 'DRUM', 'A note of this part has a pitch without a drum in the kit.',
                       place + '/patch', observed=dict(tick=note['tick'], pitch=note['pitch']))
                last = max(last, clock.sample(note['tick'], rate) + decays[note['pitch']])
            highest = max((_decimal(item['tone']['start_hz']) for item in drums.values()
                           if item['tone'] is not None), default=0)
            below_half = highest < half
        else:
            release = sample_count(patch['envelope']['release_s'], rate)
            last = max(last, *(clock.sample(note['tick'] + note['duration_ticks'], rate) + release for note in notes),
                       0)
            pitch = max((note['pitch'] for note in notes), default=None)
            cutoff = _decimal(patch['filter']['cutoff_hz']) if patch['filter'] is not None else 0
            below_half = cutoff < half and (pitch is None or _pitch_below_half(pitch, patch['a4_hz'], half))
            if not below_half:
                highest = max(cutoff, note_frequency_hz(pitch, patch['a4_hz']) if pitch is not None else 0)
        if not below_half:
            _check(False, 'FREQUENCY', 'A note, a drum or a filter of this part reaches half the sample rate.',
                   place + '/patch', expected=dict(below_hz=half), observed=float(highest))
    samples = length if arrangement['ending'] == LOOP else last
    total = sum(map(len, tracks.values()))
    return dict(samples=samples, duration_s=samples / rate, notes_played=played, notes_left_out=total - played)


def _schema_check(value, kind):
    try:
        from jsonschema import Draft202012Validator, ValidationError, validators
    except ImportError as exc:
        raise RigError('MIDI_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage=STAGE) from exc
    # JSON Schema calls 480.0 an integer, but a consumer cannot count with it. Decimals do not mix with floats.
    strict = Draft202012Validator.TYPE_CHECKER.redefine_many(dict(
        integer=lambda checker, item: type(item) is int,
        number=lambda checker, item: isinstance(item, (int, float)) and not isinstance(item, bool)))

    def bound(failed):
        def check(validator, limit, instance, schema):
            if not validator.is_type(instance, 'number'):
                return
            if type(instance) is int and type(limit) is int:
                out_of_bounds = failed(instance, limit)
            else:
                out_of_bounds = failed(_decimal(instance), Decimal(str(limit)))
            if out_of_bounds:
                yield ValidationError('This number is outside its allowed range.')
        return check

    exact_bounds = dict(
        minimum=bound(lambda item, limit: item < limit),
        maximum=bound(lambda item, limit: item > limit),
        exclusiveMinimum=bound(lambda item, limit: item <= limit),
        exclusiveMaximum=bound(lambda item, limit: item >= limit),
    )
    validator = validators.extend(Draft202012Validator, validators=exact_bounds, type_checker=strict)(
        schemas()[kind + '.schema.json'])
    try:
        error = next(validator.iter_errors(value), None)
    except ValueError as exc:
        # Python refuses to print an integer of more than 4300 digits in the library's message.
        raise RigError('MIDI_SCHEMA', 'A number is far outside its allowed range.', stage=STAGE) from exc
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
    raise RigError('MIDI_SCHEMA', message, stage=STAGE,
                   asset='/' + '/'.join(map(str, error.absolute_path)), expected=expected)


def _files(value):
    files = {}
    for where, item, _ in file_references(value):
        try:
            portable_path(item['path'])
            portable_name(item['path'])  # Also refuses names that are not valid UTF-8.
        except ValueError:
            raise RigError('MIDI_PATH', 'Use a relative path that is portable to every system.', stage=STAGE,
                           asset=where) from None
        first = files.setdefault(item['path'].casefold(), item)
        _check(first == item, 'PATH', 'Two entries disagree about one file, or their paths differ only in case.', where)
    total = sum(item['bytes'] for item in files.values())
    _check(total <= LIMITS['total_bytes'], 'LIMIT', 'The declared files are too large together.', '/',
           expected=LIMITS['total_bytes'], observed=total)


def validate_contract(value):
    """Validate strict shape and internal consistency; never read a file or make sound."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    require(kind in KINDS, 'MIDI_KIND', 'Expected one of the three MIDI record kinds.', stage=STAGE,
            expected=list(KINDS))
    _schema_check(value, kind)
    _SEMANTICS[kind](value)
    _files(value)
    return value
