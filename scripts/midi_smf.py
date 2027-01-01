"""Dependency-free, bounded Standard MIDI File reader.

read_smf(path) returns (sequence, notices). Notices describe conversions and omissions;
no input path or text from the file is included in diagnostics.
"""
from copy import deepcopy
import os
from pathlib import Path
import stat

from midi_contracts import CONVENTIONS, LIMITS, MAX_EVENTS, SEQUENCE

MAX_BYTES = 8 * 1024 * 1024


def _fail(message):
    raise ValueError(message)


def _load(path):
    try:
        if '..' in Path(path).parts:
            _fail('Parent traversal is not supported.')
        path = Path(os.path.abspath(path))
        for part in (path, *path.parents):
            if stat.S_ISLNK(os.lstat(part).st_mode):
                _fail('Symlink inputs are not supported.')
        flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
        fd = os.open(path, flags)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_BYTES:
                _fail('Input must be a regular file of at most 8 MiB.')
            with os.fdopen(fd, 'rb', closefd=False) as stream:
                data = stream.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                _fail('Input exceeds the byte limit.')
            return data
        finally:
            os.close(fd)
    except (OSError, TypeError, RuntimeError, ValueError) as exc:
        if isinstance(exc, ValueError) and str(exc) in ('Symlink inputs are not supported.', 'Parent traversal is not supported.',
                'Input must be a regular file of at most 8 MiB.', 'Input exceeds the byte limit.'):
            raise
        raise ValueError('Cannot read MIDI input.') from None


def _validate_midi_id(data):
    # Both SysEx and sequencer-specific meta events use seven-bit ID bytes.
    size = 3 if data.startswith(b'\x00') else 1
    if len(data) < size:
        _fail('Incomplete MIDI ID.')
    if any(byte >= 128 for byte in data[:size]):
        _fail('Invalid MIDI ID.')


def _sysex_packet(status, payload, prefix):
    if status == 0xf0:
        if prefix is not None:
            _fail('Unfinished system exclusive message.')
        prefix = bytearray()
    elif prefix is None:
        # A standalone F7 escape can carry arbitrary bytes.
        return None

    # Keep at most three data bytes across packets. Real-time messages
    # can occur anywhere and do not contribute to the ID.
    for byte in payload.removesuffix(b'\xf7'):
        if byte >= 0xf8:
            continue
        if byte >= 0x80:
            _fail('Invalid system exclusive data.')
        if len(prefix) < 3:
            prefix.append(byte)
    if payload.endswith(b'\xf7'):
        _validate_midi_id(prefix)
        return None
    return prefix


def _validate_omitted_meta(meta, payload):
    # A sequence number can be implicit (empty) or use two bytes.
    if meta == 0x00 and len(payload) == 1:
        _fail('Incomplete sequence number.')
    if meta == 0x20 and (not payload or payload[0] > 15):
        _fail('Invalid MIDI channel prefix.')
    if meta == 0x21 and not payload:
        _fail('Missing MIDI port.')
    if meta == 0x7f:
        _validate_midi_id(payload)
    if meta == 0x54:
        if len(payload) < 5:
            _fail('Incomplete SMPTE offset.')
        hour, minute, second, frame, subframe = payload[:5]
        # Bits 5 and 6 select 24, 25, 30 drop-frame or 30 non-drop.
        rate = (hour >> 5) & 3
        fps = (24, 25, 30, 30)[rate]
        # Drop-frame skips labels 00 and 01 except every tenth minute.
        if rate == 2 and minute % 10 and second == 0 and frame < 2:
            _fail('Invalid SMPTE drop-frame label.')
        if (hour >= 128 or (hour & 31) >= 24 or minute >= 60 or second >= 60
                or frame >= fps or subframe >= 100):
            _fail('Invalid SMPTE offset.')


class _Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def take(self, size):
        if size < 0 or size > len(self.data) - self.pos:
            _fail('Truncated MIDI record.')
        result = self.data[self.pos:self.pos + size]
        self.pos += size
        return result

    def byte(self):
        return self.take(1)[0]

    def vlq(self):
        value = 0
        for _ in range(4):
            byte = self.byte()
            value = (value << 7) | (byte & 127)
            if byte < 128:
                return value
        _fail('Variable length quantity exceeds four bytes.')


def read_smf(path):
    """Read SMF type 0/1 into a sequence and a list of path-free notices."""
    source = _Reader(_load(path))
    tag = source.take(4)
    header_size = int.from_bytes(source.take(4), 'big')
    if tag != b'MThd' or header_size < 6:
        _fail('Invalid MIDI header.')
    fmt = int.from_bytes(source.take(2), 'big')
    count = int.from_bytes(source.take(2), 'big')
    division = int.from_bytes(source.take(2), 'big')
    source.take(header_size - 6)
    if fmt not in (0, 1) or not 1 <= count <= LIMITS['tracks'] + (fmt == 1) or (fmt == 0 and count != 1):
        _fail('Unsupported MIDI format or track count.')
    if not 1 <= division <= 960:
        _fail('Unsupported MIDI division.')
    factor = (48 + division - 1) // division
    ppqn = division * factor
    notices, tracks = [], []
    if factor > 1:
        notices.append(dict(kind='ppqn-rescaled', source_ppqn=division, result_ppqn=ppqn))
    maps = {'tempo_events': [], 'time_signatures': [], 'keys': []}
    total, length = 0, 0
    skipped = 0
    while source.pos < len(source.data):
        tag = source.take(4)
        size = int.from_bytes(source.take(4), 'big')
        chunk = source.take(size)
        if tag == b'MThd':
            _fail('Duplicate MIDI header.')
        if tag != b'MTrk':
            skipped += 1
            continue
        track_index = len(tracks)
        if track_index >= count:
            _fail('Too many track chunks.')
        reader = _Reader(chunk)
        saw_name = False
        transmitted = False
        track = dict(id=f'track-{track_index + 1}', name=None, notes=[], controls=[], programs=[])
        active = {}
        same_tick_hits = {}
        tick, running, ended = 0, None, False
        sysex_prefix = None

        def notice(kind):
            notices.append(dict(kind=kind, track=track_index, tick=tick))

        def finish(key, end):
            start, velocity = active.pop(key)
            note = dict(tick=start, duration_ticks=end - start, channel=key[0], pitch=key[1], velocity=velocity)
            track['notes'].append(note)
            if end == start:
                same_tick_hits[key] = note

        while reader.pos < len(reader.data):
            total += 1
            if total > MAX_EVENTS:
                _fail('MIDI event budget exceeded.')
            tick += reader.vlq() * factor
            if tick > LIMITS['length_ticks']:
                _fail('MIDI tick limit exceeded.')
            first = reader.byte()
            if first < 128:
                if running is None:
                    _fail('Missing running status.')
                status, data_first = running, first
            else:
                status, data_first = first, None
            if status != 0xff:
                transmitted = True
            if 0x80 <= status <= 0xef:
                if sysex_prefix is not None:
                    _fail('Channel event interrupts system exclusive message.')
                running = status
                kind, channel = status >> 4, status & 15
                n = 1 if kind in (0xc, 0xd) else 2
                values = ([data_first] if data_first is not None else [])
                values += list(reader.take(n - len(values)))
                if any(value >= 128 for value in values):
                    _fail('Invalid channel event data.')
                if kind in (8, 9):
                    key = (channel, values[0])
                    if kind == 9 and values[1]:
                        hit = same_tick_hits.pop(key, None)
                        if hit is not None and hit['tick'] == tick:
                            hit['discard'] = True
                            notice('overlapping-note')
                        if key in active:
                            if active[key][0] == tick:
                                active.pop(key)
                            else:
                                finish(key, tick)
                            notice('overlapping-note')
                        active[key] = (tick, values[1])
                    elif key in active:
                        finish(key, tick)
                    else:
                        notice('unmatched-release')
                elif kind == 0xb:
                    if values[0] < 120:
                        track['controls'].append(dict(tick=tick, channel=channel, controller=values[0], value=values[1]))
                    else:
                        notice('channel-mode-omitted')
                elif kind == 0xc:
                    track['programs'].append(dict(tick=tick, channel=channel, program=values[0]))
                else:
                    notice('channel-event-omitted')
            elif status == 0xff:
                running = None
                meta = reader.byte()
                if meta >= 128:
                    _fail('Invalid meta event type.')
                payload = reader.take(reader.vlq())
                if meta == 0x2f:
                    if reader.pos != len(reader.data):
                        _fail('Invalid end of track.')
                    ended = True
                    break
                if meta == 0x51:
                    micros = int.from_bytes(payload[:3], 'big')
                    if len(payload) < 3 or not 60000 <= micros <= 15000000:
                        _fail('Unsupported tempo.')
                    maps['tempo_events'].append(dict(tick=tick, bpm=60000000 / micros))
                elif meta == 0x58:
                    if len(payload) < 4 or not 1 <= payload[0] <= 64 or payload[1] > 5 or payload[3] != 8 or 4 * ppqn % (1 << payload[1]):
                        _fail('Unsupported time signature.')
                    maps['time_signatures'].append(dict(tick=tick, numerator=payload[0], denominator=1 << payload[1]))
                elif meta == 0x59:
                    if len(payload) < 2 or not -7 <= int.from_bytes(payload[:1], 'big', signed=True) <= 7 or payload[1] > 1:
                        _fail('Invalid key signature.')
                    sf = int.from_bytes(payload[:1], 'big', signed=True)
                    names = ('Cb', 'Gb', 'Db', 'Ab', 'Eb', 'Bb', 'F', 'C', 'G', 'D', 'A', 'E', 'B', 'F#', 'C#', 'G#', 'D#', 'A#')
                    maps['keys'].append(dict(tick=tick, tonic=names[sf + 7 + 3 * payload[1]], scale=('major', 'minor')[payload[1]]))
                elif meta == 0x03:
                    if tick:
                        _fail('Sequence or track name must be at tick zero.')
                    try:
                        name = payload.decode('utf-8')
                        decode_changed = False
                    except UnicodeDecodeError:
                        name = payload.decode('utf-8', errors='replace')
                        decode_changed = True
                    clean = ''.join(' ' if ord(c) < 32 or 127 <= ord(c) <= 159 or ord(c) in (0x2028, 0x2029) or 0xd800 <= ord(c) <= 0xdfff else c for c in name).strip()[:128].strip() or None
                    if decode_changed or clean != name:
                        notice('track-name-changed')
                    if saw_name:
                        notice('track-name-omitted')
                    track['name'] = clean
                    saw_name = True
                else:
                    if meta in (0x00, 0x54) and (tick or transmitted):
                        _fail('Sequence number or SMPTE offset appears too late.')
                    if meta == 0x54 and fmt == 1 and track_index != 0:
                        _fail('SMPTE offset must be in the tempo track.')
                    _validate_omitted_meta(meta, payload)
                    notice('meta-event-omitted')
                if meta in (0x51, 0x58, 0x59) and fmt == 1 and track_index:
                    notice('map-event-in-later-track')
            elif status in (0xf0, 0xf7):
                running = None
                payload = reader.take(reader.vlq())
                sysex_prefix = _sysex_packet(status, payload, sysex_prefix)
                notice('system-event-omitted')
            else:
                _fail('Unsupported system event.')
        if not ended:
            _fail('Missing end of track.')
        if sysex_prefix is not None:
            _fail('Unfinished system exclusive message.')
        length = max(length, tick)
        track['notes'] = [note for note in track['notes'] if not note.get('discard')]
        tracks.append((track, active))
    if len(tracks) != count:
        _fail('Missing track chunks.')
    if skipped:
        notices.append(dict(kind='unknown-chunks-omitted', count=skipped))
    for name, entries in maps.items():
        entries.sort(key=lambda item: item['tick'])
        merged = []
        for entry in entries:
            if merged and merged[-1]['tick'] == entry['tick']:
                merged[-1] = entry
                notices.append(dict(kind='duplicate-' + name, tick=entry['tick']))
            else:
                merged.append(entry)
        maps[name] = merged
    if not maps['tempo_events'] or maps['tempo_events'][0]['tick']:
        maps['tempo_events'].insert(0, dict(tick=0, bpm=120))
    if not maps['time_signatures'] or maps['time_signatures'][0]['tick']:
        maps['time_signatures'].insert(0, dict(tick=0, numerator=4, denominator=4))
    # Wait until same-tick replacements have been discarded before extending hits.
    latest_hit = 0
    for track_index, (track, _) in enumerate(tracks):
        for note in track['notes']:
            if note['duration_ticks'] == 0:
                note['duration_ticks'] = 1
                notices.append(dict(kind='note-duration-extended', track=track_index, tick=note['tick'],
                                    channel=note['channel'], pitch=note['pitch']))
                latest_hit = max(latest_hit, note['tick'] + 1)
    if latest_hit > length:
        length = latest_hit
        notices.append(dict(kind='length-extended', tick=length))
    if not 1 <= length <= LIMITS['length_ticks']:
        _fail('Unsupported sequence length.')
    for track, active in tracks:
        for (channel, pitch), (start, velocity) in active.items():
            if start < length:
                notices.append(dict(kind='dangling-note', tick=start, track=track['id']))
                track['notes'].append(dict(tick=start, duration_ticks=length - start, channel=channel, pitch=pitch, velocity=velocity))
            else:
                notices.append(dict(kind='dangling-note-omitted', tick=start, track=track['id'], channel=channel, pitch=pitch))
        track['notes'].sort(key=lambda note: (note['tick'], note['channel'], note['pitch']))
    result_tracks = [t for i, (t, _) in enumerate(tracks) if fmt == 0 or i != 0 or t['notes'] or t['controls'] or t['programs']]
    if not result_tracks:
        result_tracks = [tracks[0][0]]
    elif fmt == 1 and result_tracks[0] is not tracks[0][0] and tracks[0][0]['name'] is not None:
        notices.append(dict(kind='track-name-omitted', track=0))
    if len(result_tracks) > LIMITS['tracks']:
        _fail('Unsupported MIDI format or track count.')
    if sum(len(maps[k]) for k in maps) + sum(len(t[k]) for t in result_tracks for k in ('notes', 'controls', 'programs')) > MAX_EVENTS:
        _fail('Sequence event budget exceeded.')
    # Check the duration using original, integral microsecond tempos.
    units = 0
    tempos = maps['tempo_events']
    for i, tempo in enumerate(tempos):
        end = tempos[i + 1]['tick'] if i + 1 < len(tempos) else length
        units += (end - tempo['tick']) * round(60000000 / tempo['bpm'])
    if units > LIMITS['seconds'] * ppqn * 1000000:
        _fail('Sequence duration exceeds the limit.')
    return dict(schema_version=1, kind=SEQUENCE, id='imported', version='1.0.0',
                conventions=deepcopy(CONVENTIONS[SEQUENCE]), ppqn=ppqn, length_ticks=length,
                tracks=result_tracks, beat_grid=None, **maps), notices


def _sequence_for_output(sequence):
    """Check the sequence schema and semantics without optional dependencies."""
    import math
    import re
    from midi_contracts import schemas, _sequence, _files, _decimal

    def matches(value, schema):
        kind = schema.get('type')
        types = {'object': lambda v: isinstance(v, dict), 'array': lambda v: isinstance(v, list),
                 'string': lambda v: isinstance(v, str), 'integer': lambda v: type(v) is int,
                 'number': lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
                 and (isinstance(v, int) or math.isfinite(v)),
                 'null': lambda v: v is None}
        if kind and not types[kind](value):
            return False
        if 'const' in schema and value != schema['const'] or 'enum' in schema and value not in schema['enum']:
            return False
        if 'anyOf' in schema and not any(matches(value, sub) for sub in schema['anyOf']):
            return False
        if 'not' in schema and matches(value, schema['not']):
            return False
        if isinstance(value, dict):
            props = schema.get('properties', {})
            if any(key not in value for key in schema.get('required', [])):
                return False
            if schema.get('additionalProperties') is False and any(key not in props for key in value):
                return False
            if any(key in value and not matches(value[key], sub) for key, sub in props.items()):
                return False
        if isinstance(value, list):
            if not schema.get('minItems', 0) <= len(value) <= schema.get('maxItems', len(value)):
                return False
            if 'items' in schema and not all(matches(item, schema['items']) for item in value):
                return False
        if isinstance(value, str):
            if not schema.get('minLength', 0) <= len(value) <= schema.get('maxLength', len(value)):
                return False
            if 'pattern' in schema and not re.search(schema['pattern'], value):
                return False
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if isinstance(value, float) and not math.isfinite(value):
                return False
            if ('minimum' in schema and _decimal(value) < _decimal(schema['minimum']) or
                    'maximum' in schema and _decimal(value) > _decimal(schema['maximum'])):
                return False
        return True

    if not matches(sequence, schemas()[SEQUENCE + '.schema.json']):
        _fail('Invalid MIDI sequence.')
    _sequence(sequence)
    _files(sequence)


def _vlq(value):
    if not 0 <= value <= 0x0fffffff:
        _fail('MIDI delta exceeds four bytes.')
    data = [value & 127]
    value >>= 7
    while value:
        data.append(128 | (value & 127))
        value >>= 7
    return bytes(reversed(data))


def write_smf(sequence, fmt=1):
    """Return deterministic SMF bytes for a sequence, in format 0 or 1.

    Format 0 merges tracks and retains only the first track name. The caller
    chooses where to save the returned bytes. Both formats reject overlapping
    notes on the same channel and pitch. Format 1 also refuses same-channel
    events whose required order would depend on how a player merges tracks.
    """
    from midi_contracts import key_sharps, tempo_microseconds
    _sequence_for_output(sequence)
    if type(fmt) is not int or fmt not in (0, 1):
        _fail('Unsupported MIDI format.')
    # Even in format 1, a note-off on a shared MIDI output has no track ID.
    sounding = {}
    notes = sorted((n for track in sequence['tracks'] for n in track['notes']),
                   key=lambda n: n['tick'])
    for note in notes:
        key = note['channel'], note['pitch']
        if sounding.get(key, 0) > note['tick']:
            _fail('Cannot export overlapping notes on the same channel and pitch across tracks.')
        sounding[key] = note['tick'] + note['duration_ticks']
    maps = []
    for item in sequence['tempo_events']:
        micros = tempo_microseconds(item['bpm'])
        maps.append((item['tick'], 0, b'\xff\x51\x03' + micros.to_bytes(3, 'big')))
    for item in sequence['time_signatures']:
        maps.append((item['tick'], 0, bytes((0xff, 0x58, 4, item['numerator'],
                                              item['denominator'].bit_length() - 1, 24, 8))))
    for item in sequence['keys']:
        if item['scale'] not in ('major', 'minor'):
            _fail('MIDI key signatures cannot represent this scale.')
        maps.append((item['tick'], 0, bytes((0xff, 0x59, 2, key_sharps(item['tonic'], item['scale']) & 255,
                                              int(item['scale'] == 'minor')))))
    chunks = []
    groups = [sequence['tracks']] if fmt == 0 else [[track] for track in sequence['tracks']]
    if fmt == 1:
        groups.insert(0, [])
    channel_events = {}
    count = 0
    for index, group in enumerate(groups):
        events = list(maps) if index == 0 else []
        if group and group[0]['name'] is not None:
            name = group[0]['name'].encode('utf-8')
            if group[0]['name'] != group[0]['name'].strip():
                _fail('Track name cannot round-trip through the MIDI reader.')
            events.append((0, 0, b'\xff\x03' + _vlq(len(name)) + name))
        for track in group:
            for note in track['notes']:
                ch, pitch = note['channel'], note['pitch']
                events.append((note['tick'] + note['duration_ticks'], 1, bytes((0x80 | ch, pitch, 0))))
                events.append((note['tick'], 4, bytes((0x90 | ch, pitch, note['velocity']))))
            for control in track['controls']:
                events.append((control['tick'], 2, bytes((0xb0 | control['channel'], control['controller'], control['value']))))
            for program in track['programs']:
                events.append((program['tick'], 3, bytes((0xc0 | program['channel'], program['program']))))
        events.sort(key=lambda event: (event[0], event[1]))
        count += len(events) + 1
        if count > MAX_EVENTS:
            _fail('MIDI event budget exceeded.')
        data = bytearray()
        previous = 0
        for tick, priority, payload in events:
            if fmt == 1 and priority:
                # A player can interleave tracks arbitrarily at one tick. Only
                # simultaneous starts or simultaneous ends need no tie-break.
                key = tick, payload[0] & 0x0f
                tracks, priorities = channel_events.setdefault(key, (set(), set()))
                tracks.add(index)
                priorities.add(priority)
                if len(tracks) > 1 and priorities not in ({1}, {4}):
                    _fail('Cannot preserve same-tick channel event order across tracks.')
            data.extend(_vlq(tick - previous))
            data.extend(payload)
            previous = tick
        data.extend(_vlq(sequence['length_ticks'] - previous) + b'\xff\x2f\x00')
        chunks.append(b'MTrk' + len(data).to_bytes(4, 'big') + data)
    result = (b'MThd\x00\x00\x00\x06' + fmt.to_bytes(2, 'big') + len(chunks).to_bytes(2, 'big')
              + sequence['ppqn'].to_bytes(2, 'big') + b''.join(chunks))
    if len(result) > MAX_BYTES:
        _fail('MIDI output exceeds the byte limit.')
    return result


def quantize_starts(sequence, division, swing=0):
    """Return a copy with starts moved to a swung grid; never create zero-length notes.

    division is 4, 8, 16 or 32. Swing 0..1 delays odd grid lines by up to
    half a step. Nearest-grid and fractional-tick ties round later. Collisions
    of the same channel and pitch within a track are separated by one tick, trimming earlier
    notes as needed; if there is no room, the operation is refused.
    """
    from fractions import Fraction
    import math
    _sequence_for_output(sequence)
    if type(division) is not int or division not in (4, 8, 16, 32):
        _fail('Unsupported grid division.')
    if isinstance(swing, bool) or not isinstance(swing, (int, float)) or not math.isfinite(swing) or not 0 <= swing <= 1:
        _fail('Swing must be between zero and one.')
    step = Fraction(4 * sequence['ppqn'], division)
    delay = step * Fraction(str(swing)) / 2
    result = deepcopy(sequence)
    # Each occurrence must be independent, even when the input shares objects.
    result['tracks'] = [dict(track, notes=[deepcopy(note) for note in track['notes']])
                        for track in result['tracks']]
    length = result['length_ticks']
    for track in result['tracks']:
        last = {}
        for note in track['notes']:
            original = note['tick']
            base = int(Fraction(original, 1) / step)
            choices = [step * i + (delay if i % 2 else 0) for i in range(max(0, base - 1), base + 3)]
            target = min(choices, key=lambda x: (abs(x - original), -x))
            rounded = (2 * target.numerator + target.denominator) // (2 * target.denominator)
            key = note['channel'], note['pitch']
            prior = last.get(key)
            start = max(rounded, prior['tick'] + 1 if prior else 0)
            if start >= length:
                _fail('Not enough room to quantize colliding notes.')
            if prior and prior['tick'] + prior['duration_ticks'] > start:
                prior['duration_ticks'] = start - prior['tick']
            note['tick'] = start
            note['duration_ticks'] = min(note['duration_ticks'], length - start)
            last[key] = note
        track['notes'].sort(key=lambda n: (n['tick'], n['channel'], n['pitch']))
    return result
