#!/usr/bin/env python3
"""Synthesize seeded foley and place it on the contacts and handoffs of a 2D production.

Every sound is computed from code; no recording is read. Synthesis needs only
the standard library, so the ordinary 2D environment is enough. 3D silent video
has no audio and is not covered here.
"""
from __future__ import annotations

import argparse
from array import array
from contextlib import ExitStack
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
from random import Random
import re
import stat
import sys
import warnings
import wave

import atomic_publish
from rig_errors import RigError, require

VERSION = '1.0.0'
ORIGIN = 'synthetic-foley'
SAMPLE_RATES = (24000, 48000)
MIN_SECONDS, MAX_SECONDS = Fraction(1, 100), 10
MAX_SEED = 2 ** 32 - 1
# -12 dBFS leaves room for dialogue and for sounds that start together.
PEAK = 8192
# A sum of many simultaneous sounds is turned down to this, never cut off.
MAX_PEAK = 29000
MAX_CUES = 4096
MAX_TRACK_SECONDS = 600
STILL_PIXELS = .01


def _fail_unless(condition, code, message, **details):
    require(condition, code, message, stage='foley', **details)


# math.sin and math.exp may differ in the last bit between platforms. These use
# only +, -, * and /, which IEEE 754 rounds the same way everywhere.
def _series(x, first, power, sign):
    total = term = first
    for n in range(power + 2, 40, 2):
        term *= sign * x * x / (n * (n - 1))
        total += term
    return total


def _turn(frequency, rate):
    """Cosine and sine of one sample's phase step, for frequencies up to rate / 2."""
    angle = 2 * math.pi * frequency / rate
    return _series(angle, 1.0, 0, -1), _series(angle, angle, 1, -1)


def _decay(seconds, rate):
    """Per-sample factor that falls to 1/e after this many seconds."""
    x = 1 / (seconds * rate)
    return _series(x, 1.0, 0, 1) - _series(x, x, 1, 1)


def _smooth(t):
    return 0.0 if t <= 0 else 1.0 if t >= 1 else t * t * (3 - 2 * t)


class _Voice:
    """One clip under construction. Times shrink with a clip shorter than its natural length."""

    def __init__(self, sound, seed, rate, count):
        self.random = Random(int.from_bytes(hashlib.sha256(f'{sound}:{seed}'.encode()).digest(), 'big')).random
        self.rate, self.count = rate, count
        self.stretch = min(1.0, count / (rate * SOUNDS[sound][1]))
        self.samples = array('d', bytes(8 * count))

    def vary(self, value, share):
        return value * (1 + share * (2 * self.random() - 1))

    def tone(self, frequency, seconds, level, start=0.0):
        """A decaying sine that begins at zero."""
        first, factor = int(start * self.stretch * self.rate), _decay(seconds * self.stretch, self.rate)
        cosine, sine = _turn(frequency, self.rate)
        x, y = level, 0.0
        for index in range(first, self.count):
            self.samples[index] += y
            x, y = (x * cosine - y * sine) * factor, (x * sine + y * cosine) * factor

    def noise(self, low, high, seconds, level, start=0.0, attack=.002):
        """Decaying noise between two one-pole corner frequencies."""
        first, factor = int(start * self.stretch * self.rate), _decay(seconds * self.stretch, self.rate)
        keep_high = _decay(1 / (2 * math.pi * high), self.rate)
        keep_low = _decay(1 / (2 * math.pi * low), self.rate)
        rise = max(1, int(attack * self.stretch * self.rate))
        fast = faster = slow = 0.0
        for index in range(first, self.count):
            fast += (2 * self.random() - 1 - fast) * (1 - keep_high)
            faster += (fast - faster) * (1 - keep_high)
            slow += (faster - slow) * (1 - keep_low)
            self.samples[index] += (faster - slow) * level * _smooth((index - first) / rise)
            level *= factor

    def motor(self, frequency):
        """A buzzing glide that speeds up, runs and slows down over the whole clip."""
        whine, block = self.vary(7.4, .04), 32
        x, y, u, v = 1.0, 0.0, 1.0, 0.0
        for first in range(0, self.count, block):
            t = first / self.count
            speed = frequency * (.55 + .45 * _smooth(t / .2) * _smooth((1 - t) / .3))
            cosine, sine = _turn(speed, self.rate)
            high_cosine, high_sine = _turn(speed * whine, self.rate)
            for index in range(first, min(first + block, self.count)):
                # Fundamental, second and third harmonic, and the gear whine.
                buzz = y + x * y + y * (1 - 4 / 3 * y * y) + .35 * v
                self.samples[index] += buzz * _smooth((1 - index / self.count) / .15)
                x, y = x * cosine - y * sine, x * sine + y * cosine
                u, v = u * high_cosine - v * high_sine, u * high_sine + v * high_cosine


def _footstep_soft(voice):
    toe = voice.vary(.075, .15)
    voice.tone(voice.vary(82, .1), .028, .8)
    voice.noise(70, voice.vary(650, .15), .032, 5, attack=.005)
    voice.noise(120, voice.vary(900, .15), .03, 1.8, start=toe, attack=.008)


def _footstep_stone(voice):
    toe = voice.vary(.06, .15)
    voice.tone(voice.vary(150, .1), .014, .5)
    voice.noise(900, voice.vary(4200, .1), .011, 3)
    voice.noise(1500, voice.vary(5200, .1), .016, 1, start=toe, attack=.004)


def _prop_handoff_tap(voice):
    base = voice.vary(620, .1)
    voice.tone(base, .018, .8)
    voice.tone(base * voice.vary(2.3, .03), .010, .4)
    voice.noise(400, 3000, .006, 1.2, attack=.001)


def _servo_whir(voice):
    voice.motor(voice.vary(165, .08))
    voice.noise(800, 3500, 60, .25, attack=.02)


def _chime_gentle(voice):
    notes = 880.0, 987.77, 1108.73, 1318.51, 1479.98
    note = notes[int(voice.random() * len(notes))]
    # The partials of a free metal bar; the upper ones fade first.
    for ratio, level, seconds in ((1, 1, .42), (2.756, .35, .2), (5.404, .12, .08)):
        voice.tone(note * ratio, seconds, level)


# Synthesizer, natural length in seconds, attack in seconds, and peak taming.
# Taming evens out short clicks, which would otherwise hold down the level that
# loudness normalization can give the body of the sound.
SOUNDS = {
    'footstep_soft': (_footstep_soft, .3, .003, 2.0),
    'footstep_stone': (_footstep_stone, .22, .001, 2.0),
    'prop_handoff_tap': (_prop_handoff_tap, .16, .001, 1.5),
    'servo_whir': (_servo_whir, .6, .03, .5),
    'chime_gentle': (_chime_gentle, 1.6, .004, 0.0),
}


def _quantize(values):
    """Round to 16 bits so that the samples still sum to exactly zero."""
    result = array('h', map(round, values))
    residue = -sum(result)
    if not residue:
        return result
    # Spread corrections over nonzero samples without storing millions of indices.
    sounding = len(result) - result.count(0)
    corrections = abs(residue)
    step = rank = next_rank = 0
    for index, value in enumerate(result):
        if not value:
            continue
        while rank == next_rank:
            result[index] += 1 if residue > 0 else -1
            step += 1
            if step == corrections:
                return result
            next_rank = step * sounding // corrections
        rank += 1
    return result


def _clip(sound, seed, rate, count):
    synthesize_sound, _, attack, taming = SOUNDS[sound]
    voice = _Voice(sound, seed, rate, count)
    synthesize_sound(voice)
    values = voice.samples
    rise, fall = max(1, min(int(attack * rate), count // 8)), max(1, min(rate // 100, count // 4))
    for index in range(rise):
        values[index] *= _smooth(index / rise)
    for index in range(fall):
        values[count - 1 - index] *= _smooth(index / fall)
    highest = max(map(abs, values))
    values = [value / (highest + taming * abs(value)) for value in values]
    # Remove the offset in proportion to each sample, so silence and both ends stay at zero.
    offset = math.fsum(values) / math.fsum(map(abs, values))
    values = [value - offset * abs(value) for value in values]
    scale = PEAK / max(map(abs, values))
    return _quantize(value * scale for value in values)


def _check_sound(sound, seed, sample_rate):
    _fail_unless(isinstance(sound, str) and sound in SOUNDS, 'FOLEY_SOUND', 'Unknown foley sound.',
                 expected=list(SOUNDS))
    _fail_unless(type(seed) is int and 0 <= seed <= MAX_SEED, 'FOLEY_SEED',
                 f'The seed must be an integer from 0 to {MAX_SEED}.')
    _fail_unless(type(sample_rate) is int and sample_rate in SAMPLE_RATES, 'FOLEY_RATE',
                 'The sample rate must be 24000 or 48000 Hz.')


def synthesize(sound, *, seed=0, sample_rate=48000, duration_s=None):
    """Return mono 16-bit samples: zero at both ends, zero sum, and duration_s to the nearest sample."""
    _check_sound(sound, seed, sample_rate)
    if duration_s is None:
        duration_s = SOUNDS[sound][1]
    valid = type(duration_s) in (int, float) or (type(duration_s) is Decimal and duration_s.is_finite())
    _fail_unless(valid and MIN_SECONDS <= duration_s <= MAX_SECONDS, 'FOLEY_DURATION',
                 f'The duration must be from {float(MIN_SECONDS)} to {MAX_SECONDS} seconds.')
    return _clip(sound, seed, sample_rate, math.floor(Fraction(duration_s) * sample_rate + Fraction(1, 2)))


def wav_bytes(samples, sample_rate):
    stream = io.BytesIO()
    with wave.open(stream, 'wb') as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(sample_rate)
        target.writeframes(samples.tobytes())
    return stream.getvalue()


def _production():
    try:
        import production_contracts
        import production_performance
        import production_render
        return production_contracts, production_performance, production_render
    except ImportError:
        pass
    raise RigError('FOLEY_DEPENDENCY', 'Reading a production project needs Pillow.', stage='foley',
                   correction='Install the packages in requirements-test.txt and retry.')


def _previous_actors(bundle, shot_id):
    """Match position links across the actual cut, as in validate_continuity."""
    order = [shot['id'] for scene in bundle['scenes'] for shot in scene['shots']]
    index = order.index(shot_id)
    if not index:
        return {}
    before = bundle['shots'][order[index - 1]]
    matches = {}
    for scene in bundle['scenes']:
        for link in scene['continuity']:
            if (link['from_shot'] != before['id'] or link['to_shot'] != shot_id
                    or 'position' not in link['requirements']):
                continue
            for character in link['characters']:
                actors = {i['id']: i for i in before['instances'] if i['character'] == character}
                for actor in bundle['shots'][shot_id]['instances']:
                    if actor['character'] == character:
                        prior = next(iter(actors.values())) if len(actors) == 1 else actors[actor['id']]
                        matches[actor['id']] = (before, prior, before['duration_frames'] - 1)
    return matches


def _feet(contacts):
    return {(item['component'], item['anchor']) for item in contacts if item['kind'] == 'foot'}


def _playback_end(clip, placement):
    end = placement['end_frame']
    if clip['mode'] == 'once':
        return min(end, placement['start_frame'] + clip['duration_frames'])
    return end


def _played_feet(clip, placement):
    # Playback always starts at local zero. Holds never advance beyond it.
    length = placement['end_frame'] - placement['start_frame']
    played = 1 if clip['mode'] == 'hold' else min(length, clip['duration_frames'])
    return _feet(item for item in clip['contacts'] if item['start_frame'] < played)


def shot_events(bundle, shot_id, *, remaining=None):
    """List the visible footfalls and prop handoffs of one shot, in frame order.

    A footfall starts with a visible contact during clip playback. At a clip
    entry without an outgoing marker for that foot, its anchor must also
    descend from its previous world position. Position continuity extends
    the same check across adjacent shots.
    """
    _, performance, render = _production()
    shot, result = bundle['shots'][shot_id], []

    if remaining is None:
        remaining = MAX_CUES

    def add(event):
        _fail_unless(len(result) < remaining, 'FOLEY_LIMIT', 'There are too many events for one cue sheet.',
                     expected=MAX_CUES, observed=MAX_CUES + 1, correction='Choose one shot at a time.')
        result.append(event)

    predecessors = _previous_actors(bundle, shot_id)

    for instance in shot['instances']:
        previous_end = 0
        outgoing, down = set(), set()
        for placement in instance['clips']:
            clip = bundle['clips'][placement['clip']]
            start, end = placement['start_frame'], _playback_end(clip, placement)
            marked = _played_feet(clip, placement)
            if not marked:
                previous_end, outgoing, down = end, set(), set()
                continue
            prior = (shot, instance, start - 1) if start else predecessors.get(instance['id'])
            if not start and prior:
                down = _feet(performance.evaluate_instance_performance(bundle, *prior)['contacts'])
                _, actor_before, last_frame = prior
                if actor_before['clips']:
                    tail = actor_before['clips'][-1]
                    source = bundle['clips'][tail['clip']]
                    if last_frame < _playback_end(source, tail):
                        outgoing = _played_feet(source, tail)
            elif start > previous_end:
                # A retained pose can keep a foot planted until the next clip.
                retained = performance.evaluate_instance_performance(bundle, shot, instance, start - 1)
                down = _feet(retained['contacts'])
                outgoing = set()
            for frame in range(start, end):
                state = performance.evaluate_instance_performance(bundle, shot, instance, frame)
                now = _feet(state['contacts'])
                if frame == 0 and not prior:
                    last = clip['duration_frames'] - 1
                    loops = now and clip['mode'] == 'loop'
                    down = _feet(performance.evaluate_clip(clip, last)['contacts']) if loops else now
                new_contacts = now - down
                down = now
                if not new_contacts or not state['visible']:
                    continue
                _, actor = render._character_layers(bundle, shot, instance, frame, render.IDENTITY)
                needs_drop = new_contacts - outgoing if prior and frame == start else set()
                if needs_drop:
                    _, previous = render._character_layers(bundle, *prior, render.IDENTITY)
                for component, anchor in sorted(new_contacts):
                    part = actor['components'][component]
                    if not part['visible']:
                        continue
                    if (component, anchor) in needs_drop:
                        # World Y increases downwards. Ignore sideways slides and tiny drift.
                        before = previous['components'][component]['anchors'][anchor]
                        if part['anchors'][anchor][1] <= before[1] + STILL_PIXELS:
                            continue
                    add({'frame': frame, 'event': 'foot_contact', 'instance': instance['id'],
                         'component': component, 'anchor': anchor})
            previous_end, outgoing = end, marked
    for prop in shot['props']:
        visibility = prop.get('tracks', {}).get('visible')
        for change in prop['ownership']:
            frame = change['frame']
            if performance.evaluate_track(visibility, frame, True):
                add({'frame': frame, 'event': 'handoff', 'prop': prop['id'], 'interaction': change['event']})
    return sorted(result, key=lambda item: item['frame'])  # Stable: ties keep instance and prop order.


def _existing_rate(bundle, shots):
    """The common sample rate of the audio these shots are mixed with, or None."""
    _, _, render = _production()
    rates = set()
    sources = {audio['file']['path']: audio['file'] for shot in shots for audio in shot['audio']}
    try:
        for reference in sources.values():
            _, _, info = render._wave_info(bundle['root'], reference)
            rates.add(info['sample_rate'])
    except (OSError, EOFError, ValueError, RuntimeError, wave.Error):
        rates = None
    _fail_unless(rates is not None, 'FOLEY_PROJECT_AUDIO', 'The audio already in the scene could not be read.',
                 correction='Render the scene to see which file is damaged.')
    _fail_unless(len(rates) < 2 and rates <= set(SAMPLE_RATES), 'FOLEY_RATE',
                 'The audio already in the scene must share one rate of 24000 or 48000 Hz.',
                 observed=sorted(rates), correction='Convert that audio first; a render never resamples.')
    return next(iter(rates), None)


def _check_mix_size(bundle, shots, rate, events):
    """The renderer writes full stereo WAVs even for silent frames."""
    _, _, render = _production()
    fps = bundle['project']['render']['fps']
    frames = sum(shot['duration_frames'] for shot in shots)
    samples = render.sample_at_frame(frames, rate, fps)
    # Empty shots get a separate 48 kHz silent render before scene assembly.
    for shot in shots:
        if not shot['audio'] and not events.get(shot['id']):
            samples = max(samples, render.sample_at_frame(shot['duration_frames'], 48000, fps))
    limit = min(render.MAX_AUDIO_SAMPLES, (render.MAX_AUDIO_BYTES - 44) // 4)
    _fail_unless(samples <= limit, 'FOLEY_LIMIT', 'The stereo output exceeds the audio mixing limits.',
                 expected=limit, observed=samples, correction='Split the scene or shorten the shots.')


def _track(bundle, shot, events, footstep, seed, rate, *, scene_start):
    """Mix one shot's sounds at their exact scene sample positions."""
    _, _, render = _production()
    fps = render.fps_fraction(bundle['project']['render']['fps'])
    origin = render.sample_at_frame(scene_start, rate, fps)

    def sample(frame):
        return render.sample_at_frame(scene_start + frame, rate, fps) - origin

    cues, limit = [], sample(shot['duration_frames'])
    for event in events:
        sound = footstep if event['event'] == 'foot_contact' else 'prop_handoff_tap'
        key = json.dumps([seed, shot['id'], sound, event], sort_keys=True).encode()
        start = sample(event['frame'])
        cues.append({**event, 'sound': sound, 'seed': int.from_bytes(hashlib.sha256(key).digest()[:4], 'big'),
                     'start_sample': start, 'sample_count': min(int(SOUNDS[sound][1] * rate), limit - start)})
    first, end = events[0]['frame'], events[-1]['frame'] + 1
    stop = max(cue['start_sample'] + cue['sample_count'] for cue in cues)
    while sample(end) < stop:
        end += 1
    base, count = sample(first), sample(end) - sample(first)
    _fail_unless(count <= MAX_TRACK_SECONDS * rate, 'FOLEY_LIMIT',
                 'The events of one shot span more time than one foley track can hold.', asset=shot['id'],
                 expected=MAX_TRACK_SECONDS, correction='Split the shot.')
    mix = array('i', [0]) * count
    for cue in cues:
        start = cue['start_sample'] - base
        for index, value in enumerate(_clip(cue['sound'], cue['seed'], rate, cue['sample_count']), start):
            mix[index] += value
    highest = max(max(mix), -min(mix))
    if highest > MAX_PEAK:
        mix = _quantize(value * MAX_PEAK / highest for value in mix)
    else:
        mix = array('h', mix)
    payload = wav_bytes(mix, rate)
    digest = hashlib.sha256(payload).hexdigest()
    kinds = [name for kind, name in (('foot_contact', 'footsteps'), ('handoff', 'prop handoff'))
             if any(event['event'] == kind for event in events)]
    settings = {'generator': 'production_foley', 'version': VERSION, 'seed': seed, 'footstep': footstep,
                'sample_rate': rate, 'cues': len(cues)}
    record = {'id': 'foley', 'file': {'path': f'audio/foley/{shot["id"]}-{digest[:12]}.wav', 'sha256': digest},
              'start_frame': first, 'duration_frames': end - first, 'speaker': None,
              'text': '[' + ', '.join(kinds) + ']', 'gain': 1, 'mouth_cues': [],
              'provenance': {'kind': 'import', 'origin': ORIGIN, 'fixture': bundle['project']['fixture'],
                             'permissions': 'Computed from code; no recording or third-party sample was used.',
                             'operation': {'kind': ORIGIN, 'note': json.dumps(settings, sort_keys=True)}}}
    return {'audio': [record], 'cues': cues}, payload


def _can_place_wav(root, source, size):
    """The inventory omits unreferenced files, including edited takes."""
    contracts, _, _ = _production()
    current = Path(root)
    parts = Path(source['path']).parts
    try:
        for index, part in enumerate(parts, start=1):
            current /= part
            try:
                info = current.lstat()
            except FileNotFoundError:
                return True
            # Windows directory junctions can look like ordinary directories.
            if getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                return False
            if index < len(parts) and not stat.S_ISDIR(info.st_mode):
                return False
        return (stat.S_ISREG(info.st_mode) and info.st_size == size and
                contracts.file_sha(current) == source['sha256'])
    except OSError:
        return False


def _check_inventory(bundle, scene, result, files):
    contracts, _, _ = _production()
    inventory = bundle['inventory']
    for track in result.values():
        source = track['audio'][0]['file']
        path = source['path']
        _fail_unless((path not in inventory or inventory[path]['sha256'] == source['sha256']) and
                     _can_place_wav(bundle['root'], source, len(files[path])), 'FOLEY_EXISTS',
                     'The project path is blocked, linked, unreadable or contains different content.', asset=path,
                     correction='Check the path and its parent folders. Preserve existing takes before moving them.')
    new_paths = files.keys() - inventory.keys()
    required = len(inventory) + len(new_paths)
    max_assets = bundle['project']['limits']['max_assets']
    _fail_unless(required <= max_assets, 'FOLEY_LIMIT', 'The foley tracks would exceed the project asset limit.',
                 expected=max_assets, observed=required,
                 correction=f'Reduce the number of assets or raise max_assets to at least {required}.')

    # Project the documented scene rewrite without editing the loaded shots.
    shots = []
    for shot in scene['shots']:
        if shot['id'] in result:
            shot = {**shot, 'audio': shot['audio'] + result[shot['id']]['audio']}
        shots.append(shot)
    scene_bytes = len(json.dumps({**scene, 'shots': shots}, indent=2).encode('utf-8')) + 1
    _fail_unless(scene_bytes <= contracts.MAX_MANIFEST_BYTES, 'FOLEY_LIMIT',
                 'The scene with foley would exceed the manifest size limit.',
                 expected=contracts.MAX_MANIFEST_BYTES, observed=scene_bytes, correction='Split the scene.')
    scene_path = bundle['paths']['scenes'][scene['id']]
    # The import updates the project entry only. Other references must keep
    # their original hashes, for example when a scene is provenance evidence.
    references = {ref['path'] for manifest in (bundle['cast'], *bundle['clips'].values(), *bundle['scenes'])
                  for ref, _ in contracts._walk_refs(manifest)}
    root = bundle['root']
    try:
        scene_info = (root / scene_path).stat()
        shared = scene_path in references or any(
            os.path.samestat(scene_info, (root / path).stat()) for path in references)
    except OSError:
        shared = None
    _fail_unless(shared is not None, 'FOLEY_PROJECT', 'The project sources could not be checked.')
    _fail_unless(not shared, 'FOLEY_EXISTS', 'Another project source depends on the original scene hash.',
                 correction='Preserve the referenced scene and edit a separate copy.')
    projected = sum(item['bytes'] for item in inventory.values()) - inventory[scene_path]['bytes']
    projected += scene_bytes + sum(len(files[path]) for path in new_paths)
    _fail_unless(projected <= contracts.MAX_PROJECT_BYTES, 'FOLEY_LIMIT',
                 'The foley tracks would exceed the project source size limit.',
                 expected=contracts.MAX_PROJECT_BYTES, observed=projected,
                 correction='Reduce the size of the project sources.')


def cue_sheet(bundle, *, scene_id=None, shot_id=None, seed=0, footstep='footstep_soft', sample_rate=None):
    """Return the cue sheet and WAV payloads for one scene or shot of a loaded project.

    Each shot gets one track however many steps it has, because a render mixes
    at most 32 tracks for a whole scene.
    """
    _fail_unless((scene_id is None) != (shot_id is None), 'FOLEY_TARGET', 'Choose one scene or one shot.')
    scene = next((item for item in bundle['scenes'] if item['id'] == scene_id or
                  any(shot['id'] == shot_id for shot in item['shots'])), None)
    _fail_unless(scene is not None, 'FOLEY_TARGET', 'The project has no scene or shot with that ID.',
                 correction='List the IDs with production.py validate.')
    _fail_unless(footstep in ('footstep_soft', 'footstep_stone'), 'FOLEY_SOUND',
                 'The footstep must be footstep_soft or footstep_stone.')
    _check_sound(footstep, seed, 48000 if sample_rate is None else sample_rate)
    shots = [shot for shot in scene['shots'] if shot_id in (None, shot['id'])]
    _fail_unless(not any(audio['id'] == 'foley' for shot in shots for audio in shot['audio']), 'FOLEY_EXISTS',
                 'A chosen shot already has a foley track.', correction='Remove that track first.')
    _, _, render = _production()
    events, remaining = {}, MAX_CUES
    for shot in shots:
        events[shot['id']] = shot_events(bundle, shot['id'], remaining=remaining)
        remaining -= len(events[shot['id']])
    # An empty cue sheet would look like finished foley.
    _fail_unless(remaining < MAX_CUES, 'FOLEY_EMPTY', 'There is no visible footfall or prop handoff to place a sound on.',
                 correction='Author foot contacts in the clips or ownership changes in the shot.')
    tracks = sum(len(shot['audio']) for shot in scene['shots']) + sum(map(bool, events.values()))
    _fail_unless(tracks <= render.MAX_AUDIO_TRACKS, 'FOLEY_LIMIT',
                 'The scene would have more audio tracks than a render mixes.',
                 expected=render.MAX_AUDIO_TRACKS, observed=tracks, correction='Combine or remove tracks in the scene.')
    existing = _existing_rate(bundle, scene['shots'])
    rate = sample_rate or existing or 48000
    _fail_unless(existing in (None, rate), 'FOLEY_RATE', 'The sample rate differs from the audio already in the scene.',
                 expected=existing, observed=rate, correction='Leave the sample rate out to match that audio.')
    _check_mix_size(bundle, scene['shots'], rate, events)
    result, files = {}, {}
    scene_start = 0
    for shot in scene['shots']:
        if shot_events_to_mix := events.get(shot['id']):
            result[shot['id']], payload = _track(bundle, shot, shot_events_to_mix, footstep, seed, rate,
                                                 scene_start=scene_start)
            files[result[shot['id']]['audio'][0]['file']['path']] = payload
        scene_start += shot['duration_frames']
    _check_inventory(bundle, scene, result, files)
    return {'schema_version': 1, 'kind': 'foley-cue-sheet', 'version': VERSION, 'origin': ORIGIN,
            'project_id': bundle['project']['id'], 'scene_id': scene['id'], 'fixture': bundle['project']['fixture'],
            'fps': bundle['project']['render']['fps'], 'seed': seed, 'footstep': footstep, 'sample_rate': rate,
            'listened': False, 'shots': result}, files


def _child_directory(stack, parent, name, *, create=False):
    if os.name == 'nt':
        return stack.enter_context(parent.pin_child(name, create=create))
    if create:
        os.mkdir(name, dir_fd=parent)
    search = getattr(os, 'O_PATH', getattr(os, 'O_SEARCH', os.O_RDONLY))
    child = os.open(name, search | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    stack.callback(os.close, child)
    return child


def _output_parent(stack, path, project_root):
    """Check each held ancestor before creating anything below it."""
    project = project_root.stat() if project_root is not None else None
    path = atomic_publish.macos_system_path(path.absolute())
    if '..' in path.parts:
        raise ValueError('Output paths cannot traverse parents.')
    if os.name == 'nt':
        from atomic_windows import pinned_directory
        parent = stack.enter_context(pinned_directory(path.anchor))
    else:
        parent = stack.enter_context(atomic_publish.pinned_directory_fd(path.anchor, search_only=True))
    for part in (None, *path.parts[1:]):
        if part is not None:
            try:
                parent = _child_directory(stack, parent, part)
            except FileNotFoundError:
                parent = _child_directory(stack, parent, part, create=True)
        if project is not None:
            info = parent.path.stat() if os.name == 'nt' else os.fstat(parent)
            if os.path.samestat(project, info):
                raise ValueError('Choose a destination outside the project.')
    return parent


def _verify_staged(stream, data):
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode) or info.st_size != len(data):
        raise OSError('The staged file has the wrong type or size.')
    digest = hashlib.sha256()
    while block := stream.read(65536):
        digest.update(block)
    if digest.digest() != hashlib.sha256(data).digest():
        raise OSError('The staged file differs from the generated bytes.')


def _stage_sound(held, data):
    with open(held, 'wb', closefd=False) as stream:
        stream.write(data)
    with open(held, 'rb', closefd=False) as stream:
        stream.seek(0)
        _verify_staged(stream, data)


def _cue_file(stage, tracks, path, mode):
    parent = stage if path == 'cue-sheet.json' else tracks
    name = Path(path).name
    if os.name == 'nt':
        child = parent.path / name
        if mode == 'rb' and child.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise OSError('The staged file was replaced by a link.')
        return child.open(mode)

    def open_at(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)

    return open(name, mode, opener=open_at)


def _write_cues(stage, files):
    with ExitStack() as stack:
        audio = _child_directory(stack, stage, 'audio', create=True)
        tracks = _child_directory(stack, audio, 'foley', create=True)
        for path, data in files.items():
            with _cue_file(stage, tracks, path, 'xb') as stream:
                stream.write(data)


def _stage_cues(stage, files):
    _write_cues(stage, files)
    # Reopen the final tree from the held payload after all writers have closed.
    with ExitStack() as stack:
        audio = _child_directory(stack, stage, 'audio')
        tracks = _child_directory(stack, audio, 'foley')

        def names(parent):
            if os.name == 'nt':
                return set(os.listdir(parent.path))
            # A search-only directory descriptor cannot be listed directly.
            fd = os.open('.', os.O_RDONLY | os.O_DIRECTORY, dir_fd=parent)
            stack.callback(os.close, fd)
            return set(os.listdir(fd))

        if (names(stage) != {'cue-sheet.json', 'audio'} or names(audio) != {'foley'}
                or names(tracks) != {Path(path).name for path in files if path != 'cue-sheet.json'}):
            raise OSError('The staged cue folder changed.')
        for path, data in files.items():
            with _cue_file(stage, tracks, path, 'rb') as stream:
                _verify_staged(stream, data)


def _publish(destination, payload, *, project_root=None):
    """Publish a single WAV or a cue directory through the checked parent."""
    destination = Path(destination)
    _fail_unless('\0' not in str(destination), 'FOLEY_OUTPUT', 'The destination is not a valid name.')
    _fail_unless(not os.path.lexists(destination), 'FOLEY_EXISTS', 'The destination already exists.',
                 correction='Choose a new path; existing files are never replaced.')
    published = False
    try:
        if os.name == 'nt':
            from atomic_windows import private_file, validate_destination
            destination = validate_destination(destination)
        with ExitStack() as stack:
            parent = _output_parent(stack, destination.parent, project_root)
            if os.name == 'nt':
                if isinstance(payload, bytes):
                    stage = stack.enter_context(private_file(parent.path))
                    _stage_sound(stage.fd, payload)
                else:
                    stage = stack.enter_context(atomic_publish.windows_private_stage(parent.path, prefix='.hatch-foley-'))
                    _stage_cues(stage, payload)
                stage.publish_to(parent.path / destination.name)
            else:
                stage = stack.enter_context(atomic_publish.private_stage_fd(parent, prefix='.hatch-foley-'))
                if isinstance(payload, bytes):
                    held = os.open('payload', os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                   0o666, dir_fd=stage)
                    stack.callback(os.close, held)
                    _stage_sound(held, payload)
                else:
                    held = _child_directory(stack, stage, 'payload', create=True)
                    _stage_cues(held, payload)
                named = os.stat('payload', dir_fd=stage, follow_symlinks=False)
                if not os.path.samestat(os.fstat(held), named):
                    raise OSError('The staged output changed.')
                atomic_publish.rename_no_replace_at(stage, 'payload', parent, destination.name)
            published = True
    except (OSError, ValueError, RuntimeError):
        # Once published, cleanup failure cannot roll back the rename.
        pass
    if not published:
        # No local path survives in the error's context.
        raise RigError('FOLEY_OUTPUT', 'The output could not be written.', stage='foley',
                       correction='Choose a new path in a writable location outside the project.')


def write_sound(sound, destination, *, seed=0, sample_rate=48000, duration_s=None):
    """Write one sound into a new WAV file."""
    samples = synthesize(sound, seed=seed, sample_rate=sample_rate, duration_s=duration_s)
    payload = wav_bytes(samples, sample_rate)
    _publish(destination, payload)
    return {'ok': True, 'version': VERSION, 'origin': ORIGIN, 'sound': sound, 'seed': seed,
            'sample_rate': sample_rate, 'sample_count': len(samples),
            'sha256': hashlib.sha256(payload).hexdigest(), 'listened': False}


def export_cues(project, destination, **options):
    """Validate a project and write cue-sheet.json and its WAV files into a new folder."""
    contracts, _, _ = _production()
    try:
        # Decoder warnings can include local paths and break the CLI's JSON.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            warnings.simplefilter('error', contracts.Image.DecompressionBombWarning)
            bundle = contracts.load_project(project)
    except Exception:  # A damaged image can raise almost anything from its decoder.
        bundle = None
    _fail_unless(bundle is not None, 'FOLEY_PROJECT', 'The project could not be read or is not valid.',
                 correction='Run production.py validate on the project to see what is wrong.')
    sheet, files = cue_sheet(bundle, **options)

    payload = {'cue-sheet.json': json.dumps(sheet, indent=2).encode() + b'\n', **files}
    _publish(destination, payload, project_root=bundle['root'])
    return {'ok': True, **{key: sheet[key] for key in ('project_id', 'scene_id', 'fixture', 'seed', 'sample_rate')},
            'cues': {shot: len(value['cues']) for shot, value in sheet['shots'].items()},
            'files': ['cue-sheet.json', *files], 'listened': False}


def _parse_duration(token):
    # Decimal ignores misplaced underscores. Only allow them between digits, as float did.
    if re.search(r'(?<!\d)_|_(?!\d)', token):
        raise argparse.ArgumentTypeError('Invalid duration.')
    try:
        return Decimal(token)
    except InvalidOperation:
        raise argparse.ArgumentTypeError('Invalid duration.') from None


class _FoleyParser(argparse.ArgumentParser):
    def error(self, message):
        # The default message can include arbitrary arguments and local paths.
        raise RigError('FOLEY_USAGE', 'Invalid foley arguments.', stage='foley',
                       correction='Run production_foley.py --help for usage.')


def main(argv=None):
    parser = _FoleyParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    single = commands.add_parser('synthesize', help='Write one sound to a new WAV file.')
    single.add_argument('--sound', required=True, choices=SOUNDS)
    single.add_argument('--duration-s', type=_parse_duration, help='Seconds; default is the natural length of the sound.')
    sheet = commands.add_parser('cues', help='Write a cue sheet and WAV files for a production project.')
    sheet.add_argument('--project', required=True)
    target = sheet.add_mutually_exclusive_group(required=True)
    target.add_argument('--scene')
    target.add_argument('--shot')
    sheet.add_argument('--footstep', default='footstep_soft', choices=[name for name in SOUNDS if 'footstep' in name])
    for command in (single, sheet):
        command.add_argument('--destination', required=True, help='New path; an existing one is never replaced.')
        command.add_argument('--seed', type=int, default=0)
        command.add_argument('--sample-rate', type=int, choices=SAMPLE_RATES,
                             help='Default 48000; a cue sheet follows the audio already in the scene.')
    try:
        args = parser.parse_args(argv)
        if args.command == 'synthesize':
            result = write_sound(args.sound, args.destination, seed=args.seed,
                                 sample_rate=args.sample_rate or 48000, duration_s=args.duration_s)
        else:
            result = export_cues(args.project, args.destination, scene_id=args.scene, shot_id=args.shot,
                                 seed=args.seed, footstep=args.footstep, sample_rate=args.sample_rate)
    except RigError as exc:
        print(json.dumps({'ok': False, 'error': exc.report}, indent=2, allow_nan=False), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
