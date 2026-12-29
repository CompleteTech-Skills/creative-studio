"""Seeded foley samples, and their placement on the events of synthetic 2D projects."""
from array import array
import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import traceback
import tracemalloc
import unittest
from unittest import mock
import warnings
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import production_contracts as contracts
import production_foley as foley
import production_performance as performance
import production_render as render
from production_contracts import load_project, validate_structure
from production_fixture import build_fixture_project, refresh_project_hashes
from production_render import audio_fixture, render_scene, sample_at_frame, validate_render
from rig_errors import RigError

# Recorded on Linux. Only exactly rounded arithmetic is used, so every platform must agree.
GOLDEN = {
    ('footstep_soft', 24000): '1fc03455b5b4b177c3bf6035eb7a4862793f6b60792ec3e37b33748be1d7d4b7',
    ('footstep_soft', 48000): 'f1cb22bb5bc34015a90f8452661db415ded7bc01017c7251cf0756dd61ff195f',
    ('footstep_stone', 24000): 'dc1fe906b893807e855d0f1c1c3b3e20c4db26244d38a89e37fdd87bb461361f',
    ('footstep_stone', 48000): 'd74ffaf74258e36db7108bd8c7e85b3657ee7d25382f4dc5b841f114d1f4ada7',
    ('prop_handoff_tap', 24000): '30b7bffcbe72f8fe1ed2ee834e44bf1fdb43635eafa61eb8a825a868b4fd6c57',
    ('prop_handoff_tap', 48000): 'd482540791eb3fc24711265b79464bc83755ed2146fc545b9c117e6017a6d38f',
    ('servo_whir', 24000): '2912445908bfe0afbd62e796114e2a3b14702eb507a6f68bf469ece1c50028f3',
    ('servo_whir', 48000): 'a7cb6d493c9fcce7beb5baf617d325d67f07c1a24e53ce991baf2d8c47358fc0',
    ('chime_gentle', 24000): '95a345b582ad216c1ae867de28a114efa73a6175d1fc3237326ef28ff2dca07d',
    ('chime_gentle', 48000): 'd17104069c6a06d304b41e77219d04260af91ecdf412514ae2c7d4f6618ca753',
}


def crest(samples):
    return max(map(abs, samples)) / math.sqrt(sum(value * value for value in samples) / len(samples))


def brightness(samples, rate):
    """Zero crossings per second."""
    return sum((a < 0) != (b < 0) for a, b in zip(samples, samples[1:])) * rate / len(samples)


class SynthesisTests(unittest.TestCase):
    def test_long_mix_does_not_need_a_python_index_per_sample(self):
        # A run of nonzero samples with a one-unit rounding residue.
        count = 100000
        tracing = tracemalloc.is_tracing()
        if not tracing:
            tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            samples = foley._quantize(1 if n % 2 else -1 for n in range(count + 1))
            peak = tracemalloc.get_traced_memory()[1] - before
        finally:
            if not tracing:
                tracemalloc.stop()
        self.assertEqual(0, sum(samples))
        self.assertLess(peak, count * 10)

    def test_every_sound_is_exact_unclipped_centered_and_silent_at_both_ends(self):
        for sound in foley.SOUNDS:
            for rate in foley.SAMPLE_RATES:
                for duration in (.01, 1 / 60, .1, .25, 1.0004, None):
                    with self.subTest(sound=sound, rate=rate, duration=duration):
                        samples = foley.synthesize(sound, seed=5, sample_rate=rate, duration_s=duration)
                        seconds = foley.SOUNDS[sound][1] if duration is None else duration
                        self.assertEqual(round(seconds * rate), len(samples))
                        self.assertEqual(0, sum(samples))
                        self.assertEqual((0, 0), (samples[0], samples[-1]))
                        peak = max(map(abs, samples))
                        self.assertAlmostEqual(foley.PEAK, peak, delta=1)
                        # No step into the sound or out of it.
                        edge = max(2, min(rate // 1000, len(samples) // 100))
                        self.assertLess(max(map(abs, samples[:2])), peak * .06)
                        self.assertLess(max(map(abs, samples[-edge:])), peak * .02)

    def test_a_sound_decays_and_a_long_clip_ends_in_true_silence(self):
        for sound in ('footstep_soft', 'footstep_stone', 'prop_handoff_tap', 'chime_gentle'):
            with self.subTest(sound=sound):
                samples = foley.synthesize(sound, seed=2, duration_s=8)
                parts = [max(map(abs, samples[start:start + 9600])) for start in range(0, len(samples), 9600)]
                self.assertEqual(foley.PEAK, max(parts[0], foley.PEAK - 1))
                self.assertTrue(all(b <= a for a, b in zip(parts, parts[1:])), parts)
                self.assertEqual(0, parts[-1])
        motor = foley.synthesize('servo_whir', duration_s=2)
        self.assertGreater(max(map(abs, motor[48000:50000])), foley.PEAK // 3)

    def test_the_sounds_differ_in_the_way_their_names_say(self):
        def bright(sound):
            return sum(brightness(foley.synthesize(sound, seed=seed, duration_s=.05), 48000) for seed in range(6))
        self.assertGreater(bright('footstep_stone'), 2 * bright('footstep_soft'))
        self.assertGreater(crest(foley.synthesize('footstep_stone')), 2 * crest(foley.synthesize('servo_whir')))

    def test_short_clicks_are_tamed(self):
        for sound in ('footstep_soft', 'footstep_stone', 'prop_handoff_tap', 'servo_whir'):
            tamed = foley.synthesize(sound, seed=1)
            with mock.patch.dict(foley.SOUNDS, {sound: (*foley.SOUNDS[sound][:3], 0.0)}):
                plain = foley.synthesize(sound, seed=1)
            with self.subTest(sound=sound):
                self.assertLess(crest(tamed), crest(plain) * .92)

    def test_the_seed_decides_every_byte(self):
        seen = set()
        for sound in foley.SOUNDS:
            for rate in foley.SAMPLE_RATES:
                payload = foley.wav_bytes(foley.synthesize(sound, seed=7, sample_rate=rate), rate)
                again = foley.wav_bytes(foley.synthesize(sound, seed=7, sample_rate=rate), rate)
                other = foley.wav_bytes(foley.synthesize(sound, seed=8, sample_rate=rate), rate)
                self.assertEqual(payload, again)
                self.assertNotEqual(payload, other)
                digest = hashlib.sha256(payload).hexdigest()
                with self.subTest(sound=sound, rate=rate):
                    self.assertEqual(GOLDEN.get((sound, rate)), digest)
                seen.add(digest)
        self.assertEqual(10, len(seen))

    def test_the_platform_math_library_is_not_used(self):
        class Exact:
            pi, fsum, floor = math.pi, math.fsum, math.floor
        with mock.patch.object(foley, 'math', Exact):
            for sound in foley.SOUNDS:
                foley.synthesize(sound)

    def test_series_match_the_real_functions(self):
        for frequency in (20, 440, 7999, 12000):
            cosine, sine = foley._turn(frequency, 24000)
            self.assertAlmostEqual(math.cos(math.tau * frequency / 24000), cosine, delta=1e-12)
            self.assertAlmostEqual(math.sin(math.tau * frequency / 24000), sine, delta=1e-12)
        for seconds in (1e-5, .001, .5, 60):
            self.assertAlmostEqual(math.exp(-1 / (seconds * 24000)), foley._decay(seconds, 24000), delta=1e-12)

    def test_unsupported_requests_are_refused(self):
        for code, options in (('FOLEY_SOUND', {'sound': 'thunder'}), ('FOLEY_SOUND', {'sound': ['x']}),
                              ('FOLEY_SEED', {'seed': -1}), ('FOLEY_SEED', {'seed': 2 ** 32}),
                              ('FOLEY_SEED', {'seed': True}), ('FOLEY_SEED', {'seed': '1'}),
                              ('FOLEY_RATE', {'sample_rate': 44100}), ('FOLEY_RATE', {'sample_rate': 48000.0}),
                              ('FOLEY_DURATION', {'duration_s': 0}), ('FOLEY_DURATION', {'duration_s': .0099}),
                              ('FOLEY_DURATION', {'duration_s': 10.1}), ('FOLEY_DURATION', {'duration_s': math.nan}),
                              ('FOLEY_DURATION', {'duration_s': math.inf}), ('FOLEY_DURATION', {'duration_s': True}),
                              ('FOLEY_DURATION', {'duration_s': '1'})):
            with self.subTest(**options), self.assertRaises(RigError) as caught:
                foley.synthesize(**{'sound': 'chime_gentle', **options})
            self.assertEqual(code, caught.exception.report['code'])


class CueTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='hatch-foley-')
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve()
        self.root = self.home / 'project'
        build_fixture_project(self.root)

    def read(self, name):
        return json.loads((self.root / name).read_text(encoding='utf-8'))

    def write(self, name, value):
        (self.root / name).write_text(json.dumps(value), encoding='utf-8')
        refresh_project_hashes(self.root)

    @contextlib.contextmanager
    def edit(self, name):
        value = self.read(name)
        yield value
        self.write(name, value)

    def feet(self, *spans, mode='once', actor='a', duration=12):
        """Give one actor foot contacts, given as (start, end) or (start, end, component, anchor)."""
        with self.edit(f'idle-{actor}.json') as clip:
            clip['mode'], clip['duration_frames'] = mode, duration
            clip['completion'] = 'loop' if mode == 'loop' else 'hold'
            clip['exit_points'] = [{'frame': duration - 1, 'pose': 'standing'}]
            clip['tracks'] = {}
            clip['events'] = [event for event in clip['events'] if event['frame'] < duration]
            clip['interruptions'] = {**clip['interruptions'], 'policy': 'any', 'frames': []}
            clip['contacts'] = [{'start_frame': span[0], 'end_frame': span[1], 'kind': 'foot', 'target': 'ground',
                                  'component': (*span, 'body', 'foot')[2], 'anchor': (*span, 'body', 'foot')[3]}
                                 for span in spans]

    def steps(self, shot='exchange', actor='a'):
        events = foley.shot_events(load_project(self.root), shot)
        return [event['frame'] for event in events if event.get('instance') == actor]

    def speak(self, rate=24000, shot=0, identity='line', start=0):
        audio = audio_fixture(self.root / 'audio' / (identity + '.wav'), duration_frames=4, sample_rate=rate)
        with self.edit('first-scene.json') as scene:
            scene['shots'][shot]['audio'].append({
                'id': identity, 'speaker': 'a', 'text': 'Hello.', 'gain': 1, 'start_frame': start,
                'file': {'path': f'audio/{identity}.wav', 'sha256': audio['sha256']}, 'duration_frames': 4,
                'provenance': audio['provenance'], 'mouth_cues': []})

    def second_shot(self):
        with self.edit('first-scene.json') as scene:
            scene['shots'].append({**copy.deepcopy(scene['shots'][0]), 'id': 'answer'})

    def export(self, **options):
        folder = Path(tempfile.mkdtemp(dir=self.home)) / 'cues'
        result = foley.export_cues(self.root, folder, **(options or {'scene_id': 'first-scene'}))
        return result, json.loads((folder / 'cue-sheet.json').read_text(encoding='utf-8')), folder

    def rejects(self, code, call, *args, **options):
        """Expect one coded error that names no local path, also in chained errors and tracebacks."""
        with self.assertRaises(RigError) as caught:
            call(*args, **options)
        error = caught.exception
        self.assertEqual((code, 'foley'), (error.report['code'], error.report['stage']))
        self.assertIsNone(error.__cause__)
        self.assertIsNone(error.__context__)
        shown = json.dumps(error.report) + ''.join(traceback.format_exception_only(type(error), error))
        self.assertNotIn(self.home.name, shown)
        return error.report

    def test_footfalls_follow_the_contacts_of_the_clip(self):
        self.feet((3, 6), (8, 12))
        with self.edit('idle-a.json') as clip:
            clip['contacts'].append({'start_frame': 5, 'end_frame': 7, 'kind': 'hand',
                                     'target': 'cup', 'component': 'hand', 'anchor': 'grip'})
        self.assertEqual([3, 8], self.steps())
        self.assertEqual([], self.steps(actor='b'))

    def test_a_looping_walk_steps_once_per_contact_in_every_cycle(self):
        self.feet((0, 3), (3, 6, 'hand', 'grip'), mode='loop', duration=7)
        self.assertEqual([0, 3, 7, 10], self.steps())

    def test_a_planted_foot_makes_no_sound(self):
        for spans, mode in ((((0, 12),), 'once'), (((0, 12),), 'loop'), (((9, 12), (0, 3)), 'loop'),
                            (((0, 5), (5, 12)), 'once'), (((0, 1),), 'once')):
            with self.subTest(spans=spans, mode=mode):
                build_fixture_project(self.root)
                self.feet(*spans, mode=mode)
                self.assertEqual([9] if (9, 12) in spans else [], self.steps())

    def test_position_continuity_uses_the_last_displayed_frame_in_both_exports(self):
        # Frame 11 is planted (local 1), but frame 12 and the loop end are clear.
        for actor in ('a', 'b'):
            self.feet((0, 2), mode='loop', duration=10, actor=actor)
        self.second_shot()
        with self.edit('first-scene.json') as scene:
            scene['continuity'].append({'from_shot': 'exchange', 'to_shot': 'answer',
                'characters': ['a@1.0.0'], 'requirements': ['position'], 'note': 'A stays planted.'})
        for target in ({'scene_id': 'first-scene'}, {'shot_id': 'answer'}):
            with self.subTest(target=target):
                _, sheet, _ = self.export(**target)
                cues = sheet['shots']['answer']['cues']
                self.assertEqual([(0, 'b'), (10, 'a'), (10, 'b')],
                                 [(cue['frame'], cue['instance']) for cue in cues if cue['event'] == 'foot_contact'])

    def test_position_continuity_follows_a_unique_actor_across_scenes(self):
        self.feet((0, 2), mode='loop', duration=10)
        with self.edit('second-scene.json') as scene:
            scene['shots'][0]['instances'][0]['id'] = 'returning'
            scene['shots'][0]['instances'][1]['bindings']['partner'] = 'returning'
        self.assertEqual([10], self.steps('reuse', 'returning'))
        # The same cut after release really does start a contact, even in a one-shot clip.
        self.feet((0, 2))
        self.assertEqual([0], self.steps('reuse', 'returning'))

    def test_a_cut_between_clips_is_not_a_step(self):
        self.feet((2, 12))
        with self.edit('first-scene.json') as scene:
            scene['shots'][0]['duration_frames'] = 30
            clips = scene['shots'][0]['instances'][0]['clips']
            clips[0]['end_frame'] = 12
            clips.append({**clips[0], 'start_frame': 12, 'end_frame': 24})
        # The foot lifts on frame 12 because the second clip starts with it raised.
        self.assertEqual([2, 14], self.steps())
        with self.edit('idle-a.json') as clip:
            clip['contacts'][-1]['start_frame'] = 0
        self.assertEqual([], self.steps())

    def test_a_cut_requires_evidence_for_the_same_foot(self):
        self.feet((0, 2))
        with self.edit('cast.json') as cast:
            part = next(part for part in cast['characters'][0]['components'] if part['id'] == 'hand')
            part['anchors']['foot'] = part['anchors']['grip']
        prelude = self.read('idle-a.json')
        prelude['id'] = 'prelude'
        self.write('prelude.json', prelude)
        with self.edit('project.json') as project:
            project['clips'].append({'path': 'prelude.json', 'sha256': '0' * 64})
        with self.edit('second-scene.json') as scene:
            scene['continuity'] = []  # Isolate the clip cut from the previous scene.
            clips = scene['shots'][0]['instances'][0]['clips']
            clips[0]['start_frame'] = 4
            clips.insert(0, {**clips[0], 'clip': 'prelude@1.0.0', 'start_frame': 0, 'end_frame': 4})

        for component, anchor, start, expected in (('body', 'hand', 0, []), ('hand', 'foot', 0, []),
                                                   ('body', 'foot', 0, [4]), ('body', 'foot', 8, [])):
            with self.subTest(component=component, anchor=anchor, start=start):
                with self.edit('prelude.json') as clip:
                    clip['contacts'][0].update(component=component, anchor=anchor, start_frame=start, end_frame=start + 2)
                self.assertEqual(expected, self.steps(shot='reuse'))

    def test_a_retained_pose_does_not_start_a_footstep(self):
        with self.edit('first-scene.json') as scene:
            shot = scene['shots'][0]
            prop = shot['props'][0]
            prop.update(owner='b', attachment=prop['ownership'][0]['attachment'], ownership=[])
            shot['interactions'] = []
        for mode, completion, expected in (('once', 'return-to-start', []), ('loop', 'loop', [0])):
            with self.subTest(mode=mode):
                self.feet((0, 1), mode=mode, duration=4)
                with self.edit('idle-a.json') as clip:
                    clip['completion'] = completion
                with self.edit('first-scene.json') as scene:
                    scene['shots'][0]['instances'][0]['clips'][0]['end_frame'] = 4
                self.assertEqual(expected, self.steps())
                with self.edit('first-scene.json') as scene:
                    clips = scene['shots'][0]['instances'][0]['clips']
                    clips.append({**clips[0], 'start_frame': 8, 'end_frame': 12})
                self.assertEqual(expected, self.steps())
                with self.edit('first-scene.json') as scene:
                    clips = scene['shots'][0]['instances'][0]['clips']
                    clips.pop()
                    clips[0]['end_frame'] = 8
                self.assertEqual([0, 4] if mode == 'loop' else [], self.steps())

    def test_an_unmarked_clip_entry_only_sounds_when_the_foot_comes_down(self):
        idle = self.read('idle-a.json')
        idle['id'] = 'prelude'
        idle['interruptions'].update(policy='any', frames=[])
        self.write('prelude.json', idle)  # Contains a hand contact, but no foot contacts.
        with self.edit('project.json') as project:
            project['clips'].append({'path': 'prelude.json', 'sha256': '0' * 64})
        self.feet((0, 2), (4, 8))
        for after_idle in (False, True):
            with self.edit('second-scene.json') as scene:
                clips = scene['shots'][0]['instances'][0]['clips']
                clips[0]['start_frame'] = 4
                if after_idle:
                    clips.insert(0, {**clips[0], 'clip': 'prelude@1.0.0', 'start_frame': 0, 'end_frame': 4})
            for offset, expected in (([0, 0], [8]), ([-.34, 0], [8]), ([0, 1], [8]),
                                     ([0, -.005], [8]), ([-5, -.02], [4, 8])):
                with self.subTest(after_idle=after_idle, prior_offset=offset):
                    with self.edit('second-scene.json') as scene:
                        scene['shots'][0]['instances'][0]['tracks'] = {'body': {'body': {'offset': {
                            'interpolation': 'step', 'keys': [{'frame': 0, 'value': [0, 0]},
                                {'frame': 3, 'value': offset}, {'frame': 4, 'value': [0, 0]}]}}}}
                    self.assertEqual(expected, self.steps(shot='reuse'))

    def test_exact_stillness_threshold_is_silent(self):
        self.feet((0, 2))
        with self.edit('second-scene.json') as scene:
            # At world Y=100, subtracting 99.99 rounds just above .01.
            scene['continuity'] = []
            actor = scene['shots'][0]['instances'][0]
            actor['position'][1] = 100
            actor['clips'][0]['start_frame'] = 4
            actor['tracks'] = {'root': {'offset': {'interpolation': 'step',
                'keys': [{'frame': 0, 'value': [0, -.01]}, {'frame': 4, 'value': [0, 0]}]}}}
        self.assertEqual([], self.steps(shot='reuse'))

    def test_a_hidden_actor_makes_no_sound(self):
        self.feet((3, 6), (8, 12))
        with self.edit('first-scene.json') as scene:
            scene['shots'][0]['instances'][0]['tracks'] = {'root': {'visible': {
                'interpolation': 'step', 'keys': [{'frame': 0, 'value': False}, {'frame': 5, 'value': True}]}}}
        self.assertEqual([8], self.steps())

    def test_a_hidden_foot_or_its_hidden_parent_makes_no_sound(self):
        self.feet((3, 6, 'hand', 'grip'), (8, 12, 'hand', 'grip'))
        for component in ('hand', 'body'):
            with self.subTest(component=component):
                with self.edit('first-scene.json') as scene:
                    scene['shots'][0]['instances'][0]['tracks'] = {'body': {component: {'visible': {
                        'interpolation': 'step', 'keys': [{'frame': 0, 'value': True},
                            {'frame': 2, 'value': False}, {'frame': 5, 'value': True}]}}}}
                self.assertEqual([8], self.steps())

    # Only flag this test module as big-endian. wave and array share native order.
    @mock.patch(__name__ + '.sys', byteorder='big')
    def test_a_handoff_is_heard_when_the_prop_changes_owner(self, _host):
        result, sheet, folder = self.export()
        self.assertEqual({'exchange': 1}, result['cues'])
        cue = sheet['shots']['exchange']['cues'][0]
        self.assertEqual((6, 'handoff', 'cup-object', 'handoff', 'prop_handoff_tap', 24000),
                         tuple(cue[key] for key in ('frame', 'event', 'prop', 'interaction', 'sound', 'start_sample')))
        # The listed seed and length recreate the sound on their own.
        with wave.open(str(folder / sheet['shots']['exchange']['audio'][0]['file']['path'])) as source:
            mixed = array('h', source.readframes(source.getnframes()))
        alone = foley.synthesize('prop_handoff_tap', seed=cue['seed'], duration_s=cue['sample_count'] / 48000)
        self.assertEqual(alone, mixed[:len(alone)])
        self.assertFalse(any(mixed[len(alone):]))

    def test_handoffs_use_prop_visibility_at_the_event_frame(self):
        for visible in (False, True):
            with self.subTest(visible_at_handoff=visible):
                with self.edit('first-scene.json') as scene:
                    scene['shots'][0]['props'][0]['tracks']['visible'] = {
                        'interpolation': 'step', 'keys': [{'frame': 0, 'value': not visible},
                                                         {'frame': 6, 'value': visible}]}
                events = foley.shot_events(load_project(self.root), 'exchange')
                self.assertEqual([6] if visible else [], [event['frame'] for event in events])

    # Only flag this test module as big-endian. wave and array share native order.
    @mock.patch(__name__ + '.sys', byteorder='big')
    def test_records_fit_the_contract_and_render_at_the_exact_samples(self, _host):
        self.feet((3, 6), (8, 12))
        self.feet((3, 9), actor='b')
        self.speak()
        self.second_shot()
        with self.edit('project.json') as project:
            project['render'].update(width=32, height=20, fps={'numerator': 30000, 'denominator': 1001})
        result, sheet, folder = self.export(scene_id='first-scene', seed=9, footstep='footstep_stone')
        self.assertEqual({'exchange': 4, 'answer': 4}, result['cues'])
        self.assertEqual(24000, sheet['sample_rate'])  # follows the dialogue
        self.assertIs(result['listened'], False)
        self.assertIs(sheet['listened'], False)
        _, selected, _ = self.export(shot_id='answer', seed=9, footstep='footstep_stone')
        self.assertEqual({'answer': sheet['shots']['answer']}, selected['shots'])
        payloads = {name: (folder / name).read_bytes() for name in result['files'][1:]}
        self.assertEqual(2, len(payloads))
        with self.edit('first-scene.json') as scene:
            for shot in scene['shots']:
                for record in sheet['shots'][shot['id']]['audio']:
                    validate_structure(record, 'audio')
                    self.assertEqual('synthetic-foley', record['provenance']['origin'])
                    self.assertEqual('synthetic-foley', record['provenance']['operation']['kind'])
                    self.assertIs(record['provenance']['fixture'], True)
                    self.assertEqual(9, json.loads(record['provenance']['operation']['note'])['seed'])
                    self.assertEqual(1, record['gain'])
                    self.assertIsNone(record['speaker'])
                    self.assertEqual('[footsteps, prop handoff]', record['text'])
                    shot['audio'].append(record)
                shot['audio'] = [item for item in shot['audio'] if item['id'] == 'foley']
        for name, payload in payloads.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_bytes(payload)
        manifest = render_scene(load_project(self.root), 'first-scene', self.home / 'render', track_layers=False)
        validate_render(self.home / 'render')
        self.assertEqual(0, manifest['audio']['clipped_samples'])
        with wave.open(str(self.home / 'render' / 'audio.wav')) as source:
            stereo = array('h', source.readframes(source.getnframes()))
        left = stereo[::2]
        rate, fps = sheet['sample_rate'], sheet['fps']
        expected = array('h', [0]) * sample_at_frame(24, rate, fps)
        for name, offset in (('exchange', 0), ('answer', 12)):
            end = sample_at_frame(offset + 12, rate, fps)
            for cue in sheet['shots'][name]['cues']:
                start = sample_at_frame(offset + cue['frame'], rate, fps)
                # Rebuild the mix using scene frame positions, including the handoff
                # after the cut, which used to start one sample late at this FPS.
                count = min(int(foley.SOUNDS[cue['sound']][1] * rate), end - start)
                sound = foley.synthesize(cue['sound'], seed=cue['seed'], sample_rate=rate,
                                         duration_s=count / rate)
                for index, value in enumerate(sound, start):
                    expected[index] += value
        self.assertEqual(len(expected), len(left))
        mismatch = next((index for index, (a, b) in enumerate(zip(expected, left)) if a != b), None)
        self.assertIsNone(mismatch, f'Foley mix differs at scene sample {mismatch}')
        for name, offset in (('exchange', 0), ('answer', 12)):
            for cue in sheet['shots'][name]['cues']:
                start = sample_at_frame(offset + cue['frame'], rate, fps)
                self.assertEqual(start - sample_at_frame(offset, rate, fps), cue['start_sample'])

    def test_a_long_walk_stays_within_the_tracks_a_render_mixes(self):
        self.feet((0, 1), (2, 3), mode='loop', duration=4)
        with self.edit('first-scene.json') as scene:
            shot = scene['shots'][0]
            shot['duration_frames'] = 100
            shot['instances'][0]['clips'][0]['end_frame'] = 100
            prop = shot['props'][0]
            prop.update(owner='b', attachment=prop['ownership'][0]['attachment'], ownership=[])
            shot['interactions'] = []
        result, sheet, _ = self.export(scene_id='first-scene')
        self.assertEqual({'exchange': 50}, result['cues'])
        self.assertEqual(1, len(sheet['shots']['exchange']['audio']))
        self.assertEqual('[footsteps]', sheet['shots']['exchange']['audio'][0]['text'])
        self.assertEqual(50, len({cue['seed'] for cue in sheet['shots']['exchange']['cues']}))

    def test_a_sound_on_the_last_frame_still_fades_out(self):
        self.feet((11, 12))
        _, sheet, _ = self.export(shot_id='exchange')
        shot = sheet['shots']['exchange']
        self.assertEqual((6, 6), (shot['audio'][0]['start_frame'], shot['audio'][0]['duration_frames']))
        self.assertEqual((44000, 4000), (shot['cues'][-1]['start_sample'], shot['cues'][-1]['sample_count']))

    def test_the_track_keeps_a_long_step_that_outlasts_the_next_tap(self):
        self.feet((5, 6))
        _, sheet, folder = self.export(shot_id='exchange')
        shot = sheet['shots']['exchange']
        record = shot['audio'][0]
        self.assertEqual([5, 6], [cue['frame'] for cue in shot['cues']])
        self.assertEqual((5, 4), (record['start_frame'], record['duration_frames']))
        with wave.open(str(folder / record['file']['path'])) as source:
            self.assertEqual(16000, source.getnframes())
            source.setpos(11680)  # The tap has ended, but the earlier step is still fading.
            self.assertTrue(any(source.readframes(16000 - 11680)))

    def test_many_simultaneous_sounds_are_turned_down_not_cut_off(self):
        bundle = load_project(self.root)
        events = [{'frame': 2, 'event': 'foot_contact', 'instance': 'a', 'component': 'body', 'anchor': f'foot-{n}'}
                  for n in range(24)]
        track, payload = foley._track(bundle, bundle['shots']['exchange'], events, 'footstep_soft', 1, 24000,
                                       scene_start=0)
        samples = array('h', payload[44:])
        if sys.byteorder != 'little':
            samples.byteswap()
        self.assertAlmostEqual(foley.MAX_PEAK, max(map(abs, samples)), delta=1)
        self.assertEqual(0, sum(samples))
        self.assertEqual(24, len(track['cues']))

    def test_the_same_seed_repeats_every_byte_and_another_seed_does_not(self):
        self.feet((3, 6), (8, 12))
        first, sheet, _ = self.export(scene_id='first-scene', seed=4)
        again, same, _ = self.export(scene_id='first-scene', seed=4)
        other, _, _ = self.export(scene_id='first-scene', seed=5)
        self.assertEqual((first, sheet), (again, same))
        self.assertNotEqual(first['files'][1:], other['files'][1:])

    def test_targets_and_rates_that_cannot_work_are_refused(self):
        bundle = load_project(self.root)
        for code, options in (('FOLEY_TARGET', {}), ('FOLEY_TARGET', {'scene_id': 'first-scene', 'shot_id': 'exchange'}),
                              ('FOLEY_TARGET', {'scene_id': 'nowhere'}), ('FOLEY_TARGET', {'shot_id': 'nowhere'}),
                              ('FOLEY_EMPTY', {'shot_id': 'reuse'}), ('FOLEY_SEED', {'shot_id': 'exchange', 'seed': -1}),
                              ('FOLEY_RATE', {'shot_id': 'exchange', 'sample_rate': 44100}),
                              ('FOLEY_SOUND', {'shot_id': 'exchange', 'footstep': 'chime_gentle'})):
            with self.subTest(**options):
                self.rejects(code, foley.cue_sheet, bundle, **options)
        self.speak()
        self.rejects('FOLEY_RATE', foley.cue_sheet, load_project(self.root), shot_id='exchange', sample_rate=48000)
        self.speak(rate=16000, identity='other', start=5)
        self.rejects('FOLEY_RATE', foley.cue_sheet, load_project(self.root), shot_id='exchange')

    def test_a_single_shot_uses_audio_rates_from_the_whole_scene(self):
        self.second_shot()
        for rate in (24000, 16000, 44100):
            with self.subTest(rate=rate):
                with self.edit('first-scene.json') as scene:
                    scene['shots'][1]['audio'] = []
                self.speak(rate=rate, shot=1)
                bundle = load_project(self.root)
                if rate == 24000:
                    sheet, _ = foley.cue_sheet(bundle, shot_id='exchange')
                    self.assertEqual(rate, sheet['sample_rate'])
                    self.rejects('FOLEY_RATE', foley.cue_sheet, bundle, shot_id='exchange', sample_rate=48000)
                else:
                    self.rejects('FOLEY_RATE', foley.cue_sheet, bundle, shot_id='exchange')

    def test_existing_scene_audio_must_be_renderable_and_unchanged(self):
        self.second_shot()
        self.speak(shot=1)
        path = self.root / 'audio' / 'line.wav'
        bundle = load_project(self.root)
        data = path.read_bytes()
        path.write_bytes(data[:-2])
        self.rejects('FOLEY_PROJECT_AUDIO', foley.cue_sheet, bundle, shot_id='exchange')
        with self.edit('first-scene.json') as scene:
            scene['shots'][1]['audio'][0]['file']['sha256'] = contracts.file_sha(path)
        # A matching hash alone cannot make a truncated stream playable.
        self.rejects('FOLEY_PROJECT_AUDIO', foley.cue_sheet, load_project(self.root), shot_id='exchange')
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        self.rejects('FOLEY_PROJECT_AUDIO', foley.cue_sheet, bundle, shot_id='exchange')

    def test_full_stereo_scene_must_fit_even_for_one_short_track(self):
        self.second_shot()
        bundle = load_project(self.root)
        count = sample_at_frame(24, 48000, bundle['project']['render']['fps'])
        size = 44 + 4 * count
        for name, limit in [('MAX_AUDIO_BYTES', size), ('MAX_AUDIO_SAMPLES', count)]:
            with self.subTest(limit=name), mock.patch.object(render, name, limit - 1):
                self.rejects('FOLEY_LIMIT', foley.cue_sheet, bundle, shot_id='exchange')
            with mock.patch.object(render, name, limit):
                foley.cue_sheet(bundle, shot_id='exchange')

        # With 24 kHz scene audio the longer, silent second shot is still
        # rendered at 48 kHz on its own before the scene can be assembled.
        with self.edit('first-scene.json') as scene:
            scene['shots'][1]['duration_frames'] = 24
        with mock.patch.object(render, 'MAX_AUDIO_BYTES', size - 1):
            self.rejects('FOLEY_LIMIT', foley.cue_sheet, load_project(self.root),
                         shot_id='exchange', sample_rate=24000)

    def test_a_second_foley_track_and_a_full_scene_are_refused(self):
        self.second_shot()
        self.speak(shot=1)
        with self.edit('first-scene.json') as scene:
            audio = scene['shots'][1]['audio']
            audio += [{**audio[0], 'id': f'line-{index}'} for index in range(30)]
        self.export(shot_id='exchange')
        with self.edit('first-scene.json') as scene:
            audio = scene['shots'][1]['audio']
            audio.append({**audio[0], 'id': 'line-30'})
        self.rejects('FOLEY_LIMIT', foley.cue_sheet, load_project(self.root), shot_id='exchange')
        with self.edit('first-scene.json') as scene:
            scene['shots'][1]['audio'] = [{**scene['shots'][1]['audio'][0], 'id': 'foley'}]
        self.rejects('FOLEY_EXISTS', foley.cue_sheet, load_project(self.root), scene_id='first-scene')

    def test_dialogue_file_blocks_foley_directory(self):
        self.speak()
        blocked = self.root / 'audio' / 'foley'
        (self.root / 'audio' / 'line.wav').rename(blocked)
        with self.edit('first-scene.json') as scene:
            scene['shots'][0]['audio'][0]['file']['path'] = 'audio/foley'
        target = self.home / 'cues'
        self.rejects('FOLEY_EXISTS', foley.export_cues, self.root, target, shot_id='exchange')
        self.assertFalse(target.exists())
        self.assertTrue(blocked.is_file())

    def test_unreferenced_take_must_match_before_reuse(self):
        _, sheet, folder = self.export()
        path = sheet['shots']['exchange']['audio'][0]['file']['path']
        take = self.root / path
        take.parent.mkdir(parents=True, exist_ok=True)
        take.write_bytes((folder / path).read_bytes())
        self.export()
        edited = bytearray(take.read_bytes())
        edited[46] ^= 1
        take.write_bytes(edited)
        target = self.home / 'cues'
        error = self.rejects('FOLEY_EXISTS', foley.export_cues, self.root, target, scene_id='first-scene')
        self.assertEqual(path, error['asset'])
        self.assertFalse(target.exists())
        self.assertEqual(edited, take.read_bytes())

    if os.name == 'posix':
        def test_project_foley_paths_cannot_follow_links(self):
            _, sheet, folder = self.export()
            path = sheet['shots']['exchange']['audio'][0]['file']['path']
            take = self.root / path
            take.parent.parent.mkdir(exist_ok=True)
            for link, source in ((take.parent, (folder / path).parent),
                                 (take, folder / path), (take, self.home / 'missing')):
                with self.subTest(link=link.name, source=source.name):
                    target = self.home / ('cues-' + source.name)
                    link.parent.mkdir(exist_ok=True)
                    link.symlink_to(source)
                    try:
                        self.rejects('FOLEY_EXISTS', foley.export_cues, self.root, target, shot_id='exchange')
                        self.assertFalse(target.exists())
                    finally:
                        link.unlink()

    def test_project_asset_budget_counts_only_new_wav_paths(self):
        used = load_project(self.root)['resources']['assets']
        with self.edit('project.json') as project:
            project['limits']['max_assets'] = used
        target = self.home / 'cues'
        error = self.rejects('FOLEY_LIMIT', foley.export_cues, self.root, target, shot_id='exchange')
        self.assertEqual((used, used + 1), (error['expected'], error['observed']))
        self.assertFalse(target.exists())

        with self.edit('project.json') as project:
            project['limits']['max_assets'] = used + 1
        _, sheet, folder = self.export(shot_id='exchange')
        record = sheet['shots']['exchange']['audio'][0]
        path = record['file']['path']
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        (self.root / path).write_bytes((folder / path).read_bytes())
        with self.edit('first-scene.json') as scene:
            scene['shots'][0]['audio'].append({**record, 'id': 'tap'})
        self.assertEqual(used + 1, load_project(self.root)['resources']['assets'])
        # The same seed now produces a path already referenced by the project.
        self.export(shot_id='exchange')

        self.second_shot()
        error = self.rejects('FOLEY_LIMIT', foley.cue_sheet, load_project(self.root), scene_id='first-scene')
        self.assertEqual(used + 2, error['observed'])

        # An edited take keeps the generated path but can no longer share it.
        edited = bytearray((self.root / path).read_bytes())
        edited[46] ^= 1  # Change one PCM sample without changing the size or rate.
        (self.root / path).write_bytes(edited)
        with self.edit('first-scene.json') as scene:
            for shot in scene['shots']:
                shot['audio'][0]['file']['sha256'] = hashlib.sha256(edited).hexdigest()
        error = self.rejects('FOLEY_EXISTS', foley.export_cues, self.root, target, shot_id='exchange')
        self.assertEqual(path, error['asset'])
        self.assertFalse(target.exists())
        self.assertEqual(edited, (self.root / path).read_bytes())

    def test_rewritten_scene_must_not_break_other_hash_references(self):
        scene = self.read('project.json')['scenes'][0]
        evidence_path = 'evidence/original.json'
        evidence = self.root / evidence_path
        evidence.parent.mkdir()
        evidence.hardlink_to(self.root / scene['path'])
        target = self.home / 'cues'
        # Leave a scene alias last even on case-sensitive filesystems.
        paths = [evidence_path, scene['path']]
        if (self.root / scene['path'].upper()).exists():
            paths.append(scene['path'].upper())
        for path in paths:
            with self.subTest(path=path):
                with self.edit('cast.json') as cast:
                    cast['characters'][0]['provenance']['references'] = [dict(scene, path=path)]
                self.rejects('FOLEY_EXISTS', foley.export_cues, self.root, target, shot_id='exchange')
                self.assertFalse(target.exists())

        # A separate copy with the same digest is safe to preserve as evidence.
        evidence.unlink()
        evidence.write_bytes((self.root / scene['path']).read_bytes())
        with self.edit('cast.json') as cast:
            cast['characters'][0]['provenance']['references'] = [dict(scene, path=evidence_path)]
        self.export(shot_id='exchange')
        bundle = load_project(self.root)
        evidence.unlink()
        self.rejects('FOLEY_PROJECT', foley.cue_sheet, bundle, shot_id='exchange')

    def test_source_budget_includes_rewritten_scene_and_only_new_wavs(self):
        self.second_shot()
        _, sheet, folder = self.export()
        first = sheet['shots']['exchange']['audio'][0]
        path = first['file']['path']
        (self.root / path).parent.mkdir(parents=True)
        (self.root / path).write_bytes((folder / path).read_bytes())
        with self.edit('first-scene.json') as scene:
            scene['shots'][0]['audio'].append({**first, 'id': 'tap'})

        bundle = load_project(self.root)
        used = bundle['resources']['source_bytes']
        self.assertLess(len(bundle['inventory']), bundle['project']['limits']['max_assets'])
        for shot in scene['shots']:
            shot['audio'].extend(sheet['shots'][shot['id']]['audio'])
        scene_bytes = len((json.dumps(scene, indent=2) + '\n').encode())
        growth = scene_bytes - (self.root / 'first-scene.json').stat().st_size
        new_path = sheet['shots']['answer']['audio'][0]['file']['path']
        wav_bytes = (folder / new_path).stat().st_size
        projected = used + growth + wav_bytes
        for limit in (used + wav_bytes - 1, projected - 1):
            target = self.home / f'cues-{limit}'
            with self.subTest(limit=limit), mock.patch.object(contracts, 'MAX_PROJECT_BYTES', limit):
                error = self.rejects('FOLEY_LIMIT', foley.export_cues, self.root, target, scene_id='first-scene')
                self.assertEqual((limit, projected), (error['expected'], error['observed']))
                self.assertFalse(target.exists())
        with mock.patch.object(contracts, 'MAX_PROJECT_BYTES', projected):
            self.export()
        with mock.patch.object(contracts, 'MAX_MANIFEST_BYTES', scene_bytes - 1):
            self.rejects('FOLEY_LIMIT', foley.cue_sheet, bundle, scene_id='first-scene')

    def test_loop_stops_on_first_excess_footfall_across_shots(self):
        self.feet((0, 1), mode='loop', duration=7)
        self.second_shot()
        bundle = load_project(self.root)
        # Two steps and one handoff in exchange, then steps at 0 and 7 in answer.
        with mock.patch.object(foley, 'MAX_CUES', 4), mock.patch.object(
                performance, 'evaluate_instance_performance', wraps=performance.evaluate_instance_performance) as evaluate:
            error = self.rejects('FOLEY_LIMIT', foley.cue_sheet, bundle, scene_id='first-scene')
        self.assertEqual((4, 5), (error['expected'], error['observed']))
        frames = [call.args[3] for call in evaluate.call_args_list if call.args[1]['id'] == 'answer']
        self.assertEqual(7, max(frames))

    def test_excess_footfall_stops_before_collecting_later_placement_markers(self):
        self.feet((0, 1), mode='loop')
        with self.edit('second-scene.json') as scene:
            scene['continuity'] = []
            actor = scene['shots'][0]['instances'][0]
            actor['clips'] = [dict(actor['clips'][0], start_frame=n, end_frame=n + 2) for n in range(0, 12, 2)]
        bundle = load_project(self.root)
        with mock.patch.object(foley, '_played_feet', wraps=foley._played_feet) as markers:
            self.rejects('FOLEY_LIMIT', foley.shot_events, bundle, 'reuse', remaining=0)
        self.assertLessEqual(markers.call_count, 1)

    def test_excess_handoff_stops_before_next_shot(self):
        self.second_shot()
        bundle = load_project(self.root)
        with mock.patch.object(foley, 'MAX_CUES', 0), mock.patch.object(
                foley, 'shot_events', wraps=foley.shot_events) as collect:
            self.rejects('FOLEY_LIMIT', foley.cue_sheet, bundle, scene_id='first-scene')
        self.assertEqual(1, collect.call_count)

    def test_limits_on_events_and_track_length(self):
        bundle = load_project(self.root)
        with mock.patch.object(foley, 'MAX_CUES', 0):
            self.rejects('FOLEY_LIMIT', foley.cue_sheet, bundle, shot_id='exchange')
        with mock.patch.object(foley, 'MAX_TRACK_SECONDS', .1):
            self.rejects('FOLEY_LIMIT', foley.cue_sheet, bundle, shot_id='exchange')

    def test_export_cannot_create_directories_inside_the_project(self):
        target = self.root / 'new' / 'cues'
        self.rejects('FOLEY_OUTPUT', foley.export_cues, self.root / 'project.json', target, shot_id='exchange')
        self.assertFalse(target.parent.exists())

    def test_damaged_staged_files_are_never_published(self):
        self.second_shot()

        def open_file(name, mode='r', *args, **kwargs):
            stream = open(name, mode, *args, **kwargs)
            if mode not in ('wb', 'xb'):
                return stream
            filename = 'sound' if isinstance(name, int) else Path(name).name
            if filename.startswith(part):
                write = stream.write

                def damage(data):
                    # Flip one PCM byte past the WAV header, or the first JSON byte.
                    offset = 44 if data.startswith(b'RIFF') else 0
                    damaged.append(filename)
                    if truncate:
                        return write(data[:-1])
                    return write(data[:offset] + bytes([data[offset] ^ 1]) + data[offset + 1:])

                stream.write = damage
            return stream

        for part in ('sound', 'answer-', 'cue-sheet.json'):
            for truncate in (False, True):
                damaged = []
                target = self.home / f'{part}-{truncate}'
                with self.subTest(part=part, truncate=truncate), mock.patch.object(
                        foley, 'open', open_file, create=True), mock.patch.object(io, 'open', open_file):
                    if part == 'sound':
                        self.rejects('FOLEY_OUTPUT', foley.write_sound, 'prop_handoff_tap', target)
                    else:
                        self.rejects('FOLEY_OUTPUT', foley.export_cues, self.root, target, scene_id='first-scene')
                    self.assertEqual(1, len(damaged))
                    self.assertFalse(target.exists())

    def test_cue_publication_checks_the_complete_folder_after_writing(self):
        write_cues = foley._write_cues

        def change(stage, files):
            write_cues(stage, files)
            if os.name == 'nt':
                (stage.path / name).write_bytes(b'changed')
            else:
                with open(name, 'wb', opener=lambda path, flags: os.open(path, flags, dir_fd=stage)) as stream:
                    stream.write(b'changed')

        for name in ('cue-sheet.json', 'extra.wav'):
            target = self.home / name
            with self.subTest(name=name), mock.patch.object(foley, '_write_cues', change):
                self.rejects('FOLEY_OUTPUT', foley.export_cues, self.root, target, shot_id='exchange')
                self.assertFalse(target.exists())

    def test_cleanup_failure_cannot_undo_publication(self):
        target = self.home / 'tap.wav'
        if os.name == 'nt':
            import atomic_windows as publisher
            stage = publisher.private_file
        else:
            import atomic_publish as publisher
            stage = publisher.private_stage_fd

        @contextlib.contextmanager
        def cleanup_failure(*args, **kwargs):
            with stage(*args, **kwargs) as held:
                yield held
            raise PermissionError

        with mock.patch.object(publisher, stage.__name__, cleanup_failure):
            result = foley.write_sound('prop_handoff_tap', target)
        self.assertEqual(result['sha256'], contracts.file_sha(target))

    def test_failures_name_no_local_path_and_leave_no_payload_behind(self):
        target = self.home / 'new' / 'cues'
        self.rejects('FOLEY_PROJECT', foley.export_cues, self.home / 'missing', target, shot_id='exchange')
        (self.home / 'taken').write_text('mine', encoding='utf-8')
        self.rejects('FOLEY_EXISTS', foley.export_cues, self.root, self.home / 'taken', shot_id='exchange')
        self.rejects('FOLEY_EXISTS', foley.write_sound, 'chime_gentle', self.home / 'taken')
        self.rejects('FOLEY_OUTPUT', foley.write_sound, 'chime_gentle', self.home / 'taken' / 'below.wav')
        self.rejects('FOLEY_OUTPUT', foley.write_sound, 'chime_gentle', str(self.home / 'x\0.wav'))
        rename = 'atomic_windows._rename_handle' if os.name == 'nt' else 'atomic_publish.rename_no_replace_at'
        with mock.patch(rename, side_effect=OSError(28, 'full', str(self.home))) as publish:
            self.rejects('FOLEY_OUTPUT', foley.export_cues, self.root, target, shot_id='exchange')
        publish.assert_called_once()
        # The shared publisher retains its empty wrapper to avoid deleting a replacement.
        wrapper, = target.parent.iterdir()
        self.assertTrue(wrapper.name.startswith('.hatch-foley-'))
        self.assertEqual([], list(wrapper.iterdir()))
        self.assertEqual('mine', (self.home / 'taken').read_text(encoding='utf-8'))
        self.speak()
        bundle = load_project(self.root)
        for damage in (b'RIFF', b''):
            (self.root / 'audio' / 'line.wav').write_bytes(damage)
            self.rejects('FOLEY_PROJECT_AUDIO', foley.cue_sheet, bundle, shot_id='exchange')
        (self.root / 'audio' / 'line.wav').unlink()
        self.rejects('FOLEY_PROJECT_AUDIO', foley.cue_sheet, bundle, shot_id='exchange')
        with mock.patch.dict(sys.modules, {'production_contracts': None}):
            self.rejects('FOLEY_DEPENDENCY', foley.export_cues, self.root, target, shot_id='exchange')

    def test_parent_swap_before_staging_cannot_redirect_publication(self):
        before = set(self.root.iterdir())
        check_parent = foley._output_parent

        def swap(*args, **kwargs):
            parent = check_parent(*args, **kwargs)
            if os.name == 'nt':
                # Windows pins deny delete sharing, so even the move must fail.
                with self.assertRaises(OSError):
                    work.rename(held)
            else:
                work.rename(held)
                work.symlink_to(self.root, target_is_directory=True)
            return parent

        for sound in (False, True):
            with self.subTest(sound=sound), mock.patch.object(foley, '_output_parent', swap):
                work = self.home / ('sound' if sound else 'work')
                held = self.home / (work.name + '-held')
                work.mkdir()
                output = work if os.name == 'nt' else held
                if sound:
                    result = foley.write_sound('prop_handoff_tap', work / 'tap.wav')
                    self.assertEqual(before, set(self.root.iterdir()))
                    self.assertEqual(result['sha256'], contracts.file_sha(output / 'tap.wav'))
                else:
                    result = foley.export_cues(self.root, work / 'cues', shot_id='exchange')
                    self.assertEqual(before, set(self.root.iterdir()))
                    for name in result['files']:
                        self.assertTrue((output / 'cues' / name).is_file())

    if os.name == 'posix':
        def test_missing_output_component_cannot_be_swapped_for_a_link(self):
            new = self.home / 'new'
            before = set(self.root.iterdir())
            mkdir = os.mkdir

            def swap(path, *args, **kwargs):
                mkdir(path, *args, **kwargs)
                if Path(path).name == 'new':
                    new.rmdir()
                    new.symlink_to(self.root, target_is_directory=True)

            with mock.patch.object(os, 'mkdir', swap), mock.patch.object(
                    os, 'supports_dir_fd', os.supports_dir_fd | {swap}):
                self.rejects('FOLEY_OUTPUT', foley.export_cues, self.root,
                             new / 'nested' / 'cues', shot_id='exchange')
            self.assertTrue(new.is_symlink())
            self.assertEqual(before, set(self.root.iterdir()))

        def test_output_parent_cannot_redirect_a_write(self):
            alias = self.home / 'alias'
            alias.symlink_to(self.root, target_is_directory=True)
            self.rejects('FOLEY_OUTPUT', foley.export_cues, self.root, alias / 'cues', shot_id='exchange')
            self.assertFalse((self.root / 'cues').exists())

        def test_output_cannot_traverse_a_regular_file(self):
            blocked = self.home / 'file'
            blocked.touch()
            self.rejects('FOLEY_OUTPUT', foley.write_sound, 'prop_handoff_tap', blocked / '..' / 'tap.wav')
            self.assertFalse((self.home / 'tap.wav').exists())

        def test_a_dangling_destination_link_is_refused(self):
            target = self.home / 'link'
            missing = self.home / 'missing'
            target.symlink_to(missing)
            self.rejects('FOLEY_EXISTS', foley.write_sound, 'prop_handoff_tap', target)
            self.rejects('FOLEY_EXISTS', foley.export_cues, self.root, target, shot_id='exchange')
            self.assertEqual(missing, target.readlink())
            self.assertFalse(missing.exists())

    def test_cli_usage_and_decoder_diagnostics_are_path_free(self):
        def noisy_load(project):
            warnings.warn(str(project))
            raise ValueError

        for code, args in [('FOLEY_PROJECT', ['cues', '--project', str(self.root), '--shot', 'exchange',
                                              '--destination', str(self.home / 'out')]),
                           ('FOLEY_USAGE', ['synthesize', '--sound', str(self.root)]),
                           ('FOLEY_USAGE', ['cues', '--seed', str(self.root)])]:
            errors = io.StringIO()
            with self.subTest(code=code, command=args[0]), mock.patch.object(
                    contracts, 'load_project', side_effect=noisy_load), contextlib.redirect_stderr(errors):
                self.assertEqual(2, foley.main(args))
                self.assertNotIn(self.home.name, errors.getvalue())
                self.assertEqual(code, json.loads(errors.getvalue())['error']['code'])

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = foley.main(list(args))
        self.assertNotIn(self.home.name, out.getvalue() + err.getvalue())
        return status, json.loads(out.getvalue() or err.getvalue())

    def test_cli_duration_rounds_exact_decimal_samples_half_up(self):
        for rate, seconds, count in ((48000, '1.00003124999999999', 48001),
                                     (48000, '1.00003125', 48002),
                                     (48000, '1.00003125000000001', 48002),
                                     (24000, '1.01875e-2', 245),
                                     (24000, '0.01', 240)):
            with self.subTest(rate=rate, seconds=seconds):
                target = self.home / f'{seconds}.wav'
                status, result = self.run_cli('synthesize', '--sound', 'chime_gentle', '--sample-rate', str(rate),
                                              '--duration-s', seconds, '--destination', str(target))
                self.assertEqual(0, status)
                with wave.open(str(target)) as source:
                    self.assertEqual((count, count), (result['sample_count'], source.getnframes()))

    def test_cli_duration_rejects_invalid_and_out_of_range_decimals(self):
        for seconds, code in (('0.0099999999999999999', 'FOLEY_DURATION'),
                              ('10.0000000000000001', 'FOLEY_DURATION'),
                              ('NaN', 'FOLEY_DURATION'), ('Infinity', 'FOLEY_DURATION'),
                              ('1e-999999999', 'FOLEY_DURATION'), ('invalid', 'FOLEY_USAGE'),
                              ('1__0', 'FOLEY_USAGE')):
            with self.subTest(seconds=seconds):
                target = self.home / f'{seconds}.wav'
                status, result = self.run_cli('synthesize', '--sound', 'chime_gentle', '--duration-s', seconds,
                                              '--destination', str(target))
                self.assertEqual(2, status)
                self.assertEqual(code, result['error']['code'])
                self.assertFalse(target.exists())

    def test_command_line(self):
        target = self.home / 'chime.wav'
        options = ('synthesize', '--sound', 'chime_gentle', '--seed', '7', '--sample-rate', '24000',
                   '--destination', str(target))
        status, result = self.run_cli(*options)
        self.assertEqual((0, 38400), (status, result['sample_count']))
        self.assertIs(result['listened'], False)
        self.assertEqual(result['sha256'], hashlib.sha256(target.read_bytes()).hexdigest())
        self.assertEqual(GOLDEN['chime_gentle', 24000], result['sha256'])
        with wave.open(str(target)) as source:
            self.assertEqual((1, 2, 24000, 38400), source.getparams()[:4])
        status, result = self.run_cli(*options)
        self.assertEqual((2, 'FOLEY_EXISTS'), (status, result['error']['code']))
        short = self.home / 'short.wav'
        status, result = self.run_cli(*options[:-1], str(short), '--duration-s', '0.25')
        self.assertEqual((0, 6000), (status, result['sample_count']))
        with wave.open(str(short)) as source:
            self.assertEqual(6000, source.getnframes())
        status, result = self.run_cli('cues', '--project', str(self.root), '--shot', 'exchange',
                                      '--destination', str(self.home / 'cues'))
        self.assertEqual((0, {'exchange': 1}), (status, result['cues']))
        self.assertEqual({'cue-sheet.json', *result['files'][1:]},
                         {path.relative_to(self.home / 'cues').as_posix()
                          for path in (self.home / 'cues').rglob('*') if path.is_file()})
        self.feet((3, 4))
        destination = self.home / 'scene-cues'
        status, result = self.run_cli('cues', '--project', str(self.root), '--scene', 'second-scene',
                                      '--seed', '91', '--footstep', 'footstep_stone', '--destination', str(destination))
        self.assertEqual((0, 'second-scene', 91, {'reuse': 1}),
                         (status, result['scene_id'], result['seed'], result['cues']))
        sheet = json.loads((destination / 'cue-sheet.json').read_text(encoding='utf-8'))
        self.assertEqual('footstep_stone', sheet['shots']['reuse']['cues'][0]['sound'])


if __name__ == '__main__':
    unittest.main()
