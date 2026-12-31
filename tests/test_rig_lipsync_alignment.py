import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_animation import evaluate_animation, validate_animation
from rig_errors import RigError
from rig_facial import VISEMES, create_morph_target
from rig_gltf import export_gltf, read_gltf
from rig_lipsync import generate_lipsync, timed_cues_to_clip
from rig_lipsync_alignment import align_transcript
from rig_test_helpers import fixture

class LipSyncAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)
        mesh = self.rig.geometry.meshes[0]
        for name in (*VISEMES, 'jawOpen'):
            target = 'viseme_' + name if name != 'jawOpen' else name
            mesh = create_morph_target(mesh, target, deltas=np.zeros_like(mesh.positions))
        self.rig.geometry.meshes[0] = mesh
        self.audio = Path(self.temp.name) / 'speech.wav'

    def wav(self, values, rate=8000):
        data = np.asarray(values, dtype='<i2')
        with wave.open(str(self.audio), 'wb') as out:
            out.setnchannels(1); out.setsampwidth(2); out.setframerate(rate)
            out.writeframes(data.tobytes())
        return len(data) / rate

    def weights(self, clip, time):
        return evaluate_animation(self.rig, clip, time)['pose']['morphs'][self.rig.geometry.meshes[0].id]

    def test_bilabial_vowel_peaks_repeatability_and_exact_duration(self):
        rate = 8000; t = np.arange(rate) / rate
        pcm = np.where((t >= .1) & (t < .9), 19000*np.sin(2*math.pi*220*t), 0).astype('<i2')
        duration = self.wav(pcm, rate)
        clip = generate_lipsync(self.rig, self.audio, transcript='M AA P', fps=24)
        again = generate_lipsync(self.rig, self.audio, transcript='M AA P', fps=24)
        self.assertEqual(clip['tracks'], again['tracks']); validate_animation(self.rig, clip)
        self.assertEqual(clip['duration'], duration); self.assertEqual(clip['tracks'][0]['times'][-1], duration)
        self.assertGreater(self.weights(clip, .22)['viseme_PP'], self.weights(clip, .22)['viseme_aa'])
        self.assertGreater(self.weights(clip, .5)['viseme_aa'], self.weights(clip, .5)['viseme_PP'])
        self.assertGreater(self.weights(clip, .78)['viseme_PP'], self.weights(clip, .78)['viseme_aa'])

    def test_silence_partial_bindings_and_malformed_input(self):
        mesh = self.rig.geometry.meshes[0]
        for name in list(mesh.morphs):
            if name not in ('viseme_sil', 'viseme_aa', 'jawOpen', 'blink'): del mesh.morphs[name]
        duration = self.wav(np.zeros(3203, dtype='<i2'))
        clip = generate_lipsync(self.rig, self.audio, transcript='M AA P')
        validate_animation(self.rig, clip); self.assertEqual(clip['duration'], duration)
        for time in (0., duration/2, duration):
            row = self.weights(clip, time)
            self.assertEqual(row['viseme_sil'], 1.); self.assertEqual(row['viseme_aa'], 0.)
            self.assertEqual(row['jawOpen'], 0.)
        with self.assertRaises(RigError):
            generate_lipsync(self.rig, self.audio, transcript='x' * 4097)
        with self.assertRaises(ValueError):
            align_transcript('AA1', 1., [(0.8, 0.4)])

    def test_final_frame_activity_does_not_create_empty_window(self):
        for earlier_speech in (False, True):
            with self.subTest(earlier_speech=earlier_speech):
                pcm = np.zeros(8000, dtype='<i2')
                pcm[-120:] = 24000
                if earlier_speech:
                    pcm[:1200] = 24000
                duration = self.wav(pcm)
                with patch('rig_lipsync_alignment.align_transcript', wraps=align_transcript) as align:
                    clip = generate_lipsync(self.rig, self.audio, transcript='M AA P')
                windows = align.call_args.args[2]
                self.assertEqual(len(windows), 2 if earlier_speech else 1)
                self.assertEqual(windows[-1][1], duration)
                self.assertTrue(all(start < end <= duration for start, end in windows))
                validate_animation(self.rig, clip)
                self.assertEqual(clip['duration'], duration)

    def test_continuous_speech_at_low_frame_rates(self):
        self.wav(np.full(8000, 24000))
        for fps in (10, 3, 1):
            with self.subTest(fps=fps):
                clip = generate_lipsync(self.rig, self.audio, transcript='AA', fps=fps)
                validate_animation(self.rig, clip)
                for time in (.2, .5, .8):
                    row = self.weights(clip, time)
                    self.assertGreater(row['viseme_aa'], 0.)
                    self.assertEqual(row['jawOpen'], row['viseme_aa'])
                    self.assertLess(row['viseme_sil'], 1.)

    def test_vowel_peak_across_frame_boundaries(self):
        for fps, counts in ((1, (7999, 8000, 8001)), (24, (333, 334))):
            for count in counts:
                with self.subTest(fps=fps, samples=count):
                    duration = self.wav(np.full(count, 24000))
                    clip = generate_lipsync(self.rig, self.audio, transcript='AA', fps=fps)
                    row = self.weights(clip, duration / 2)
                    peak = min(1., duration / .08)
                    self.assertAlmostEqual(row['viseme_aa'], peak)
                    self.assertAlmostEqual(row['jawOpen'], peak)
                    self.assertAlmostEqual(row['viseme_sil'], 1. - peak)
                    times = clip['tracks'][0]['times']
                    self.assertEqual(times[-1], duration)
                    self.assertTrue(np.all(np.diff(np.float32(times)) > 0))

    def test_peak_between_two_ramp_frames_counts_toward_budget(self):
        cues = [{'start': .099, 'end': .151, 'viseme': 'PP'}]
        clip = timed_cues_to_clip(self.rig, cues, .25, fps=20)
        self.assertAlmostEqual(self.weights(clip, .125)['viseme_PP'], .65)
        self.rig.manifest['limits']['keyframes'] = 8  # Six frames and two gap boundaries.
        with self.assertRaises(RigError) as error:
            timed_cues_to_clip(self.rig, cues, .25, fps=20)
        self.assertEqual(error.exception.report['code'], 'RIG_LIMIT_KEYFRAMES')

    def test_separated_bursts_at_one_fps(self):
        pcm = np.zeros(8000, dtype='<i2')
        pcm[:120] = pcm[-120:] = 24000
        self.wav(pcm)
        for transcript in ('AA', 'AA AA'):
            with self.subTest(transcript=transcript):
                clip = generate_lipsync(self.rig, self.audio, transcript=transcript, fps=1)
                validate_animation(self.rig, clip)
                for time in (.1, .5, .9):
                    row = self.weights(clip, time)
                    self.assertEqual(row['viseme_sil'], 1.)
                    self.assertEqual(row['viseme_aa'], 0.)
                    self.assertEqual(row['jawOpen'], 0.)
                peaks = [self.weights(clip, time)['viseme_aa'] for time in (.0075, .9925)]
                self.assertEqual(sum(value > 0 for value in peaks), len(transcript.split()))

    def test_speech_between_playback_frames(self):
        pcm = np.zeros(8000, dtype='<i2')
        pcm[3600:4400] = 24000
        self.wav(pcm)
        for fps in (1, 24, 60):
            with self.subTest(fps=fps):
                clip = generate_lipsync(self.rig, self.audio, transcript='AA', fps=fps)
                self.assertGreater(self.weights(clip, .5)['jawOpen'], 0.)
                for time in (.4, .6):
                    self.assertEqual(self.weights(clip, time)['viseme_sil'], 1.)

    def test_glb_sampler_times_at_rounded_cue_boundaries(self):
        cues = [{'start': .1 + .2, 'end': .8, 'viseme': 'aa'}]
        clip = timed_cues_to_clip(self.rig, cues, 1., fps=10)
        self.rig.clips[clip['id']] = clip
        path = Path(self.temp.name) / 'timed.glb'
        export_gltf(self.rig, path)
        doc = read_gltf(path)
        animation = next(a for a in doc.json['animations'] if a['name'] == clip['id'])
        channel = next(c for c in animation['channels'] if c['target']['path'] == 'weights')
        sampler = animation['samplers'][channel['sampler']]
        times = doc.accessor(sampler['input']).ravel()
        self.assertTrue(np.all(np.diff(times) > 0), times)
        self.assertEqual(len(times), 11)
        self.assertEqual(times[-1], 1.)

    def test_float32_frame_collisions_keep_cue_and_exact_duration(self):
        start, end, duration = .3 - 1e-9, .4 + 1e-9, .5 + 1e-9
        cues = [{'start': start, 'end': end, 'viseme': 'aa'}]
        clip = timed_cues_to_clip(self.rig, cues, duration, fps=10)
        times = clip['tracks'][0]['times']
        self.assertEqual(clip['duration'], duration)
        self.assertEqual(times[-1], duration)
        self.assertTrue(np.all(np.diff(np.float32(times)) > 0), times)
        self.assertAlmostEqual(self.weights(clip, .35)['jawOpen'], 1.)
        for time in (start, end):
            self.assertEqual(self.weights(clip, time)['viseme_sil'], 1.)

    def test_float32_gap_stays_silent_through_exact_endpoint(self):
        duration = .8 + 1e-9
        cues = [{'start': .1, 'end': .3, 'viseme': 'aa'},
                {'start': .3 + 1e-9, 'end': .8, 'viseme': 'aa'}]
        clip = timed_cues_to_clip(self.rig, cues, duration, fps=10)
        times = clip['tracks'][0]['times']
        self.assertEqual(times[-1], duration)
        self.assertTrue(np.all(np.diff(np.float32(times)) > 0), times)
        for time in (.3, .3 + 1e-9, .8, duration):
            self.assertEqual(self.weights(clip, time)['jawOpen'], 0.)

    def test_float32_boundary_at_zero_preserves_clip_start(self):
        cues = [{'start': 0., 'end': 1e-50, 'viseme': 'aa'}]
        clip = timed_cues_to_clip(self.rig, cues, 1., fps=1)
        self.assertEqual(clip['tracks'][0]['times'], [0., 1.])
        with self.assertRaises(RigError) as error:
            timed_cues_to_clip(self.rig, [], 1e-50)
        self.assertEqual(error.exception.report['code'], 'RIG_LIPSYNC_DURATION')

    def test_subframe_cue_has_an_interior_key_within_budget(self):
        cues = [{'start': .01, 'end': .03, 'viseme': 'aa'}]
        clip = timed_cues_to_clip(self.rig, cues, 1., fps=24)
        validate_animation(self.rig, clip)
        row = self.weights(clip, .02)
        self.assertAlmostEqual(row['viseme_aa'], .25)
        self.assertEqual(row['jawOpen'], row['viseme_aa'])
        for time in (.005, .01, .03, .035):
            self.assertEqual(self.weights(clip, time)['viseme_sil'], 1.)
        self.rig.manifest['limits']['keyframes'] = 25
        with self.assertRaises(RigError) as error:
            timed_cues_to_clip(self.rig, cues, 1., fps=24)
        self.assertEqual(error.exception.report['code'], 'RIG_LIMIT_KEYFRAMES')

    def test_frame_wide_cue_survives_rounding_at_its_start(self):
        # The last cue starts at 5 * (1 / 24), one float below frame 5 / 24.
        cues, _ = align_transcript('M M M M M AA', .25, [(0., .25)])
        clip = timed_cues_to_clip(self.rig, cues, .25, fps=24)
        self.assertGreater(self.weights(clip, 5.5 / 24)['viseme_aa'], .5)

    def test_silence_outside_disjoint_speech_windows(self):
        cues, warnings = align_transcript('AA AA', 1., [(.1, .28), (.31, .49)])
        self.assertEqual(warnings, [])
        clip = timed_cues_to_clip(self.rig, cues, 1., fps=24)
        for time in (.2, .4):
            self.assertGreater(self.weights(clip, time)['viseme_aa'], 0.)
        for time in (.095, .1, .28, .285, .3, .31, .49, .495):
            with self.subTest(time=time):
                row = self.weights(clip, time)
                self.assertEqual(row['viseme_sil'], 1.)
                self.assertEqual(row['viseme_aa'], 0.)
                self.assertEqual(row['jawOpen'], 0.)

    def test_ff_only_speech_binding_drives_transcript_and_timed_cue(self):
        mesh = self.rig.geometry.meshes[0]
        mesh.morphs = {name: mesh.morphs[name] for name in ('viseme_sil', 'viseme_FF')}
        duration = self.wav(np.full(8000, 24000))
        cues = [{'start': 0., 'end': duration, 'viseme': 'FF'}]
        for source, generate in (
                ('transcript', lambda: generate_lipsync(self.rig, self.audio, transcript='F')),
                ('timed', lambda: timed_cues_to_clip(self.rig, cues, duration))):
            with self.subTest(source=source):
                clip = generate()
                row = self.weights(clip, .5)
                self.assertEqual(row['viseme_FF'], 1.)
                self.assertEqual(row['viseme_sil'], 0.)
                expressions = self.rig.manifest['facial']['expressions']
                with patch.dict(expressions, {'viseme-FF': dict(
                        schema_version=1, morphs={'viseme_FF': 0.}, bones={}, incompatible=[])}):
                    with self.assertRaises(RigError) as error:
                        generate()
                    self.assertEqual(error.exception.report['code'], 'RIG_LIPSYNC_BINDING')

    def test_helper_explains_unsupported_and_silent_transcripts(self):
        windows = [(.1, .3), (.3, .6), (.6, .9)]
        cues, warnings = align_transcript('M AA P', 1., windows)
        self.assertEqual([cue['viseme'] for cue in cues], ['PP', 'aa', 'PP'])
        self.assertEqual(warnings, [])
        cues, warnings = align_transcript('[B AE1 T]', 1., [(.1, .9)])
        self.assertEqual([cue['viseme'] for cue in cues], ['PP', 'aa', 'DD'])
        self.assertEqual(warnings, [])
        cues, warnings = align_transcript('M [ZZ] P', 1., windows)
        self.assertTrue(warnings); self.assertEqual([cue['viseme'] for cue in cues], ['PP', 'PP'])
        cues, warnings = align_transcript('M AA P', 1., [])
        self.assertEqual(cues, []); self.assertTrue(warnings)

    def test_bracketed_punctuation_is_reported_once(self):
        windows = [(0, 1)]
        expected, warnings = align_transcript('M, P', 1., windows)
        self.assertEqual(warnings, [])
        self.assertEqual([cue['viseme'] for cue in expected], ['PP', 'PP'])
        for token in ('[???]', '[]', '[   ]', '[!]'):
            with self.subTest(token=token):
                cues, warnings = align_transcript(f'M {token} P', 1., windows)
                self.assertEqual(cues, expected)
                self.assertEqual(len(warnings), 1)
                self.assertIn(repr(token), warnings[0])

    def test_invalid_window_collections_are_distinct_from_silence(self):
        for windows in (None, 1, '', 'text', b'', bytearray(), {}, set()):
            with self.subTest(windows=windows), self.assertRaises(ValueError):
                align_transcript('AA', 1., windows)
        cues, warnings = align_transcript('AA', 1., [])
        self.assertEqual(cues, [])
        self.assertEqual(len(warnings), 1)
        self.assertIn('no speech windows', warnings[0])
        self.assertEqual(align_transcript('AA', 1., iter([(0, 1)])),
                         align_transcript('AA', 1., [(0, 1)]))

    def test_speech_window_limit_stops_lazy_input(self):
        def windows():
            for i in range(18_001):
                yield i / 18_001, (i + 1) / 18_001
            self.fail('Read past the first excess speech window')

        with self.assertRaisesRegex(ValueError, '18000'):
            align_transcript('AA', 1., windows())

    def test_midpoint_ties_follow_the_pause(self):
        for windows, start, end in (
                ([(0., .7), (1.7, 2.4)], 1.7, 2.05),
                # A slightly shorter second window puts AA before the pause.
                ([(0., .7), (1.7, math.nextafter(2.4, 0.))], .35, .7),
                ([(0., .1), (.2, .4), (1.1, 1.4)], 1.1, 1.25)):
            with self.subTest(windows=windows):
                cues, warnings = align_transcript('M AA P', windows[-1][1], windows)
                self.assertEqual(warnings, [])
                self.assertEqual(cues[1], {'start': start, 'end': end, 'viseme': 'aa'})

    def test_pcm_midpoint_ties_use_sample_counts(self):
        # Both bursts fill whole blocks. At 44.1 kHz, even subtracting the
        # endpoints in seconds makes the second burst look shorter.
        for rate, burst, gap in ((8000, 5600, 8000), (44100, 6600, 44000)):
            with self.subTest(rate=rate):
                pcm = np.zeros(2 * burst + gap, dtype='<i2')
                pcm[:burst] = pcm[-burst:] = 24000
                self.wav(pcm, rate)
                clip = generate_lipsync(self.rig, self.audio, transcript='M AA P')
                before = self.weights(clip, .75 * burst / rate)
                after = self.weights(clip, (gap + 1.25 * burst) / rate)
                self.assertEqual(before['viseme_aa'], 0.)
                self.assertGreater(after['viseme_aa'], 0.)
                self.assertEqual(after['jawOpen'], after['viseme_aa'])

    def test_speech_window_limit_preserves_midpoint_ties(self):
        # Use exact binary fractions. Each midpoint falls on a boundary in
        # active time and belongs to the window after the gap.
        def window(i):
            return i / 16384, (i + .5) / 16384

        windows = (window(i) for i in range(18_000))
        cues, warnings = align_transcript('M AA T', 2., windows)
        self.assertEqual(warnings, [])
        self.assertEqual([(c['start'], c['end'], c['viseme']) for c in cues],
                         [(*window(3000), 'PP'), (*window(9000), 'aa'), (*window(15000), 'DD')])

    def test_speech_windows_are_not_rescanned_per_phone(self):
        # Count span calculations instead of depending on wall-clock speed.
        class Time(float):
            spans = 0

            def __sub__(self, other):
                Time.spans += 1
                return super().__sub__(other)

        windows = [(i, i + 1) for i in range(120)]
        with patch('rig_lipsync_alignment.float', Time, create=True):
            cues, warnings = align_transcript('ba' * 120, 120, windows)
        self.assertEqual(warnings, [])
        self.assertGreaterEqual(Time.spans, len(windows))
        self.assertLessEqual(Time.spans, 4 * len(windows) + len(cues))
        self.assertEqual([(c['start'], c['end'], c['viseme']) for c in cues],
                         [(i / 2, (i + 1) / 2, 'aa' if i % 2 else 'PP') for i in range(240)])

    def test_invalid_alignment_times_raise_value_error(self):
        for value in (10**400, math.inf, math.nan):
            for duration, windows in ((value, []), (1., [(value, 1)]), (1., [(0, value)])):
                with self.subTest(duration=duration, windows=windows), self.assertRaises(ValueError):
                    align_transcript('AA', duration, windows)

    def test_invalid_timed_cue_fields_report_transcript_error(self):
        for field, value in (('viseme', []), ('viseme', {}), ('viseme', 'unknown'),
                             ('start', -(10**400)), ('end', 10**400), ('end', math.nan)):
            with self.subTest(field=field, value=value):
                cue = {'start': 0, 'end': 1, 'viseme': 'aa'}
                cue[field] = value
                with self.assertRaises(RigError) as error:
                    timed_cues_to_clip(self.rig, [cue], 1.)
                self.assertEqual(error.exception.report['code'], 'RIG_LIPSYNC_TRANSCRIPT')

    def test_bracketed_arpabet_generates_bound_viseme_cues(self):
        rate = 8000; t = np.arange(rate) / rate
        pcm = np.where((t >= .1) & (t < .9), 19000*np.sin(2*math.pi*220*t), 0).astype('<i2')
        duration = self.wav(pcm, rate)
        clip = generate_lipsync(self.rig, self.audio, transcript='[B AE1 T]')
        validate_animation(self.rig, clip)
        self.assertEqual(clip['duration'], duration)
        self.assertGreater(self.weights(clip, .22)['viseme_PP'], 0.)

    def test_unicode_words_are_reported_instead_of_silently_truncated(self):
        cues, warnings = align_transcript('M Zürich café P', 1., [(.1, .9)])
        self.assertEqual([cue['viseme'] for cue in cues], ['PP', 'PP'])
        self.assertEqual(len(warnings), 2)
        self.assertIn('Zürich', warnings[0])
        self.assertIn('café', warnings[1])
        cues, warnings = align_transcript('cafe\u0301', 1., [(.1, .9)])
        self.assertEqual(cues, [])
        self.assertEqual(len(warnings), 1)

    def test_combining_marks_keep_unsupported_words_intact(self):
        for word in ('Pe\u030dh', 'Pe\u030d\u030dh', "Pe\u030d's", 'AA1\u20dd', 'P\u0903h'):
            with self.subTest(word=word):
                cues, warnings = align_transcript(word, 1., [(.1, .9)])
                self.assertEqual(cues, [])
                self.assertEqual(len(warnings), 1)
                self.assertIn(repr(word), warnings[0])

    def test_unsupported_apostrophized_words_take_no_speech_time(self):
        windows = [(0., 1.)]
        neighbors, _ = align_transcript('M P', 1., windows)
        for word in ("Zürich's", 'Zürich’s', "O'Bríen's", "O’Bríen's", 'Pe\u030d’s', 'AA1’s'):
            for transcript, expected in ((word, []), (f'M {word} P', neighbors)):
                with self.subTest(transcript=transcript):
                    cues, warnings = align_transcript(transcript, 1., windows)
                    self.assertEqual(cues, expected)
                    self.assertEqual(len(warnings), 1)
                    self.assertIn(repr(word), warnings[0])

    def test_curly_apostrophe_uses_the_same_graphemes_as_straight(self):
        # A detached "er" would be interpreted as a single ARPAbet phone.
        for word in ("o'er", 'o’er'):
            with self.subTest(word=word):
                cues, warnings = align_transcript(word, 1., [(0., 1.)])
                self.assertEqual(warnings, [])
                self.assertEqual([cue['viseme'] for cue in cues], ['oh', 'E', 'RR'])

    def test_digit_tokens_are_reported_without_partial_cues(self):
        cues, warnings = align_transcript('Room 2nd 66 B52', 1., [(.1, .9)])
        self.assertEqual([cue['viseme'] for cue in cues], ['RR', 'ou', 'PP'])
        self.assertEqual(len(warnings), 3)
        for token in ('2nd', '66', 'B52'):
            self.assertTrue(any(token in warning for warning in warnings), token)

    def test_stressed_arpabet_with_and_without_brackets(self):
        for spelling, expected in (('B AE1 T', ['PP', 'aa', 'DD']),
                                   ('IH0 ER1 UW2', ['ih', 'RR', 'ou'])):
            for text in (spelling, f'[{spelling}]'):
                with self.subTest(text=text):
                    cues, warnings = align_transcript(text, 1., [(.1, .9)])
                    self.assertEqual(warnings, [])
                    self.assertEqual([cue['viseme'] for cue in cues], expected)
        for token in ('AA3', 'AE12', 'T1', '[T1]', 'room2'):
            with self.subTest(token=token):
                cues, warnings = align_transcript(token, 1., [(.1, .9)])
                self.assertEqual(cues, [])
                self.assertEqual(len(warnings), 1)

    def test_timed_cues_convert_to_animation_clip(self):
        duration = self.wav(np.ones(8000, dtype='<i2') * 12000)
        cues = [{'start': .1, 'end': .35, 'viseme': 'PP'},
                {'start': .35, 'end': .7, 'viseme': 'aa'}]
        clip = timed_cues_to_clip(self.rig, cues, duration, fps=24)
        validate_animation(self.rig, clip)
        self.assertEqual(clip['duration'], duration)
        self.assertGreater(self.weights(clip, .5)['viseme_aa'], 0.)

if __name__ == '__main__': unittest.main()
