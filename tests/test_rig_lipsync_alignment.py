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
                self.assertEqual(bool(windows), earlier_speech)
                self.assertTrue(all(start < end <= duration for start, end in windows))
                validate_animation(self.rig, clip)
                self.assertEqual(clip['duration'], duration)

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

    def test_digit_tokens_are_reported_without_partial_cues(self):
        cues, warnings = align_transcript('Room 2nd 66 B52', 1., [(.1, .9)])
        self.assertEqual([cue['viseme'] for cue in cues], ['RR', 'ou', 'PP'])
        self.assertEqual(len(warnings), 3)
        for token in ('2nd', '66', 'B52'):
            self.assertTrue(any(token in warning for warning in warnings), token)

    def test_timed_cues_convert_to_animation_clip(self):
        duration = self.wav(np.ones(8000, dtype='<i2') * 12000)
        cues = [{'start': .1, 'end': .35, 'viseme': 'PP'},
                {'start': .35, 'end': .7, 'viseme': 'aa'}]
        clip = timed_cues_to_clip(self.rig, cues, duration, fps=24)
        validate_animation(self.rig, clip)
        self.assertEqual(clip['duration'], duration)
        self.assertGreater(self.weights(clip, .5)['viseme_aa'], 0.)

if __name__ == '__main__': unittest.main()
