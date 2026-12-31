from copy import deepcopy
from unittest.mock import patch
import math
import struct
import tempfile
import traceback
import unittest
import wave
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
from rig_animation import evaluate_track, validate_animation
from rig_errors import RigError
from rig_facial import VISEMES, create_morph_target
from rig_lipsync import generate_lipsync, timed_cues_to_clip
from rig_test_helpers import fixture


class LipSyncTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)
        mesh = self.rig.geometry.meshes[0]
        for name in (*VISEMES, 'jawOpen'):
            mesh = create_morph_target(mesh, 'viseme_' + name if name != 'jawOpen' else name,
                                       deltas=np.zeros_like(mesh.positions))
        self.rig.geometry.meshes[0] = mesh
        self.path = Path(self.temp.name) / 'audio.wav'

    def wav(self, samples, rate=8000, channels=1):
        data = np.asarray(samples, dtype='<i2')
        with wave.open(str(self.path), 'wb') as out:
            out.setnchannels(channels); out.setsampwidth(2); out.setframerate(rate)
            out.writeframes(data.tobytes())
        return len(data) / channels / rate

    def tracks(self, clip):
        mesh = self.rig.geometry.meshes[0]
        track = next(t for t in clip['tracks'] if t['target'] == mesh.id and t['path'] == 'weights')
        return track, {name: i for i, name in enumerate(mesh.morphs)}

    def assert_key_budget(self, expected):
        limits = self.rig.manifest['limits']
        limits['keyframes'] = sum(expected)
        clip = generate_lipsync(self.rig, self.path, fps=24)
        self.assertEqual([len(track['times']) for track in clip['tracks']], expected)
        limits['keyframes'] -= 1
        with patch('rig_lipsync.neutral_pose', side_effect=AssertionError('Pose created before budget check')) as pose:
            with self.assertRaises(RigError) as error:
                generate_lipsync(self.rig, self.path, fps=24)
            self.assertEqual(error.exception.report['code'], 'RIG_LIMIT_KEYFRAMES')
            pose.assert_not_called()

    def test_split_mesh_key_budget(self):
        self.wav(np.zeros(8000))
        face = self.rig.geometry.meshes[0]
        speech = deepcopy(face)
        speech.id = 'speech'
        speech.morphs = {'viseme_aa': face.morphs.pop('viseme_aa')}
        speech.morph_defaults = {}
        self.rig.geometry.meshes.append(speech)
        self.assert_key_budget([25])
        speech.morph_defaults['viseme_aa'] = .5
        self.assert_key_budget([25, 2])
        self.wav([0] * 4000 + [16000] * 1000 + [0] * 3000)
        self.assert_key_budget([25, 25])

    def test_unbound_default_key_budget(self):
        self.wav(np.zeros(8000))
        extra = deepcopy(self.rig.geometry.meshes[0])
        extra.id = 'extra'
        extra.morphs = {'blink': extra.morphs['blink']}
        extra.morph_defaults = {'blink': .25}
        self.rig.geometry.meshes.append(extra)
        self.assert_key_budget([25, 25])

    def test_zero_silence_weight_uses_fallback_budget(self):
        self.wav(np.zeros(8000))
        self.rig.manifest['facial']['expressions']['viseme-sil'] = dict(
            schema_version=1, morphs={'viseme_sil': 0.}, bones={}, incompatible=[])
        self.assert_key_budget([2])

    def test_silence_and_fractional_endpoint(self):
        duration = self.wav(np.zeros(2101))
        clip = generate_lipsync(self.rig, self.path, fps=24)
        validate_animation(self.rig, clip)
        self.assertEqual(clip['duration'], duration)
        track, names = self.tracks(clip)
        self.assertEqual(track['times'][-1], duration)
        for row in track['values']:
            self.assertEqual(row[names['viseme_sil']], 1.)
            self.assertEqual(row[names['jawOpen']], 0.)
            self.assertTrue(all(row[names['viseme_' + v]] == 0 for v in VISEMES if v != 'sil'))

    def test_pcm_endpoint_rounds_to_last_frame_in_float32(self):
        rate = 191941
        duration = self.wav(np.zeros(math.ceil(179 * rate / 60)), rate=rate)
        self.assertGreater(duration, 179 / 60)
        self.assertEqual(np.float32(duration), np.float32(179 / 60))
        clip = generate_lipsync(self.rig, self.path, fps=60)
        track, _ = self.tracks(clip)
        self.assertEqual(track['times'][-1], duration)
        self.assertTrue(np.all(np.diff(np.float32(track['times'])) > 0))

    def assert_silence_at(self, track, names, times):
        for time in times:
            with self.subTest(time=time):
                row = evaluate_track(track, time)
                self.assertEqual(row[names['viseme_sil']], 1.)
                self.assertEqual(row[names['jawOpen']], 0.)
                self.assertTrue(all(row[names['viseme_' + v]] == 0 for v in VISEMES if v != 'sil'))

    def test_explicit_silence_cue_keeps_silence_active(self):
        clip = timed_cues_to_clip(self.rig, [{'start': .1, 'end': .5, 'viseme': 'sil'}], 1.)
        validate_animation(self.rig, clip)
        track, names = self.tracks(clip)
        self.assert_silence_at(track, names, (.1, .125, .25, .48, .5))

    def test_explicit_silence_between_frames_stops_neighboring_speech(self):
        cues = [{'start': 0., 'end': .3, 'viseme': 'aa'},
                {'start': .3, 'end': .32, 'viseme': 'sil'},
                {'start': .32, 'end': 1., 'viseme': 'PP'}]
        clip = timed_cues_to_clip(self.rig, cues, 1., fps=24)
        track, names = self.tracks(clip)
        self.assertGreater(evaluate_track(track, 7 / 24)[names['viseme_aa']], 0.)
        self.assertGreater(evaluate_track(track, 8 / 24)[names['viseme_PP']], 0.)
        self.assert_silence_at(track, names, (.3, .31, .32))

    def test_tone_bursts_stereo_decay_and_repeatability(self):
        rate = 8000
        t = np.arange(rate) / rate
        burst = np.where((t >= .15) & (t < .45), .7 * np.sin(2 * math.pi * 300 * t), 0)
        stereo = np.column_stack((burst, -burst))
        self.wav((stereo * 32767).astype('<i2').reshape(-1), channels=2)
        first = generate_lipsync(self.rig, self.path, fps=24)
        second = generate_lipsync(self.rig, self.path, fps=24)
        self.assertEqual(first['tracks'], second['tracks'])
        track, names = self.tracks(first)
        jaw = [row[names['jawOpen']] for row in track['values']]
        sil = [row[names['viseme_sil']] for row in track['values']]
        self.assertGreater(max(jaw), .1)
        self.assertLess(jaw[-1], .001)
        self.assertGreater(sil[-1], .999)
        self.assertTrue(all(0 <= v <= 1 for row in track['values'] for name, i in names.items()
                            if name.startswith('viseme_') or name == 'jawOpen' for v in [row[i]]))

    def test_spectral_bands_produce_different_shapes(self):
        rate = 8000
        t = np.arange(rate // 2) / rate
        peaks = []
        for frequency in (250, 2800):
            self.wav((.6 * 32767 * np.sin(2 * math.pi * frequency * t)).astype('<i2'))
            clip = generate_lipsync(self.rig, self.path)
            track, names = self.tracks(clip)
            row = track['values'][len(track['values']) // 2]
            peaks.append((row[names['viseme_oh']], row[names['viseme_SS']]))
        self.assertGreater(peaks[0][0], peaks[1][0])
        self.assertGreater(peaks[1][1], peaks[0][1])

    def test_pcm_widths_and_truncated_input(self):
        for width, zero in ((1, b'\x80'), (2, b'\x00' * 2),
                            (3, b'\x00' * 3), (4, b'\x00' * 4)):
            with self.subTest(width=width):
                with wave.open(str(self.path), 'wb') as out:
                    out.setnchannels(1); out.setsampwidth(width); out.setframerate(8000)
                    out.writeframes(zero * 1000)
                clip = generate_lipsync(self.rig, self.path)
                track, names = self.tracks(clip)
                self.assertTrue(all(row[names['viseme_sil']] == 1 for row in track['values']))
        self.path.write_bytes(self.path.read_bytes()[:-20])
        with self.assertRaises(RigError):
            generate_lipsync(self.rig, self.path)

    def test_declared_data_with_partial_stereo_frame_rejected(self):
        self.wav([0, 0, 0, 0], channels=2)
        wav = bytearray(self.path.read_bytes())
        for declared, contained, present in ((6, 6, 6), (6, 6, 4), (6, 4, 6), (8, 4, 8)):
            with self.subTest(declared=declared, contained=contained, present=present):
                wav[4:8] = struct.pack('<I', 36 + contained)
                wav[40:44] = struct.pack('<I', declared)
                self.path.write_bytes(wav[:44 + present])
                with self.assertRaises(RigError) as error:
                    generate_lipsync(self.rig, self.path)
                self.assertEqual(error.exception.report['code'], 'RIG_LIPSYNC_AUDIO')

    def test_missing_audio_keeps_path_out_of_diagnostics(self):
        folder = self.path.resolve().parent / 'private-recordings'
        folder.mkdir()
        missing = folder / 'unreleased-dialogue.wav'
        try:
            generate_lipsync(self.rig, missing)
        except RigError as error:
            self.assertEqual(error.report['code'], 'RIG_LIPSYNC_AUDIO')
            for diagnostic in (str(error.report), traceback.format_exc()):
                self.assertNotIn(folder.name, diagnostic)
                self.assertNotIn(missing.name, diagnostic)
            self.assertIsNone(error.__cause__)
            self.assertIsNone(error.__context__)
        else:
            self.fail('Expected a missing recording to raise RigError')

    def test_metadata_extending_past_riff_rejected(self):
        self.path.write_bytes(struct.pack('<4sI4s4sI', b'RIFF', 12, b'WAVE', b'JUNK', 100))
        with self.assertRaises(RigError) as error:
            generate_lipsync(self.rig, self.path)
        self.assertEqual(error.exception.report['code'], 'RIG_LIPSYNC_AUDIO')

    def test_pcm_after_padded_metadata(self):
        self.wav([0, 0, 0, 0], channels=2)
        wav = bytearray(self.path.read_bytes())
        wav[36:36] = b'JUNK' + struct.pack('<I', 3) + b'abc\0'
        wav[4:8] = struct.pack('<I', len(wav) - 8)
        self.path.write_bytes(wav)
        self.assertEqual(generate_lipsync(self.rig, self.path)['duration'], 2 / 8000)

    def test_authored_qualified_binding_and_partial_catalog(self):
        mesh = self.rig.geometry.meshes[0]
        self.rig.manifest['facial']['expressions']['viseme-aa'] = dict(
            schema_version=1, morphs={mesh.id + '::viseme_aa': .5}, bones={}, incompatible=[])
        self.wav((np.sin(2 * math.pi * 1000 * np.arange(4000) / 8000) * 25000).astype('<i2'))
        track, names = self.tracks(generate_lipsync(self.rig, self.path))
        self.assertTrue(any(0 < row[names['viseme_aa']] <= .5 for row in track['values']))
        for name in list(mesh.morphs):
            if name.startswith('viseme_') and name not in ('viseme_sil', 'viseme_aa'):
                del mesh.morphs[name]
        validate_animation(self.rig, generate_lipsync(self.rig, self.path))

    def test_missing_bindings_rejected(self):
        self.rig.geometry.meshes[0].morphs.clear()
        self.wav(np.zeros(1000))
        with self.assertRaises(RigError):
            generate_lipsync(self.rig, self.path)

    def test_requires_drivable_positive_speech_binding(self):
        mesh = self.rig.geometry.meshes[0]
        for name in list(mesh.morphs):
            if name not in ('viseme_sil', 'viseme_FF'):
                del mesh.morphs[name]
        self.wav(np.ones(1000) * 25000)
        with self.assertRaises(RigError) as error:
            generate_lipsync(self.rig, self.path)
        self.assertEqual(error.exception.report['code'], 'RIG_LIPSYNC_BINDING')
        mesh.morphs['viseme_aa'] = mesh.morphs['viseme_FF']
        self.rig.manifest['facial']['expressions']['viseme-aa'] = dict(
            schema_version=1, morphs={'viseme_aa': 0.}, bones={}, incompatible=[])
        with self.assertRaises(RigError) as error:
            generate_lipsync(self.rig, self.path)
        self.assertEqual(error.exception.report['code'], 'RIG_LIPSYNC_BINDING')

    def test_active_incompatible_controls_rejected(self):
        self.rig.manifest['facial']['expressions']['viseme-PP'] = dict(
            schema_version=1, morphs={'viseme_PP': 1.}, bones={}, incompatible=['jaw-open'])
        self.wav((np.sin(2 * math.pi * 300 * np.arange(4000) / 8000) * 25000).astype('<i2'))
        with self.assertRaises(RigError) as error:
            generate_lipsync(self.rig, self.path)
        self.assertEqual(error.exception.report['code'], 'RIG_EXPRESSION_CONFLICT')
        track, names = self.tracks(generate_lipsync(self.rig, self.path, transcript='M'))
        self.assertGreater(evaluate_track(track, .25)[names['viseme_PP']], 0.)
        self.assertTrue(all(row[names['jawOpen']] == 0. for row in track['values']))
        # At 25 fps the transition at .25 lies between keys and blends PP with jaw-open.
        with self.assertRaises(RigError) as error:
            generate_lipsync(self.rig, self.path, transcript='M AA', fps=25)
        self.assertEqual(error.exception.report['code'], 'RIG_EXPRESSION_CONFLICT')
        self.wav(np.zeros(1000))
        generate_lipsync(self.rig, self.path)

    def test_full_activity_has_no_silence_conflict(self):
        self.rig.manifest['facial']['expressions']['viseme-sil'] = dict(
            schema_version=1, morphs={'viseme_sil': 1.}, bones={}, incompatible=['jaw-open'])
        self.wav([16384, 16384], rate=100)
        track, names = self.tracks(generate_lipsync(self.rig, self.path))
        for row in track['values']:
            self.assertEqual(row[names['viseme_sil']], 0.)
            self.assertGreater(row[names['jawOpen']], 0.)

    def test_incompatible_controls_cannot_overlap_between_keys(self):
        self.wav([16384, -16384] + [0] * 98, rate=100)
        track, names = self.tracks(generate_lipsync(self.rig, self.path, fps=1))
        self.assertEqual(track['values'][0][names['viseme_sil']], 0.)
        self.assertEqual(track['values'][1][names['jawOpen']], 0.)
        midpoint = evaluate_track(track, .5)
        self.assertGreater(midpoint[names['viseme_sil']], 0.)
        self.assertGreater(midpoint[names['jawOpen']], 0.)
        for semantic, morph, other in (('viseme-sil', 'viseme_sil', 'jaw-open'),
                                       ('jaw-open', 'jawOpen', 'viseme-sil')):
            with self.subTest(semantic=semantic):
                self.rig.manifest['facial']['expressions'][semantic] = dict(
                    schema_version=1, morphs={morph: 1.}, bones={}, incompatible=[other])
                with self.assertRaises(RigError) as error:
                    generate_lipsync(self.rig, self.path, fps=1)
                self.assertEqual(error.exception.report['code'], 'RIG_EXPRESSION_CONFLICT')
                del self.rig.manifest['facial']['expressions'][semantic]

    def test_oversized_container_rejected(self):
        self.wav(np.zeros(8000))
        wav = self.path.read_bytes()
        junk_size = 65 * 1024 * 1024
        with self.path.open('wb') as out:
            out.write(b'RIFF' + struct.pack('<I', len(wav) - 8 + 8 + junk_size) + b'WAVE')
            out.write(b'JUNK' + struct.pack('<I', junk_size))
            out.seek(junk_size, 1)
            out.write(wav[12:])
        with self.assertRaises(RigError) as error:
            generate_lipsync(self.rig, self.path)
        self.assertEqual(error.exception.report['code'], 'RIG_LIPSYNC_AUDIO')

    def test_bad_audio_and_fps_rejected(self):
        self.wav(np.zeros(100))
        for fps in (0, 61, 1.5, True):
            with self.subTest(fps=fps), self.assertRaises(RigError):
                generate_lipsync(self.rig, self.path, fps=fps)
        self.wav([])
        with self.assertRaises(RigError):
            generate_lipsync(self.rig, self.path)
