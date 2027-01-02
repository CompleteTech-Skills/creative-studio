"""Opt-in whole-program mastering is deterministic and leaves default PCM intact."""
import array
import math
from pathlib import Path
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from production_render import mix_audio, render_scene, render_shot
from test_production_render import fixture_project


class ProductionMixMasteringTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.rate = 8000
        self.frames = 4200

    def tearDown(self):
        self.temp.cleanup()

    def source(self, name, samples):
        path = self.root/name
        values = array.array('h', samples)
        with wave.open(str(path), 'wb') as out:
            out.setnchannels(2)
            out.setsampwidth(2)
            out.setframerate(self.rate)
            out.writeframes(values.tobytes())
        return {'id': name, 'file': {'path': name}}

    def read(self, path):
        with wave.open(str(path), 'rb') as src:
            data = src.readframes(src.getnframes())
            return src.getnchannels(), src.getsampwidth(), src.getframerate(), src.getnframes(), array.array('h', data)

    def test_default_and_enabled_mastering_span_block_boundary_and_respect_ceiling(self):
        left = [24000 if index % 2 else -24000 for index in range(self.frames)]
        right = [6000 if index % 2 else -6000 for index in range(self.frames)]
        interleaved = [v for pair in zip(left, right) for v in pair]
        tracks = [self.source('a.wav', interleaved), self.source('b.wav', interleaved)]
        fps = {'numerator': self.rate, 'denominator': self.frames}
        plain = mix_audio(self.root, tracks, self.root/'plain.wav', 1, fps, sample_rate=self.rate)
        mastered = mix_audio(self.root, tracks, self.root/'master.wav', 1, fps, sample_rate=self.rate,
                             mastering=True, target_lufs=-16.0, ceiling_dbfs=-3.0)
        self.assertGreater(plain['clipped_samples'], 0)
        self.assertEqual(mastered['clipped_samples'], 0)
        channels, width, rate, count, pcm = self.read(self.root/'master.wav')
        self.assertEqual((channels, width, rate, count), (2, 2, self.rate, self.frames))
        self.assertLessEqual(max(abs(value) for value in pcm), round(32767*10**(-3/20)))
        self.assertGreater(abs(pcm[0]), abs(pcm[1]))
        self.assertEqual(pcm[:2], pcm[8192:8194])
        self.assertNotEqual(plain['sha256'], mastered['sha256'])

    def test_silence_stays_exact_and_invalid_mastering_settings_are_rejected(self):
        fps = {'numerator': self.rate, 'denominator': self.frames}
        result = mix_audio(self.root, [], self.root/'silence.wav', 1, fps, sample_rate=self.rate,
                           mastering=True, target_lufs=-16.0, ceiling_dbfs=-1.0)
        self.assertEqual(result['clipped_samples'], 0)
        self.assertEqual(set(self.read(self.root/'silence.wav')[-1]), {0})
        for options in ({'target_lufs': -121}, {'target_lufs': math.inf},
                        {'ceiling_dbfs': 1}, {'ceiling_dbfs': math.nan}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                mix_audio(self.root, [], self.root/'bad.wav', 1, fps, sample_rate=self.rate,
                          mastering=True, **options)
        with self.assertRaisesRegex(ValueError, 'limited to 10 seconds'):
            mix_audio(self.root, [], self.root/'too-long.wav', 11,
                      {'numerator': 1, 'denominator': 1}, sample_rate=48000, mastering=True)

    def test_rerender_binds_mastering_settings_and_preserves_default_audio(self):
        bundle = fixture_project(self.root/'project')
        cue_path = self.root/'project'/'assets'/'render-cue.wav'
        values = array.array('h', [v for _ in range(4200) for v in (24000, 12000)])
        with wave.open(str(cue_path), 'wb') as out:
            out.setnchannels(2)
            out.setsampwidth(2)
            out.setframerate(self.rate)
            out.writeframes(values.tobytes())
        track = {'id': 'render-cue', 'file': {'path': 'assets/render-cue.wav'}}
        bundle['shots']['first']['audio'] = [{**track, 'start_frame': 0, 'duration_frames': 6}]
        destination = self.root/'render'
        plain = render_shot(bundle, 'first', destination)
        plain_again = render_shot(bundle, 'first', destination)
        self.assertEqual(plain['audio']['sha256'], plain_again['audio']['sha256'])
        mastered = render_shot(bundle, 'first', destination, mastering=True,
                               target_lufs=-16, ceiling_dbfs=-3)
        self.assertEqual(mastered['operation']['reused_frames'], 6)
        self.assertNotEqual(plain['audio']['sha256'], mastered['audio']['sha256'])
        self.assertEqual(mastered['audio_settings'],
                         {'enabled': True, 'target_lufs': -16, 'ceiling_dbfs': -3})
        rerun = render_shot(bundle, 'first', destination, mastering=True,
                            target_lufs=-16, ceiling_dbfs=-2)
        self.assertNotEqual(mastered['audio']['sha256'], rerun['audio']['sha256'])
        self.assertEqual(rerun['audio_settings']['ceiling_dbfs'], -2)
        scene = render_scene(bundle, 'scene-one', self.root/'scene', mastering=True,
                             target_lufs=-16, ceiling_dbfs=-3)
        self.assertEqual(scene['audio_settings'],
                         {'enabled': True, 'target_lufs': -16, 'ceiling_dbfs': -3})
        self.assertEqual(scene['audio']['sample_count'], 4000)
        self.assertTrue(scene['audio']['mastering']['enabled'])

    def test_overlong_scene_mastering_fails_before_creating_destination(self):
        bundle = fixture_project(self.root/'long-project')
        bundle['shots']['first']['duration_frames'] = 121
        destination = self.root/'overlong-scene'
        with self.assertRaisesRegex(ValueError, 'limited to 10 seconds'):
            render_scene(bundle, 'scene-one', destination, mastering=True)
        self.assertFalse(destination.exists())


if __name__ == '__main__':
    unittest.main()
