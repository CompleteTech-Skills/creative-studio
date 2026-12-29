"""Loudness measurement and opt-in mastering of generated PCM; nobody listens to these files."""
from array import array
import contextlib
import io
import json
import math
import ntpath
import os
from pathlib import Path, PureWindowsPath
import random
import struct
import subprocess
import sys
import tempfile
import tracemalloc
import traceback
import unittest
from unittest.mock import patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import production_audio_dsp as dsp
from production_contracts import load_project
from production_fixture import refresh_project_hashes
from production_render import canonical, file_hash, mix_audio, render_scene, render_shot, validate_render
from rig_errors import RigError
from test_production_render import fixture_project

FPS = {'numerator': 12, 'denominator': 1}
RATE = 8000


def write_wav(path, values, rate=RATE, channels=1):
    with wave.open(str(path), 'wb') as target:
        target.setnchannels(channels)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(array('h', values).tobytes())
    return Path(path)


def read_wav(path):
    with wave.open(str(path), 'rb') as source:
        return source.getparams(), array('h', source.readframes(source.getnframes()))


def tone(frequency, amplitude, seconds, rate=RATE, phase=0.0):
    return [round(amplitude * math.sin(2 * math.pi * frequency * index / rate + phase))
            for index in range(int(seconds * rate))]


def triangle(frequency, amplitude, count):
    """Integer arithmetic only, so these bytes are the same on every platform."""
    phases = ((index * frequency) % RATE for index in range(count))
    return [amplitude * (4 * min(phase, RATE - phase) - RATE) // RATE for phase in phases]


def hits(seconds, starts, amplitude, decay):
    """Decaying two-tone bursts: high peaks, low average level."""
    result = [0] * int(seconds * RATE)
    for start in starts:
        first = int(start * RATE)
        for index in range(min(RATE // 2, len(result) - first)):
            value = math.sin(index * 1.3) + .7 * math.sin(index * .31)
            result[first + index] = round(amplitude * math.exp(-index / decay) * value / 1.7)
    return result


class FloatMixTests(unittest.TestCase):
    def test_sine_levels(self):
        samples = [0.5 * math.sin(2 * math.pi * 1000 * i / 48000) for i in range(48000)]
        levels = dsp.measure(samples, 48000)
        self.assertAlmostEqual(levels['peak_dbfs'], 20 * math.log10(.5), places=6)
        self.assertAlmostEqual(levels['rms_dbfs'], 20 * math.log10(.5 / math.sqrt(2)), places=6)
        self.assertAlmostEqual(levels['lufs_approx'], -9.03, delta=.05)

    def test_overlapping_stereo_and_length(self):
        mix = [(1.8 * math.sin(2 * math.pi * 440 * i / 48000),
                .9 * math.sin(2 * math.pi * 440 * i / 48000)) for i in range(4800)]
        output, report = dsp.process(mix, 48000, enabled=True, target_lufs=-8, ceiling_dbfs=-1)
        self.assertEqual(len(output), len(mix))
        self.assertLessEqual(max(abs(v) for frame in output for v in frame), 10 ** (-1 / 20) + 1e-12)
        for original, frame in zip(mix, output):
            if abs(original[0]) > 1e-6:
                self.assertAlmostEqual(frame[1] / frame[0], .5, places=10)
        self.assertTrue(report['enabled'])

    def test_bypass_and_silence(self):
        mix = [(2.0, -1.0), (0.0, 0.0)]
        output, report = dsp.process(mix, 48000)
        self.assertEqual(output, mix)
        self.assertFalse(report['enabled'])
        output, report = dsp.process([0.0] * 100, 48000, enabled=True)
        self.assertEqual(output, [0.0] * 100)
        json.dumps(report, allow_nan=False)
        self.assertIsNone(report['before']['lufs_approx'])
        self.assertIsNone(report['after']['peak_dbfs'])

    def test_invalid_parameters(self):
        for options in ({'target_lufs': float('nan')}, {'target_lufs': 1},
                        {'ceiling_dbfs': float('inf')}, {'ceiling_dbfs': 1},
                        {'target_lufs': -1000}, {'ceiling_dbfs': -1000}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                dsp.process([.1], 48000, enabled=True, **options)
        for samples, rate in (([float('nan')], 48000), ([(.1, .2), (.1,)], 48000), ([.1], 0)):
            with self.subTest(samples=samples, rate=rate), self.assertRaises(ValueError):
                dsp.measure(samples, rate)

    def test_measure_keeps_float_and_pcm_metering_distinct(self):
        values = tone(440, 8192, 1) + [0] * (3 * RATE)
        samples = [value / dsp.FULL_SCALE for value in values]
        signal = dsp.raw_signal(io.BytesIO(array('h', values).tobytes()), 'h', 1, RATE, len(values))
        pcm = dsp.measure(signal=signal)
        floating = dsp.measure(samples=samples, sample_rate=RATE)
        self.assertEqual(pcm, dsp.measure(signal))
        self.assertEqual(floating, dsp.process(samples, RATE)[1]['before'])
        self.assertNotIn('true_peak_dbtp', floating)
        self.assertGreaterEqual(pcm['true_peak_dbtp'], pcm['peak_dbfs'])
        self.assertAlmostEqual(floating['peak_dbfs'], pcm['peak_dbfs'], places=3)
        # Only the PCM meter gates out the long silent tail.
        self.assertGreater(pcm['lufs_approx'] - floating['lufs_approx'], 5)

    def test_float_api_imports_from_project_root(self):
        program = ('import sys; sys.path.insert(0, sys.argv[1]); '
                   'from scripts.production_audio_dsp import measure, process; '
                   'print(measure(process([1.0], 48000)[0], 48000)["peak_dbfs"])')
        result = subprocess.run([sys.executable, '-I', '-c', program, str(Path(dsp.__file__).parents[1])],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), '0.0')


class AudioDspTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='hatch-audio-')
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve()

    def levels(self, values, rate=RATE, channels=1):
        return dsp.measure_wav(write_wav(self.home / 'levels.wav', values, rate, channels))['levels']

    def tracks(self):
        result = []
        for index, (frequency, gain) in enumerate(((200, 1), (310, .75), (470, 1.5))):
            path = write_wav(self.home / f'{index}.wav', triangle(frequency, 20000, RATE))
            result.append({'id': str(index), 'file': {'path': path.name, 'sha256': file_hash(path)},
                           'start_frame': index, 'duration_frames': 11 - index, 'gain': gain})
        return result

    def mix(self, name, tracks=None, **options):
        return mix_audio(self.home, self.tracks() if tracks is None else tracks, self.home / name, 12, FPS,
                         sample_rate=RATE, **options)

    def failure(self, *arguments):
        """Run the command; a failure is one JSON error that repeats no local path."""
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = dsp.main([str(value) for value in arguments])
        self.assertEqual((2, ''), (status, output.getvalue()))
        self.assertNotIn(self.home.name, errors.getvalue())
        report = json.loads(errors.getvalue())
        self.assertIs(report['ok'], False)
        return report['error']['code']

    # Measurement

    def test_k_weighting_matches_the_published_48_khz_coefficients(self):
        shelf, high_pass = dsp.k_weighting(48000)
        for expected, actual in zip((1.53512485958697, -2.69169618940638, 1.19839281085285,
                                     -1.69065929318241, .73248077421585, -1.99004745483398,
                                     .99007225036621), shelf + high_pass):
            self.assertAlmostEqual(expected, actual, places=7)

    def test_reference_tone_has_the_standard_loudness_at_every_rate(self):
        for rate in (8000, 11025, 44100, 48000):
            values = tone(997, 32767, 1, rate)
            measured = self.levels(values, rate)
            self.assertAlmostEqual(-3.01, measured['lufs_approx'], delta=.05)
            self.assertAlmostEqual(-3.01, measured['rms_dbfs'], delta=.01)
            self.assertAlmostEqual(0, measured['peak_dbfs'], delta=.05)
        stereo = self.levels([value for value in values for _ in range(2)], rate, 2)
        self.assertAlmostEqual(0, stereo['lufs_approx'], delta=.05)
        self.assertAlmostEqual(-3.01, stereo['rms_dbfs'], delta=.01)

    def test_true_peak_finds_the_level_between_samples(self):
        # A quarter-rate tone sampled at 45 degrees never touches its own peak.
        values = [round(value * min(1, index / 400, (RATE - index) / 400))
                  for index, value in enumerate(tone(RATE / 4, 30000, 1, phase=math.pi / 4))]
        measured = self.levels(values)
        self.assertAlmostEqual(-3.78, measured['peak_dbfs'], delta=.02)
        self.assertAlmostEqual(-.77, measured['true_peak_dbtp'], delta=.02)

    def test_peak_search_matches_exhaustive_search_after_a_loud_plateau(self):
        rng = random.Random(4)
        values = array('h', [12000] * 256 + [rng.choice((-11000, 11000)) for _ in range(256)])
        signal = dsp.raw_signal(io.BytesIO(values.tobytes()), 'h', 1, RATE, len(values))
        peaks = dsp.Peaks(signal)
        reported = peaks.highest()
        exact = max(peaks.exact(block) for block in range(peaks.blocks))
        self.assertGreater(exact, peaks.sample_peak)
        self.assertEqual(exact, reported)

    def test_silence_around_a_sound_is_gated_out(self):
        sound = tone(440, 8000, 3)
        padded = self.levels([0] * 3 * RATE + sound + [0] * 3 * RATE)
        self.assertAlmostEqual(self.levels(sound)['lufs_approx'], padded['lufs_approx'], delta=.7)
        # The quiet part is above the absolute gate and only the relative gate removes it.
        quiet = self.levels(sound + tone(440, 80, 6))
        self.assertAlmostEqual(self.levels(sound)['lufs_approx'], quiet['lufs_approx'], delta=.7)

    def test_relative_gating_keeps_the_absolute_floor(self):
        loud = [15, -15] * (2 * RATE)
        quiet = [5, -5] * (20 * RATE)
        self.assertIsNone(self.levels(quiet[:RATE])['lufs_approx'])
        loudness = self.levels(loud)['lufs_approx']
        self.assertAlmostEqual(-63.22, loudness, delta=.1)
        self.assertAlmostEqual(loudness, self.levels(loud + quiet)['lufs_approx'], delta=.25)

    def test_overlapping_gating_blocks_include_audio_after_the_first_block(self):
        values = [0] * 3440 + tone(440, 20000, .12)
        self.assertGreater(self.levels(values)['lufs_approx'], -30)

    def test_a_clip_shorter_than_one_gating_block_is_still_measured(self):
        long, short = tone(500, 8000, 2), tone(500, 8000, .1)
        self.assertAlmostEqual(self.levels(long)['lufs_approx'], self.levels(short)['lufs_approx'], delta=.1)

    def test_silence_and_an_empty_file_have_no_level(self):
        for values in ([0] * RATE, []):
            self.assertEqual({None}, set(self.levels(values).values()))

    # Mixing

    def test_the_default_mix_is_byte_identical_and_never_mastered(self):
        partial = self.home / 'plain.wav.partial'
        partial.write_bytes(b'other work')
        # Recorded from the mixer before mastering existed.
        for options in ({}, {'mastering': None}):
            result = self.mix('plain.wav', **options)
            self.assertEqual(b'other work', partial.read_bytes())
            self.assertEqual('329f3a8467351944bb7889458a414f0976be1471981fc79127af0bedc8f7034e', result['sha256'])
            self.assertEqual('257d07c746ecfd15bf65a459fdc3479c3ce65474f9513fef0f719d0e2eec7d04',
                             result['mix_sha256'])
            self.assertEqual(1902, result['clipped_samples'])
            self.assertNotIn('mastering', result)

    def test_an_overdriven_mix_is_limited_without_clipping(self):
        plain = self.mix('plain.wav')
        settings = dsp.mastering_settings(target_lufs=-16.0, ceiling_dbfs=-1.0)
        result = self.mix('mastered.wav', mastering=settings)
        before, after = result['mastering']['before'], result['mastering']['after']
        self.assertGreater(before['peak_dbfs'], 3)
        self.assertEqual((0, plain['clipped_samples']),
                         (result['clipped_samples'], result['mastering']['unmastered_clipped_samples']))
        self.assertLessEqual(after['true_peak_dbtp'], -1.0)
        self.assertAlmostEqual(-16, after['lufs_approx'], delta=1)
        self.assertEqual(read_wav(self.home / 'plain.wav')[0], read_wav(self.home / 'mastered.wav')[0])
        self.assertEqual(after, dsp.measure_wav(self.home / 'mastered.wav')['levels'])
        self.assertNotEqual(plain['mix_sha256'], result['mix_sha256'])
        self.assertEqual(result, self.mix('mastered.wav', mastering=settings))

    def test_a_ceiling_alone_leaves_quieter_samples_untouched(self):
        plain = self.mix('plain.wav', self.tracks()[:1])
        quiet = self.mix('limited.wav', self.tracks()[:1], mastering={'ceiling_dbfs': -1.0})
        self.assertEqual(plain['sha256'], quiet['sha256'])
        self.assertEqual((0, 0), (quiet['mastering']['gain_db'], quiet['mastering']['max_reduction_db']))
        loud = self.mix('limited.wav', mastering={'ceiling_dbfs': -6.0})['mastering']
        self.assertEqual((0, False), (loud['gain_db'], loud['normalized']))
        self.assertLessEqual(loud['after']['true_peak_dbtp'], -6)
        self.assertGreater(loud['after']['true_peak_dbtp'], -6.5)

    def test_a_silent_mix_stays_silent(self):
        result = self.mix('silent.wav', [], mastering={'target_lufs': -16.0})
        self.assertEqual((False, 0), (result['mastering']['normalized'], result['mastering']['gain_db']))
        self.assertFalse(any(read_wav(self.home / 'silent.wav')[1]))

    def test_invalid_settings_fail_before_anything_is_written(self):
        for code, settings in (('AUDIO_TARGET', {'target_lufs': math.nan}), ('AUDIO_TARGET', {'target_lufs': -4.9}),
                               ('AUDIO_TARGET', {'target_lufs': True}), ('AUDIO_TARGET', {'target_lufs': '-16'}),
                               ('AUDIO_CEILING', {'ceiling_dbfs': .1}), ('AUDIO_CEILING', {'ceiling_dbfs': -math.inf})):
            with self.subTest(settings=settings), self.assertRaises(RigError) as caught:
                self.mix('unwritten/mix.wav', mastering=settings)
            self.assertEqual(code, caught.exception.report['code'])
            self.assertFalse((self.home / 'unwritten').exists())
        self.assertIsNone(dsp.mastering_settings())

    # Limiting

    def test_soft_knee_reduces_gain_even_just_below_the_ceiling(self):
        self.assertEqual(0, dsp._reduction(-7.5, -6))
        self.assertAlmostEqual(.375, dsp._reduction(-6, -6))
        self.assertEqual(1.5, dsp._reduction(-4.5, -6))

    def test_gain_ramps_into_a_peak_and_releases_gradually(self):
        first, stop = 1600, 1620
        values = array('h', [1000] * first + [30000] * (stop - first) + [1000] * 4000)
        signal = dsp.raw_signal(io.BytesIO(values.tobytes()), 'h', 1, RATE, len(values))
        peaks = dsp.Peaks(signal)
        edges = dsp._envelope(peaks, 1.0, -6.0)
        attack, release = first // peaks.size, stop // peaks.size
        self.assertEqual(dsp.UNITY, edges[attack - 20])
        self.assertGreater(dsp.UNITY, edges[attack - 8])
        self.assertGreater(edges[attack - 8], edges[attack])
        self.assertLess(edges[release + 20], edges[release + 80])
        self.assertLess(edges[release + 80], dsp.UNITY)
        self.assertEqual(dsp.UNITY, edges[-1])

    def test_gain_interpolates_between_control_edges(self):
        values = array('h', [10000] * 8)
        signal = dsp.raw_signal(io.BytesIO(values.tobytes()), 'h', 2, RATE, 4)
        output = self.home / 'ramp.wav'
        dsp._write(signal, output, 1, [dsp.UNITY, dsp.UNITY // 2], 4)
        self.assertEqual([10000, 10000, 8750, 8750, 7500, 7500, 6250, 6250], list(read_wav(output)[1]))

    def test_control_workspace_scales_without_per_block_python_objects(self):
        class SteadyPeaks:
            blocks = 20000
            sample_peak = 28000
            bounds = array('d', [30000]) * blocks

            def exact(self, block):
                return self.sample_peak

        peaks = SteadyPeaks()
        tracemalloc.start()
        try:
            dsp._envelope(peaks, 1.0, -6.0)
            envelope_bytes = tracemalloc.get_traced_memory()[1]
            tracemalloc.reset_peak()
            dsp.Peaks.highest(peaks)
            search_bytes = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(envelope_bytes, peaks.blocks * 12)
        self.assertLess(search_bytes, peaks.blocks * 4)

    def test_a_short_clip_with_high_peaks_reaches_its_target(self):
        # The case a fixed three-second loudness window misses by almost 10 LU.
        source = write_wav(self.home / 'steps.wav', hits(2.5, (.2, .9, 1.5, 2.1), 30000, 400))
        before = dsp.measure_wav(source)['levels']
        self.assertGreater(before['peak_dbfs'] - before['rms_dbfs'], 15)
        result = dsp.master_wav(source, self.home / 'mastered.wav', target_lufs=-14.0)
        self.assertAlmostEqual(-14, result['mastering']['after']['lufs_approx'], delta=1)
        self.assertLessEqual(result['mastering']['after']['true_peak_dbtp'], -1)
        self.assertGreater(result['mastering']['max_reduction_db'], 3)
        self.assertEqual(int(2.5 * RATE), result['sample_count'])

    def test_normalization_probes_past_a_flat_or_falling_gated_reading(self):
        clicks = [0] * (2 * RATE)
        clicks[400::800] = [30000] * 20
        # The clicks are limited early. The tone initially stays outside the
        # gate or enters it on the second pass and pulls the average down.
        for amplitude, target in ((40, -25), (80, -20)):
            with self.subTest(amplitude=amplitude):
                values = clicks + [0] * RATE + tone(1000, amplitude, 2)
                source = write_wav(self.home / 'clicks.wav', values)
                output = self.home / f'limited-{amplitude}.wav'
                result = dsp.master_wav(source, output, target_lufs=target, ceiling_dbfs=-1)['mastering']
                levels = dsp.measure_wav(output)['levels']
                self.assertEqual(result['after'], levels)
                self.assertAlmostEqual(target, levels['lufs_approx'], delta=1)
                self.assertLessEqual(levels['true_peak_dbtp'], -1)
                self.assertLess(result['gain_db'], 40)

    def test_normalization_keeps_best_safe_pass_when_refinement_worsens_result(self):
        clicks = [0] * (10 * RATE)
        clicks[400::800] = [338] * 100
        # Pass 1 is safe and within 1 LU; higher gain admits the quiet tail into
        # the relative gate, pulling loudness down until the 40 dB cap.
        with self.subTest(case='tail-enters-gate'):
            source = write_wav(self.home / 'late-tail.wav', clicks + [0] * RATE + [2, -2] * (6 * RATE))
            output = self.home / 'late-tail-mastered.wav'
            result = dsp.master_wav(source, output, target_lufs=-27.4, ceiling_dbfs=-1.0)['mastering']
            levels = dsp.measure_wav(output)['levels']
            self.assertEqual(result['after'], levels)
            self.assertAlmostEqual(-27.4, levels['lufs_approx'], delta=1)
            self.assertLessEqual(levels['true_peak_dbtp'], -1.0)
            self.assertLess(result['gain_db'], 40)
            self.assertGreater(result['passes'], 1)
        # Pass 1 is safe and within 1 LU; pass 2 hits MAX_PASSES above the ceiling.
        with self.subTest(case='unsafe-final-pass'):
            source = write_wav(self.home / 'tone.wav', tone(997, 25000, 1))
            output = self.home / 'tone-mastered.wav'
            real_envelope, calls = dsp._envelope, 0

            def unsafe_second_pass(peaks, gain, ceiling_db):
                nonlocal calls
                calls += 1
                if calls == 2:
                    return array('I', [dsp.UNITY]) * (peaks.blocks + 1)
                return real_envelope(peaks, gain, ceiling_db)

            with (patch.object(dsp, 'MAX_PASSES', 2),
                  patch.object(dsp, '_envelope', side_effect=unsafe_second_pass)):
                result = dsp.master_wav(source, output, target_lufs=-9.0, ceiling_dbfs=-6.0)['mastering']
            levels = dsp.measure_wav(output)['levels']
            self.assertEqual(result['after'], levels)
            self.assertAlmostEqual(-9.0, levels['lufs_approx'], delta=1)
            self.assertLessEqual(levels['true_peak_dbtp'], -6.0)
            self.assertEqual(3, result['passes'])
        # Pass 1 is safe and closer than a safe pass 2 that hits MAX_PASSES.
        with self.subTest(case='worse-safe-final-pass'):
            source = write_wav(self.home / 'tone-worse.wav', tone(997, 25000, 1))
            output = self.home / 'tone-worse-mastered.wav'
            real_envelope, calls = dsp._envelope, 0

            def worse_second_pass(peaks, gain, ceiling_db):
                nonlocal calls
                calls += 1
                if calls == 2:
                    return real_envelope(peaks, gain, ceiling_db - 0.6)
                return real_envelope(peaks, gain, ceiling_db)

            with (patch.object(dsp, 'MAX_PASSES', 2),
                  patch.object(dsp, '_envelope', side_effect=worse_second_pass)):
                result = dsp.master_wav(source, output, target_lufs=-9.0, ceiling_dbfs=-6.0)['mastering']
            levels = dsp.measure_wav(output)['levels']
            self.assertEqual(result['after'], levels)
            self.assertAlmostEqual(-9.0, levels['lufs_approx'], delta=.5)
            self.assertLessEqual(levels['true_peak_dbtp'], -6.0)
            self.assertEqual(3, result['passes'])

    def test_normalization_can_back_off_when_the_initial_gain_admits_a_quiet_tail(self):
        clicks = [0] * (10 * RATE)
        clicks[400::800] = [325] * 100
        source = write_wav(self.home / 'tail.wav', clicks + [0] * RATE + [2, -2] * (6 * RATE))
        output = self.home / 'tail-mastered.wav'
        result = dsp.master_wav(source, output, target_lufs=-27.4, ceiling_dbfs=-1)['mastering']
        self.assertEqual(result['after'], dsp.measure_wav(output)['levels'])
        self.assertAlmostEqual(-27.4, result['after']['lufs_approx'], delta=1)
        self.assertLessEqual(result['after']['true_peak_dbtp'], -1)

    def test_normalization_continues_when_limiting_absorbs_part_of_a_gain_step(self):
        period = RATE // 5
        values = [value if index % period < period // 10 else round(value / 15)
                  for index, value in enumerate(tone(997, 30000, 1))]
        source = write_wav(self.home / 'accents.wav', values)
        result = dsp.master_wav(source, self.home / 'limited.wav', target_lufs=-9, ceiling_dbfs=-4)['mastering']
        self.assertAlmostEqual(-9, result['after']['lufs_approx'], delta=1)
        self.assertLessEqual(result['after']['true_peak_dbtp'], -4)

    def test_peaks_between_samples_are_limited_too(self):
        source = write_wav(self.home / 'between.wav', tone(RATE / 4, 32000, 1, phase=math.pi / 4))
        result = dsp.master_wav(source, self.home / 'limited.wav', ceiling_dbfs=-2.0)
        # Every sample is already below -3 dBFS, so a sample-only limiter would do nothing.
        self.assertLess(result['mastering']['before']['peak_dbfs'], -3)
        self.assertGreater(result['mastering']['max_reduction_db'], 1)
        self.assertLessEqual(result['mastering']['after']['true_peak_dbtp'], -2)

    def test_loud_first_and_last_samples_stay_below_the_ceiling(self):
        for channels in (1, 2):
            for values in ([32767] * 5, [-32768] * 64, [32767] + [0] * 500 + [-32768] * 3 + [32767]):
                source = write_wav(self.home / f'edge-{channels}-{len(values)}.wav',
                                   [value for value in values for _ in range(channels)], channels=channels)
                result = dsp.master_wav(source, self.home / f'out-{channels}-{len(values)}.wav', ceiling_dbfs=-3.0)
                self.assertLessEqual(result['mastering']['after']['true_peak_dbtp'], -3)
                self.assertEqual(len(values), result['sample_count'])

    def test_stereo_channels_share_one_gain(self):
        left, right = tone(300, 32000, 1), tone(300, 8000, 1)
        source = write_wav(self.home / 'stereo.wav', [value for pair in zip(left, right) for value in pair],
                           channels=2)
        dsp.master_wav(source, self.home / 'limited.wav', ceiling_dbfs=-9.0)
        values = read_wav(self.home / 'limited.wav')[1]
        for loud, soft in zip(values[::2], values[1::2]):
            self.assertAlmostEqual(loud / 4, soft, delta=1)

    def test_gain_is_already_low_enough_when_a_peak_arrives(self):
        values = hits(1, (.1, .4, .41, .8), 32000, 300)
        signal = dsp.Signal(lambda first, length: array('h', values[first:first + length]).tobytes(),
                            'h', 1, RATE, len(values))
        peaks = dsp.Peaks(signal)
        edges = dsp._envelope(peaks, 2.0, -6.0)
        limit = dsp.FULL_SCALE * 10 ** (-6 / 20)
        self.assertLess(min(edges), dsp.UNITY)
        for block in range(peaks.blocks):
            self.assertLessEqual(peaks.exact(block) * 2 * max(edges[block:block + 2]) / dsp.UNITY, limit)

    def test_the_written_file_is_checked_and_a_missed_ceiling_is_corrected(self):
        source = write_wav(self.home / 'loud.wav', tone(440, 32000, .5))
        too_little = lambda level, ceiling: max(0, level - ceiling - .5)
        with patch.object(dsp, '_reduction', too_little):
            result = dsp.master_wav(source, self.home / 'limited.wav', ceiling_dbfs=-6.0)
        self.assertGreater(result['mastering']['passes'], 1)
        self.assertLessEqual(result['mastering']['after']['true_peak_dbtp'], -6)

    def test_changed_source_prevents_publication_and_allows_retry(self):
        source = write_wav(self.home / 'source.wav', tone(440, 3000, 1))
        output = self.home / 'out.wav'
        master = dsp.master

        def edit_after_processing(*args):
            receipt = master(*args)
            with source.open('ab') as stream:
                stream.write(b'changed')
            return receipt

        with patch.object(dsp, 'master', edit_after_processing):
            self.assertEqual('AUDIO_INPUT', self.failure(
                'master', '--input', source, '--destination', output, '--ceiling-dbfs', '-1'))
        self.assertEqual([source], list(self.home.iterdir()))
        self.assertTrue(dsp.master_wav(source, output, ceiling_dbfs=-1)['ok'])

    def test_mix_rechecks_sources_before_replacing_previous_audio(self):
        tracks = self.tracks()[:1]
        output = self.home / 'audio.wav'
        output.write_bytes(b'previous')
        master = dsp.master

        def edit_after_processing(*args):
            receipt = master(*args)
            write_wav(self.home / tracks[0]['file']['path'], [0] * (RATE + 1))
            return receipt

        with patch.object(dsp, 'master', edit_after_processing), self.assertRaisesRegex(ValueError, 'changed'):
            self.mix(output.name, tracks, mastering={'ceiling_dbfs': -1})
        self.assertEqual(b'previous', output.read_bytes())
        self.assertFalse(list(self.home.glob('.audio-*')))

    def test_stage_cleanup_preserves_publication_and_refusal(self):
        source = write_wav(self.home / 'source.wav', [1, -1] * RATE)
        tracks = [{'file': {'path': source.name, 'sha256': file_hash(source)}}]
        cleanup = tempfile.TemporaryDirectory.cleanup

        def cleanup_error(stage):
            cleanup(stage)
            raise OSError('cleanup failed')

        with patch.object(tempfile.TemporaryDirectory, 'cleanup', cleanup_error):
            for name, write in (
                ('standalone.wav', lambda path, **settings: dsp.master_wav(source, path, **settings)),
                ('mix.wav', lambda path, **settings: self.mix(path.name, tracks, mastering=settings)),
            ):
                output = self.home / name
                with self.subTest(name=name, case='refused'), self.assertRaises(RigError) as caught:
                    write(output, target_lufs=-16)
                self.assertEqual('AUDIO_TARGET_UNREACHABLE', caught.exception.report['code'])
                self.assertFalse(output.exists())
                with self.subTest(name=name, case='published'):
                    result = write(output, ceiling_dbfs=-1)
                    self.assertEqual(file_hash(output), result['sha256'])

    def test_commands_reject_directory_only_wav_paths(self):
        source = write_wav(self.home / 'source.wav', [1, -1])
        suffixes = ('/', '/.', '\\', '\\.') if os.name == 'nt' else ('/', '/.')
        for index, suffix in enumerate(suffixes):
            invalid = str(source) + suffix
            with self.subTest(command='measure', suffix=suffix):
                self.assertEqual('AUDIO_INPUT', self.failure('measure', '--input', invalid))
            with self.subTest(command='master', argument='input', suffix=suffix):
                output = self.home / f'copy{index}.wav'
                self.assertEqual('AUDIO_INPUT', self.failure(
                    'master', '--input', invalid, '--destination', output, '--ceiling-dbfs', '-1'))
                self.assertFalse(output.exists())
            with self.subTest(command='master', argument='destination', suffix=suffix):
                output = self.home / f'exports{index}'
                self.assertEqual('AUDIO_DESTINATION', self.failure(
                    'master', '--input', source, '--destination', str(output) + suffix, '--ceiling-dbfs', '-1'))
                self.assertFalse(output.exists())
        self.assertEqual([source], list(self.home.iterdir()))

    def test_mix_rejects_directory_only_wav_paths(self):
        track = self.tracks()[0]
        output = self.home / 'mix.wav'
        output.write_bytes(b'previous')
        for suffix in ('/', '/.'):
            with self.subTest(argument='input', suffix=suffix):
                invalid = {**track['file'], 'path': track['file']['path'] + suffix}
                with self.assertRaises(RigError) as caught:
                    self.mix(output.name, [{**track, 'file': invalid}])
                self.assertEqual('AUDIO_INPUT', caught.exception.report['code'])
                self.assertEqual(b'previous', output.read_bytes())
            with self.subTest(argument='output', suffix=suffix):
                with self.assertRaises(RigError) as caught:
                    mix_audio(self.home, [track], str(output) + suffix, 12, FPS, sample_rate=RATE,
                              mastering={'ceiling_dbfs': -1})
                self.assertEqual('AUDIO_DESTINATION', caught.exception.report['code'])
                self.assertEqual(b'previous', output.read_bytes())

    def test_invalid_input_parent_cannot_select_a_different_file(self):
        source = write_wav(self.home / 'source.wav', [1, -1])
        for parent in (self.home / 'missing', source):
            with self.subTest(parent=parent.name):
                invalid = parent / '..' / source.name
                if not invalid.is_file():
                    self.assertEqual('AUDIO_INPUT', self.failure('measure', '--input', invalid))

    def test_bad_command_arguments_return_private_json_errors(self):
        for args in (('measure', '--bad', self.home), ('master', '--input', 'in.wav',
                      '--destination', 'out.wav', '--target-lufs', self.home)):
            with self.subTest(command=args[0]):
                self.assertEqual('AUDIO_USAGE', self.failure(*args))

    def test_early_refusal_preserves_existing_partial(self):
        source = write_wav(self.home / 'quiet.wav', tone(440, 3, 1))
        tracks = [{'file': {'path': source.name, 'sha256': file_hash(source)}}]
        partial = self.home / 'audio.wav.partial'
        partial.write_bytes(b'other work')
        with self.assertRaises(RigError) as caught:
            self.mix('audio.wav', tracks, mastering={'target_lufs': -16})
        self.assertEqual('AUDIO_TARGET_UNREACHABLE', caught.exception.report['code'])
        self.assertEqual({source, partial}, set(self.home.iterdir()))
        self.assertEqual(b'other work', partial.read_bytes())

    def test_failed_pass_preserves_previous_mix_and_link(self):
        tracks = self.tracks()
        self.mix('audio.wav', tracks)
        output = self.home / 'audio.wav'
        original = file_hash(output)
        partial = self.home / 'audio.wav.partial'
        os.link(output, partial)
        files = set(self.home.iterdir())
        with self.assertRaises(RigError) as caught:
            self.mix('audio.wav', tracks, mastering={'target_lufs': -5, 'ceiling_dbfs': -20})
        self.assertEqual('AUDIO_TARGET_UNREACHABLE', caught.exception.report['code'])
        self.assertEqual(file_hash(output), original)
        self.assertEqual(files, set(self.home.iterdir()))
        self.assertTrue(partial.samefile(output))

    def test_an_unreachable_target_publishes_nothing(self):
        click = [0] * RATE
        click[3000] = 20000
        source, output = write_wav(self.home / 'click.wav', click), self.home / 'new' / 'mastered.wav'
        self.assertEqual('AUDIO_TARGET_UNREACHABLE', self.failure(
            'master', '--input', source, '--destination', output, '--target-lufs', '-16.0'))
        self.assertEqual([], list(output.parent.iterdir()))

    def test_undefined_loudness_refuses_a_target_for_nonzero_audio(self):
        for name, values in (('late', [0] * 3280 + tone(440, 20000, .08)),
                             ('quiet', tone(440, 3, 1))):
            with self.subTest(name=name):
                source = write_wav(self.home / f'{name}.wav', values)
                output = self.home / f'{name}-mastered.wav'
                self.assertIsNone(dsp.measure_wav(source)['levels']['lufs_approx'])
                self.assertEqual('AUDIO_TARGET_UNREACHABLE', self.failure(
                    'master', '--input', source, '--destination', output, '--target-lufs', '-16'))
                self.assertFalse(output.exists())
                limited = dsp.master_wav(source, output, ceiling_dbfs=-1)
                self.assertFalse(limited['mastering']['normalized'])
                self.assertEqual(values, list(read_wav(output)[1]))

    def test_gain_cap_error_names_the_cap_and_suggests_a_lower_target(self):
        source = write_wav(self.home / 'quiet.wav', tone(997, 16, 1))
        output = self.home / 'limited.wav'
        self.assertIsNotNone(dsp.measure_wav(source)['levels']['lufs_approx'])
        with self.assertRaises(RigError) as caught:
            dsp.master_wav(source, output, target_lufs=-16)
        report = caught.exception.report
        self.assertEqual('AUDIO_TARGET_UNREACHABLE', report['code'])
        self.assertIn('40 dB gain limit', report['message'])
        self.assertIn('lower target', report['message'])
        self.assertNotIn('higher ceiling', report['message'])
        self.assertFalse(output.exists())

    def test_ceiling_blocked_target_names_the_peak_ceiling_and_suggests_a_higher_ceiling(self):
        click = [0] * RATE
        click[3000] = 20000
        for name, values, target, ceiling in (
            ('loud-tone', tone(997, 30000, 1), -5, -20),
            ('sparse-click', click, -16, -1),
        ):
            with self.subTest(case=name):
                source = write_wav(self.home / f'{name}.wav', values)
                output = self.home / f'{name}-limited.wav'
                with self.assertRaises(RigError) as caught:
                    dsp.master_wav(source, output, target_lufs=target, ceiling_dbfs=ceiling)
                report = caught.exception.report
                self.assertEqual('AUDIO_TARGET_UNREACHABLE', report['code'])
                self.assertIn('peak ceiling', report['message'])
                self.assertIn('higher ceiling', report['message'])
                self.assertNotIn('40 dB gain limit', report['message'])
                self.assertFalse(output.exists())
        quiet_spike = tone(997, 16, 1)
        quiet_spike[3000] = 300
        for name, values, target, ceiling in (
            ('quiet-with-spike', quiet_spike, -16, -1),
            ('quiet-low-ceiling', tone(997, 50, 1), -16, -20),
        ):
            with self.subTest(case=name):
                source = write_wav(self.home / f'{name}.wav', values)
                output = self.home / f'{name}-limited.wav'
                with self.assertRaises(RigError) as caught:
                    dsp.master_wav(source, output, target_lufs=target, ceiling_dbfs=ceiling)
                report = caught.exception.report
                self.assertEqual('AUDIO_TARGET_UNREACHABLE', report['code'])
                self.assertIn('peak ceiling', report['message'])
                self.assertIn('40 dB gain limit', report['message'])
                self.assertIn('lower target', report['message'])
                self.assertNotIn('higher ceiling', report['message'])
                self.assertFalse(output.exists())

    def test_wav_duration_limit_applies_to_both_commands(self):
        short = write_wav(self.home / 'short.wav', [0] * RATE)
        long = write_wav(self.home / 'long.wav', [0] * (RATE + 1))
        output = self.home / 'unwritten' / 'out.wav'
        with patch.object(dsp, 'MAX_DURATION_SECONDS', 1, create=True):
            self.assertEqual(RATE, dsp.measure_wav(short)['sample_count'])
            self.assertEqual('AUDIO_LIMIT', self.failure('measure', '--input', long))
            self.assertEqual('AUDIO_LIMIT', self.failure('master', '--input', long, '--destination', output,
                                                        '--ceiling-dbfs', '-1'))
        self.assertFalse(output.parent.exists())

    def test_direct_mix_checks_mastering_duration_before_opening_the_bus(self):
        output = self.home / 'unwritten' / 'out.wav'
        with (patch('production_render.tempfile.TemporaryFile', side_effect=AssertionError('opened mix bus')),
              self.assertRaises(RigError) as caught):
            mix_audio(self.home, [], output, 7200, {'numerator': 1, 'denominator': 1},
                      sample_rate=RATE, mastering={'ceiling_dbfs': -1})
        self.assertEqual('AUDIO_LIMIT', caught.exception.report['code'])
        self.assertFalse(output.parent.exists())

    # Command and files

    def test_master_rejects_nul_before_staging_or_publishing_a_shorter_name(self):
        source = write_wav(self.home / 'source.wav', [100, -100])
        for name in ('mix\0.wav', 'mix\0folder/out.wav'):
            with self.subTest(name=name):
                with (patch.object(dsp.tempfile, 'TemporaryDirectory', side_effect=AssertionError('staged')),
                      self.assertRaises(RigError) as caught):
                    dsp.master_wav(source, self.home / name, ceiling_dbfs=-1)
                self.assertEqual('AUDIO_DESTINATION', caught.exception.report['code'])
                self.assertEqual([source], list(self.home.iterdir()))

    def test_windows_wav_destinations_are_rejected_before_staging(self):
        source = write_wav(self.home / 'source.wav', [1, -1])
        check_path = dsp.check_wav_path

        def windows_check(raw, **options):
            # Simulate only filename validation. File I/O still uses the host OS.
            with patch('rig_errors.os', wraps=os) as windows, patch('rig_errors.Path', PureWindowsPath):
                windows.name, windows.path = 'nt', ntpath
                return check_path(raw, **options)

        with (patch.object(dsp, 'check_wav_path', check_path if os.name == 'nt' else windows_check),
              patch.object(dsp, 'audio_stage', wraps=dsp.audio_stage) as stage):
            for name in ('mix.wav.', 'mix.wav ', 'aux.wav', 'mix.wav:stream'):
                for command in ('master', 'mix'):
                    with self.subTest(name=name, command=command):
                        with self.assertRaises(RigError) as caught:
                            if command == 'master':
                                dsp.master_wav(source, self.home / name, ceiling_dbfs=-1)
                            else:
                                self.mix(name, [])
                        self.assertEqual('AUDIO_DESTINATION', caught.exception.report['code'])
                        stage.assert_not_called()
                        self.assertEqual([source], list(self.home.iterdir()))

    def test_unencodable_destination_is_rejected_before_staging(self):
        source = write_wav(self.home / 'source.wav', [1, -1])
        with (patch.object(os, 'fsencode', side_effect=UnicodeError('invalid filename')),
              patch.object(dsp.tempfile, 'TemporaryDirectory', side_effect=AssertionError('staged')),
              self.assertRaises(RigError) as caught):
            dsp.master_wav(source, self.home / 'out.wav', ceiling_dbfs=-1)
        self.assertEqual('AUDIO_DESTINATION', caught.exception.report['code'])
        self.assertEqual([source], list(self.home.iterdir()))

    def test_mix_rejects_invalid_destination_before_creating_parent_or_staging(self):
        names = ['mix\0.wav', 'folder\0/out.wav']
        if os.name == 'posix':
            names += ['\ud800mix.wav', '\ud800folder/out.wav']
        for name in names:
            with self.subTest(name=ascii(name)):
                output = self.home / 'unwritten' / name
                with (patch.object(dsp, 'audio_stage') as unused,
                      self.assertRaises(RigError) as caught):
                    mix_audio(self.home, [], output, 1, FPS, sample_rate=RATE)
                self.assertEqual('AUDIO_DESTINATION', caught.exception.report['code'])
                self.assertNotIn(str(self.home), ''.join(traceback.format_exception(caught.exception)))
                self.assertIsNone(caught.exception.__context__)
                self.assertFalse((self.home / 'unwritten').exists())
                unused.assert_not_called()

    def test_command_reports_levels_and_never_replaces_a_file(self):
        source, output = write_wav(self.home / 'in.wav', tone(440, 3000, 1)), self.home / 'out.wav'
        original, stdout = source.read_bytes(), io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(0, dsp.main(['master', '--input', str(source), '--destination', str(output),
                                          '--target-lufs', '-16.0', '--ceiling-dbfs', '-1.0']))
        report = json.loads(stdout.getvalue())
        self.assertEqual((True, False, file_hash(output)), (report['ok'], report['listened'], report['sha256']))
        self.assertNotIn(self.home.name, stdout.getvalue())
        published = output.read_bytes()
        for destination in (output, source):
            self.assertEqual('AUDIO_DESTINATION', self.failure(
                'master', '--input', source, '--destination', destination, '--target-lufs', '-20'))
        self.assertEqual((original, published), (source.read_bytes(), output.read_bytes()))
        self.assertEqual({'in.wav', 'out.wav'}, {path.name for path in self.home.iterdir()})
        self.assertEqual('AUDIO_SETTINGS', self.failure('master', '--input', source, '--destination',
                                                        self.home / 'other.wav'))
        blocked = self.home / 'in.wav' / 'below-a-file.wav'
        self.assertEqual('AUDIO_OUTPUT', self.failure('master', '--input', source, '--destination', blocked,
                                                      '--ceiling-dbfs', '-1'))

    def test_invalid_pcm_layout_is_rejected_before_publication(self):
        source = write_wav(self.home / 'input.wav', [0, 0], channels=2)
        good = source.read_bytes()
        cases = {'12-bit': good[:34] + struct.pack('<H', 12) + good[36:],
                 'wrong-alignment': good[:32] + struct.pack('<H', 2) + good[34:]}
        if sys.version_info >= (3, 12):  # wave supports WAVE_FORMAT_EXTENSIBLE
            pcm_guid = bytes.fromhex('01000000 0000 1000 8000 00aa00389b71')
            extended = (b'RIFF' + struct.pack('<I', len(good) - 8 + 24) + good[8:16]
                        + struct.pack('<IH', 40, 0xfffe) + good[22:36]
                        + struct.pack('<HHI', 22, 16, 3) + pcm_guid + good[36:])
            source.write_bytes(extended)
            self.assertEqual(1, dsp.measure_wav(source)['sample_count'])
            cases['12-valid-bits'] = extended[:38] + struct.pack('<H', 12) + extended[40:]
        for size in (2, 6):
            cases[f'{size}-bytes'] = (b'RIFF' + struct.pack('<I', 36 + size) + good[8:40]
                                      + struct.pack('<I', size) + bytes(size - 2) + struct.pack('<h', 100))
        for name, payload in cases.items():
            source.write_bytes(payload)
            output = self.home / (name + '.wav')
            with self.subTest(name=name, command='measure'):
                self.assertEqual('AUDIO_FORMAT', self.failure('measure', '--input', source))
            with self.subTest(name=name, command='master'):
                self.assertEqual('AUDIO_FORMAT', self.failure('master', '--input', source,
                                                            '--destination', output, '--target-lufs', '-16'))
                self.assertFalse(output.exists())
            with self.subTest(name=name, command='mix'):
                track = {'file': {'path': source.name, 'sha256': file_hash(source)}}
                with self.assertRaisesRegex(ValueError, 'invalid PCM WAV'):
                    self.mix(name + '-mix.wav', [track], mastering={'target_lufs': -16})
                self.assertFalse((self.home / (name + '-mix.wav')).exists())

    def test_empty_stereo_wav_with_padded_metadata_is_valid(self):
        source = write_wav(self.home / 'empty.wav', [], channels=2)
        good = source.read_bytes()
        extra = b'JUNK' + struct.pack('<I', 1) + b'x\0'
        source.write_bytes(b'RIFF' + struct.pack('<I', 36 + 2 * len(extra)) + good[8:12]
                           + extra + good[12:36] + extra + good[36:])
        self.assertEqual(0, dsp.measure_wav(source)['sample_count'])
        output = self.home / 'empty-copy.wav'
        result = dsp.master_wav(source, output, target_lufs=-16)
        self.assertFalse(result['mastering']['normalized'])
        self.assertEqual(read_wav(source), read_wav(output))

    def test_damaged_and_unsupported_inputs_use_project_errors(self):
        good = write_wav(self.home / 'good.wav', tone(440, 9000, 1)).read_bytes()

        def header(offset, layout, value):
            return good[:offset] + struct.pack(layout, value) + good[offset + struct.calcsize(layout):]
        cases = {'empty': (b'', 'AUDIO_FORMAT'), 'text': (b'not audio' * 9, 'AUDIO_FORMAT'),
                 'no-samples-chunk': (good[:36], 'AUDIO_FORMAT'), 'short-header': (good[:20], 'AUDIO_FORMAT'),
                 'float-format': (header(20, '<H', 3), 'AUDIO_FORMAT'),
                 'no-channels': (header(22, '<H', 0), 'AUDIO_FORMAT'),
                 'three-channels': (header(22, '<H', 3), 'AUDIO_FORMAT'),
                 'no-rate': (header(24, '<I', 0), 'AUDIO_FORMAT'),
                 'high-rate': (header(24, '<I', 4000000000), 'AUDIO_FORMAT'),
                 'eight-bit': (header(34, '<H', 8), 'AUDIO_FORMAT'),
                 'cut-samples': (good[:-501], 'AUDIO_TRUNCATED'),
                 'false-length': (header(40, '<I', 0xfffffff0), 'AUDIO_TRUNCATED')}
        for name, (payload, code) in cases.items():
            path = self.home / (name + '.wav')
            path.write_bytes(payload)
            with self.subTest(name=name):
                self.assertEqual(code, self.failure('measure', '--input', path))
        self.assertEqual('AUDIO_INPUT', self.failure('measure', '--input', self.home / 'absent.wav'))
        self.assertEqual('AUDIO_INPUT', self.failure('measure', '--input', self.home))
        self.assertEqual('AUDIO_INPUT', self.failure('measure', '--input', 'a\0b.wav'))

    if os.name == 'posix':
        def test_wav_publication_through_a_directory_symlink_followed_by_dot_dot(self):
            source = write_wav(self.home / 'source.wav', [100, -100] * 100)
            tracks = [{'file': {'path': source.name, 'sha256': file_hash(source)}}]
            for mode in ('master', 'plain-mix', 'mastered-mix'):
                with self.subTest(mode=mode):
                    work = self.home / mode / 'work'
                    exports = self.home / mode / 'exports'
                    session = exports / 'session'
                    work.mkdir(parents=True)
                    session.mkdir(parents=True)
                    link = work / 'link'
                    link.symlink_to(session, target_is_directory=True)
                    destination = link / '..' / 'take.wav'

                    if mode == 'master':
                        result = dsp.master_wav(source, destination, ceiling_dbfs=-1)
                    else:
                        settings = {'ceiling_dbfs': -1} if mode == 'mastered-mix' else None
                        result = self.mix(destination, tracks, mastering=settings)

                    published = exports / destination.name
                    self.assertCountEqual(work.iterdir(), [link])
                    self.assertCountEqual(exports.iterdir(), [session, published])
                    self.assertEqual(file_hash(published), result['sha256'])

        def test_standalone_wav_round_trip_with_local_names(self):
            source = write_wav(self.home / 'source.wav', tone(440, 12000, .05, 48000), rate=48000)
            for name in ('aux.wav', 'take:2?.wav', r'side\track.wav', 'mix.wav.', 'mix.wav '):
                with self.subTest(name=name):
                    output = self.home / name
                    receipt = dsp.master_wav(source, output, ceiling_dbfs=-6)
                    measured = dsp.measure_wav(output)
                    self.assertEqual(receipt['mastering']['after'], measured['levels'])
                    self.assertEqual((1, 48000), (measured['channels'], measured['sample_rate']))
                    source = output  # The next master must also accept the local name.

        def test_links_are_refused_without_a_raw_error(self):
            write_wav(self.home / 'real.wav', tone(440, 9000, 1))
            (self.home / 'link.wav').symlink_to(self.home / 'real.wav')
            (self.home / 'loop').symlink_to(self.home / 'loop')
            for path in (self.home / 'link.wav', self.home / 'loop', self.home / 'loop' / 'a.wav'):
                self.assertEqual('AUDIO_INPUT', self.failure('measure', '--input', path))
            self.assertEqual('AUDIO_OUTPUT', self.failure(
                'master', '--input', self.home / 'real.wav', '--destination', self.home / 'loop' / 'a.wav',
                '--ceiling-dbfs', '-1'))

    def test_package_wav_reader_can_import_macos_path_helper(self):
        source = write_wav(self.home / 'in.wav', [0] * RATE)
        program = ('import sys; sys.path.insert(0, sys.argv[1]); '
                   'from types import SimpleNamespace; from scripts import rig_errors; '
                   'from scripts.production_audio_dsp import master_wav, measure_wav; '
                   'rig_errors.sys = SimpleNamespace(platform="darwin"); '
                   'master_wav(sys.argv[2], sys.argv[3], ceiling_dbfs=-1); '
                   'print(measure_wav(sys.argv[3])["sample_count"])')
        result = subprocess.run([sys.executable, '-I', '-c', program, str(Path(dsp.__file__).parents[1]),
                                 str(source), str(self.home / 'out.wav')], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), str(RATE))

    def test_command_needs_neither_pillow_nor_numpy(self):
        source = write_wav(self.home / 'in.wav', tone(440, 3000, 1))
        program = ('import sys; sys.modules["PIL"] = sys.modules["numpy"] = None; sys.path.insert(0, sys.argv.pop(1));'
                   'import production_audio_dsp; raise SystemExit(production_audio_dsp.main())')
        result = subprocess.run([sys.executable, '-c', program, str(Path(dsp.__file__).parent), 'master',
                                 '--input', str(source), '--destination', str(self.home / 'out.wav'),
                                 '--target-lufs', '-16.0'], capture_output=True, text=True)
        self.assertEqual((0, ''), (result.returncode, result.stderr))
        self.assertTrue(json.loads(result.stdout)['mastering']['normalized'])


class ProductionMasteringTests(unittest.TestCase):
    """The render path: opt-in, resumable, and scene-wide rather than per shot."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='hatch-audio-render-')
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve()
        self.project = self.home / 'project'
        fixture_project(self.project)
        cue = write_wav(self.project / 'cue.wav', triangle(300, 30000, RATE))
        path = self.project / 'scene-one.json'
        scene = json.loads(path.read_text('utf-8'))
        origin = {'kind': 'fixture', 'fixture': True, 'origin': 'Generated test cue'}
        scene['shots'][0]['audio'] = [
            {'id': name, 'file': {'path': 'cue.wav', 'sha256': file_hash(cue)}, 'start_frame': start,
             'duration_frames': 6 - start, 'speaker': None, 'text': 'Test cue', 'mouth_cues': [], 'gain': 1,
             'provenance': origin} for name, start in (('one', 0), ('two', 1))]
        path.write_bytes(canonical(scene) + b'\n')
        refresh_project_hashes(self.project)

    def command(self, *arguments):
        import production
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = production.main(['render', '--project', str(self.project), *arguments])
        return status, errors.getvalue()

    def manifest(self, folder):
        return json.loads((folder / 'render-manifest.json').read_text('utf-8'))

    def test_processor_change_during_mastering_keeps_the_loaded_digest(self):
        from production_workflow import _cached_render_freshness, _render_artifacts

        bundle = load_project(self.project / 'project.json')
        output = self.project / 'mastered'
        shot = 'mastered/render-manifest.json'
        target = {'scene_id': 'scene-one', 'shot_id': 'first'}
        processor = self.home / 'production_audio_dsp.py'
        source = Path(dsp.__file__).read_bytes()
        processor.write_bytes(source)
        original = file_hash(processor)
        write = dsp._write

        def update_processor(*args):
            processor.write_bytes(source + b'\n# Updated during mastering\n')
            write(*args)

        with patch.object(dsp, '__file__', str(processor)):
            with patch.object(dsp, '_write', update_processor):
                render_shot(bundle, 'first', output, mastering={'ceiling_dbfs': -1})
            self.assertNotEqual(original, file_hash(processor))
            self.assertEqual(original, self.manifest(output)['audio']['mastering']['processor_sha256'])
            with self.assertRaisesRegex(ValueError, 'mastering processor'):
                _render_artifacts(self.project, shot, target, bundle=bundle)
            stale = _cached_render_freshness(self.project, bundle)['affected_renders']
            self.assertEqual([shot], [item['path'] for item in stale])

            # A second call in this process still runs the original code.
            result = dsp.master_wav(self.project / 'cue.wav', self.home / 'out.wav', ceiling_dbfs=-1)
            self.assertEqual(original, result['mastering']['processor_sha256'])

    def test_processor_change_stales_only_mastered_reviews_and_cached_renders(self):
        from production_workflow import _cached_render_freshness, _render_artifacts

        bundle = load_project(self.project / 'project.json')
        for name, settings in (('plain', None), ('mastered', {'ceiling_dbfs': -1})):
            render_shot(bundle, 'first', self.project / name, mastering=settings)
            render_scene(bundle, 'scene-one', self.project / (name + '-scene'), mastering=settings)
        target = {'scene_id': 'scene-one', 'shot_id': 'first'}
        shot = 'mastered/render-manifest.json'
        scene = 'mastered-scene/render-manifest.json'
        before = _cached_render_freshness(self.project, bundle)
        self.assertEqual([], before['affected_renders'])
        _render_artifacts(self.project, shot, target, bundle=bundle)
        with patch.object(dsp, '__file__', __file__):
            after = _cached_render_freshness(self.project, bundle)
            with self.subTest(check='restore'):
                self.assertEqual({shot, scene}, {item['path'] for item in after['affected_renders']})
                self.assertEqual(set(before['reusable_renders']) - {shot, scene}, set(after['reusable_renders']))
            with self.subTest(check='review'):
                _render_artifacts(self.project, 'plain/render-manifest.json', target, bundle=bundle)
                with self.assertRaisesRegex(ValueError, 'mastering processor'):
                    _render_artifacts(self.project, shot, target, bundle=bundle)

    def test_missing_or_changed_mastering_settings_invalidate_cached_audio(self):
        from production_workflow import _cached_render_freshness

        bundle = load_project(self.project / 'project.json')
        shot, scene = self.project / 'shot', self.project / 'scene'
        render_shot(bundle, 'first', shot, mastering={'target_lufs': -16})
        render_scene(bundle, 'scene-one', scene, mastering={'ceiling_dbfs': -1})
        for folder in (shot, scene):
            manifest = self.manifest(folder)
            if folder == shot:
                del manifest['audio']['mastering']
            else:
                manifest['audio']['mastering']['ceiling_dbfs'] = -20
            (folder / 'render-manifest.json').write_bytes(canonical(manifest))
        stale = _cached_render_freshness(self.project, bundle)['affected_renders']
        self.assertEqual({'shot/render-manifest.json', 'scene/render-manifest.json'},
                         {item['path'] for item in stale})

    def test_scene_render_is_mastered_only_on_request(self):
        plain, mastered = self.home / 'plain', self.home / 'mastered'
        self.assertEqual(0, self.command('--scene', 'scene-one', '--destination', str(plain))[0])
        self.assertEqual(0, self.command('--scene', 'scene-one', '--destination', str(mastered),
                                         '--target-lufs', '-16.0', '--ceiling-dbfs', '-1.0')[0])
        before, after = self.manifest(plain), self.manifest(mastered)
        self.assertNotIn('mastering', before['audio'])
        self.assertGreater(before['audio']['clipped_samples'], 0)
        self.assertEqual(0, after['audio']['clipped_samples'])
        self.assertAlmostEqual(-16, after['audio']['mastering']['after']['lufs_approx'], delta=1)
        self.assertEqual(before['audio']['sample_count'], after['audio']['sample_count'])
        self.assertEqual(before['frames'], after['frames'])
        self.assertTrue(validate_render(mastered)['ok'])
        # The shot checkpoints are inputs to the scene and stay unmastered.
        self.assertEqual(*(file_hash(folder / 'shots/first/audio.wav') for folder in (plain, mastered)))
        # Rendering again without the options gives back the plain mix and reuses every frame.
        repeated = render_scene(self.project / 'project.json', 'scene-one', mastered)
        self.assertEqual({'rendered_frames': 0, 'reused_frames': 6}, repeated['operation'])
        self.assertEqual(before['audio'], repeated['audio'])

    def test_render_numeric_errors_do_not_echo_paths(self):
        import production
        for option in ('--target-lufs', '--ceiling-dbfs'):
            errors = io.StringIO()
            with self.subTest(option=option), contextlib.redirect_stderr(errors):
                with self.assertRaises(SystemExit) as caught:
                    production.build_parser().parse_args(['render', option, str(self.home)])
                self.assertEqual(2, caught.exception.code)
                self.assertNotIn(self.home.name, errors.getvalue())

    def test_an_unreachable_shot_target_keeps_the_rendered_frames(self):
        output = self.home / 'shot'
        status, errors = self.command('--shot', 'first', '--destination', str(output), '--target-lufs', '99')
        self.assertEqual(2, status)
        self.assertIn('loudness target must be a number', errors)
        self.assertFalse(output.exists())
        status, errors = self.command('--shot', 'first', '--destination', str(output),
                                      '--target-lufs', '-5', '--ceiling-dbfs', '-20')
        self.assertEqual(2, status)
        self.assertEqual('AUDIO_TARGET_UNREACHABLE', json.loads(errors.splitlines()[-1])['code'])
        self.assertIn('cannot reach the loudness target', errors)
        self.assertIn('peak ceiling', errors)
        self.assertIn('higher ceiling', errors)
        self.assertNotIn('40 dB gain limit', errors)
        self.assertNotIn(self.home.name, errors)
        self.assertEqual('partial', self.manifest(output)['status'])
        self.assertFalse((output / 'audio.wav.partial').exists())
        result = render_shot(self.project / 'project.json', 'first', output, mastering={'target_lufs': -16.0})
        self.assertEqual(6, result['operation']['reused_frames'])
        self.assertTrue(result['audio']['mastering']['normalized'])

    def test_failed_scene_retry_preserves_existing_audio_and_reuses_frames(self):
        output = self.home / 'scene'
        bundle = self.project / 'project.json'
        original = render_scene(bundle, 'scene-one', output)
        status, errors = self.command('--scene', 'scene-one', '--destination', str(output),
                                      '--target-lufs', '-5', '--ceiling-dbfs', '-20')
        self.assertEqual(2, status)
        self.assertEqual('AUDIO_TARGET_UNREACHABLE', json.loads(errors.splitlines()[-1])['code'])
        self.assertIn('cannot reach the loudness target', errors)
        partial = self.manifest(output)
        self.assertEqual('partial', partial['status'])
        self.assertEqual(original['frames'], partial['frames'])
        self.assertEqual(original['audio']['sha256'], file_hash(output / 'audio.wav'))
        self.assertFalse((output / 'audio.wav.partial').exists())
        repeated = render_scene(bundle, 'scene-one', output)
        self.assertEqual({'rendered_frames': 0, 'reused_frames': 6}, repeated['operation'])
        self.assertTrue(validate_render(output)['ok'])

    def test_long_mastered_render_fails_preflight_for_shots_and_scenes(self):
        bundle = load_project(self.project / 'project.json')
        bundle['project']['render']['fps'] = {'numerator': 1, 'denominator': 1}
        bundle['project']['limits']['max_frames'] = 7200
        bundle['project']['limits']['max_work_bytes'] = 512 * 1024 * 1024
        bundle['shots']['first']['duration_frames'] = 7200
        for render, identifier in ((render_shot, 'first'), (render_scene, 'scene-one')):
            with self.subTest(render=render.__name__):
                output = self.home / render.__name__
                with (patch('production_render._lock_output', side_effect=AssertionError('entered render')),
                      self.assertRaises(RigError) as caught):
                    render(bundle, identifier, output, mastering={'target_lufs': -16})
                self.assertEqual('AUDIO_LIMIT', caught.exception.report['code'])
                self.assertFalse(output.exists())

    def test_mastered_scene_checks_silent_shot_at_its_own_rate_before_rendering(self):
        bundle = load_project(self.project / 'project.json')
        bundle['project']['render']['fps'] = {'numerator': 1, 'denominator': 1}
        bundle['project']['limits'].update(max_frames=2801, max_work_bytes=768 * 1024 * 1024)
        silent, cue = bundle['shots']['second'], bundle['shots']['first']
        silent['duration_frames'] = 2800  # Stereo at 48 kHz exceeds 512 MiB, unlike the 8 kHz scene.
        cue['duration_frames'] = 1
        cue['audio'] = [{**cue['audio'][0], 'duration_frames': 1}]
        bundle['scenes'][0]['shots'] = [silent, cue]
        output = self.home / 'scene'
        with (patch('production_render._lock_output', side_effect=AssertionError('entered render')),
              self.assertRaisesRegex(ValueError, '512 MiB')):
            render_scene(bundle, 'scene-one', output, mastering={'ceiling_dbfs': -1})
        self.assertFalse(output.exists())

    def test_mastering_preflights_every_track_and_the_combined_track_count(self):
        bundle = load_project(self.project / 'project.json')
        tracks = bundle['shots']['first']['audio']
        second = bundle['shots']['second']
        bundle['scenes'][0]['shots'] = [bundle['shots']['first'], second]
        other = write_wav(self.project / 'other.wav', [1, -1], rate=48000)
        other_track = {**tracks[1], 'file': {'path': other.name, 'sha256': file_hash(other)}}
        first = tracks[0]
        for name, render, identifier, shot_tracks, scene_tracks, problem in (
            ('mixed-shot', render_shot, 'first', [first, other_track], [], 'rate mismatch'),
            ('mixed-scene', render_scene, 'scene-one', [first], [other_track], 'rate mismatch'),
            ('track-count', render_scene, 'scene-one', [first] * 17, [first] * 16, 'at most 32'),
        ):
            with self.subTest(case=name):
                tracks[:] = [{**track, 'id': f'cue-{i}'} for i, track in enumerate(shot_tracks)]
                second['audio'] = [{**track, 'id': f'other-{i}'} for i, track in enumerate(scene_tracks)]
                output = self.home / name
                with (patch('production_render._lock_output', side_effect=AssertionError('entered render')),
                      self.assertRaisesRegex(ValueError, problem)):
                    render(bundle, identifier, output, mastering={'ceiling_dbfs': -1})
                self.assertFalse(output.exists())

    def test_render_rejects_a_truncated_header_without_a_traceback(self):
        cue = self.project / 'cue.wav'
        cue.write_bytes(b'RIFF')
        path = self.project / 'scene-one.json'
        scene = json.loads(path.read_text('utf-8'))
        for track in scene['shots'][0]['audio']:
            track['file']['sha256'] = file_hash(cue)
        path.write_bytes(canonical(scene) + b'\n')
        refresh_project_hashes(self.project)
        output = self.home / 'damaged'
        status, errors = self.command('--shot', 'first', '--destination', str(output), '--ceiling-dbfs', '-1')
        self.assertEqual(2, status)
        self.assertIn('invalid PCM WAV', errors)
        self.assertFalse(output.exists())

    def test_mastering_work_counts_against_the_render_budget(self):
        bundle = load_project(self.project / 'project.json')
        bundle['project']['limits']['max_work_bytes'] = 1024 * 1024
        for render, identifier in ((render_shot, 'first'), (render_scene, 'scene-one')):
            with self.subTest(render=render.__name__):
                output = self.home / render.__name__
                with self.assertRaisesRegex(RigError, 'max_work_bytes'):
                    render(bundle, identifier, output, mastering={'ceiling_dbfs': -1})
                self.assertFalse(output.exists())
                self.assertEqual('complete', render(bundle, identifier, output)['status'])


if __name__ == '__main__':
    unittest.main()
