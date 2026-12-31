"""Offline export checks for aligned dialogue, ducked effects and master WAVs."""
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import production_stems
from production_stems import export_stems


def decoded(path):
    with wave.open(str(path), 'rb') as stream:
        params = (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(),
                  stream.getnframes())
        payload = stream.readframes(stream.getnframes())
    if params[1] == 2:
        import struct
        values = [value[0] / 32768 for value in struct.iter_unpack('<h', payload)]
    else:
        raise AssertionError('export must be signed 16-bit PCM')
    channels, _, _, frames = params
    return params, [tuple(values[i:i + channels]) for i in range(0, len(values), channels)]


class ProductionStemsTests(unittest.TestCase):
    def test_two_shot_stems_decode_aligned_and_show_gain_stages(self):
        rate = 24000
        # Two three-second shots: speech occupies caption-aligned ranges with
        # local foley crossing each cue and silence available for release.
        count = rate * 6
        dialogue = [[0.0, 0.0] for _ in range(count)]
        effects = []
        for i in range(count):
            shot_local = i % (rate * 3)
            in_line = (rate // 2 <= shot_local < rate * 2)
            voice = 0.35 if in_line else 0.0
            dialogue[i] = [voice, voice]
            foley = 0.2 * math.sin(2 * math.pi * 330 * i / rate)
            effects.append([foley, -foley])

        with tempfile.TemporaryDirectory(prefix='production-stems-') as temporary:
            destination = Path(temporary) / 'stems'
            files = export_stems(dialogue, effects, rate, destination,
                                 attack_ms=12, release_ms=80, duck_db=12,
                                 threshold=0.05, master_enabled=True,
                                 target_lufs=-14, ceiling_dbfs=-1)
            self.assertEqual(set(files), {'dialogue', 'sfx', 'master'})
            self.assertEqual({Path(files[name]).name for name in files},
                             {'dialogue.wav', 'sfx.wav', 'master.wav'})
            self.assertEqual(set(p.name for p in destination.iterdir()),
                             {'dialogue.wav', 'sfx.wav', 'master.wav'})
            decoded_files = {name: decoded(files[name]) for name in files}
            for params, samples in decoded_files.values():
                self.assertEqual(params, (2, 2, rate, count))
                self.assertEqual(len(samples), count)

            voice = decoded_files['dialogue'][1]
            sfx = decoded_files['sfx'][1]
            master = decoded_files['master'][1]
            # Caption-like cue ranges are exact frame boundaries in both shots.
            for start, end in ((rate // 2, rate * 2),
                               (rate * 3 + rate // 2, rate * 5)):
                self.assertGreater(abs(voice[start][0]), 0.34)
                self.assertEqual(voice[start - 1], (0.0, 0.0))
                self.assertGreater(abs(voice[end - 1][0]), 0.34)
                self.assertEqual(voice[end], (0.0, 0.0))
                # Compare the steady middle against the known un-ducked level.
                before = [effects[i][0] for i in range(start + 3000, end - 3000)]
                after = [sfx[i][0] for i in range(start + 3000, end - 3000)]
                input_rms = math.sqrt(sum(v * v for v in before) / len(before))
                output_rms = math.sqrt(sum(v * v for v in after) / len(after))
                self.assertAlmostEqual(20 * math.log10(output_rms / input_rms), -12, delta=0.5)
                # During a sufficiently long silent tail the effects recover.
                tail = [frame[0] for frame in sfx[end + rate // 3:end + rate // 2]]
                source_tail = [effects[i][0] for i in range(end + rate // 3,
                                                              end + rate // 2)]
                tail_rms = math.sqrt(sum(v * v for v in tail) / len(tail))
                source_rms = math.sqrt(sum(v * v for v in source_tail) / len(source_tail))
                self.assertAlmostEqual(tail_rms / source_rms, 1.0, delta=0.02)

            peak = max(abs(sample) for frame in master for sample in frame)
            self.assertLessEqual(peak, 10 ** (-1 / 20) + 1 / 32768)
            self.assertLess(peak, 1.0)

    def test_mismatched_lengths_do_not_publish_any_files(self):
        with tempfile.TemporaryDirectory(prefix='production-stems-length-') as temporary:
            destination = Path(temporary) / 'stems'
            with self.assertRaises(ValueError):
                export_stems([[0.1, 0.1]] * 10, [[0.2, -0.2]] * 9,
                             24000, destination)
            self.assertFalse(destination.exists())

    def test_failed_wav_write_does_not_publish_partial_directory(self):
        with tempfile.TemporaryDirectory(prefix='production-stems-write-') as temporary:
            destination = Path(temporary) / 'stems'
            with mock.patch.object(production_stems.wave, 'open',
                                   side_effect=OSError('simulated write failure')):
                with self.assertRaises(OSError):
                    export_stems([[0.1, 0.1]] * 10, [[0.2, -0.2]] * 10,
                                 24000, destination)
            self.assertFalse(destination.exists())
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_existing_destination_is_never_replaced(self):
        with tempfile.TemporaryDirectory(prefix='production-stems-existing-') as temporary:
            destination = Path(temporary) / 'stems'
            destination.mkdir()
            marker = destination / 'keep.txt'
            marker.write_text('existing', encoding='utf-8')
            with self.assertRaises((FileExistsError, ValueError, OSError)):
                export_stems([[0.1]] * 10, [[0.2]] * 10, 24000, destination)
            self.assertEqual(marker.read_text(encoding='utf-8'), 'existing')
            self.assertEqual([item.name for item in destination.iterdir()], ['keep.txt'])


if __name__ == '__main__':
    unittest.main()
