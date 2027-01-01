"""Decoded PCM and caption alignment on a synthetic two-shot production."""
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from production_contracts import load_project
from production_fixture import build_fixture_project, refresh_project_hashes
from production_render import render_scene
from production_stems import export_stems
from production_subtitles import export_subtitles


def parse_captions(text, kind):
    """Read exported cue times independently, in milliseconds."""
    blocks = text.strip().split('\n\n')
    if kind == 'vtt':
        if blocks.pop(0) != 'WEBVTT':
            raise ValueError('missing WebVTT header')
    separator = ',' if kind == 'srt' else r'\.'
    stamp = r'(\d{2}):([0-5]\d):([0-5]\d)' + separator + r'(\d{3})'
    cues = []
    for index, block in enumerate(blocks, 1):
        lines = block.splitlines()
        if kind == 'srt' and lines.pop(0) != str(index):
            raise ValueError('bad SRT index')
        match = re.fullmatch(stamp + ' --> ' + stamp, lines.pop(0))
        if not match or len(lines) != 1:
            raise ValueError('bad cue')
        values = list(map(int, match.groups()))
        def milliseconds(parts):
            h, m, s, ms = parts
            return ((h * 60 + m) * 60 + s) * 1000 + ms
        cues.append((milliseconds(values[:4]), milliseconds(values[4:]), lines[0]))
    return cues


class ProductionAVAcceptanceTests(unittest.TestCase):
    def render_fixture(self, home):
        root = home / 'project'
        build_fixture_project(root)
        scene_path = root / 'first-scene.json'
        scene = json.loads(scene_path.read_text(encoding='utf-8'))
        second = copy.deepcopy(scene['shots'][0])
        second['id'] = 'answer'
        scene['shots'].append(second)
        cast_path = root / 'cast.json'
        cast = json.loads(cast_path.read_text(encoding='utf-8'))
        for character in cast['characters']:
            character['name'] = {'a': 'Milo', 'b': 'Luma'}[character['id']]
        cast_path.write_text(json.dumps(cast), encoding='utf-8')
        rate = 24000
        # A constant nonzero signed value gives an exact observable edge at every cue boundary.
        for shot, start, duration, speaker, text, value in (
                (scene['shots'][0], 8, 3, 'a', 'Ready?', 1200),
                (scene['shots'][1], 1, 4, 'b', 'Ready.', -1800)):
            path = root / 'audio' / (speaker + '.wav')
            path.parent.mkdir(exist_ok=True)
            with wave.open(str(path), 'wb') as source:
                source.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
                source.writeframes(struct.pack('<h', value) * rate)
            shot['audio'] = [{'id': 'line-' + speaker, 'speaker': speaker, 'text': text,
                              'file': {'path': 'audio/' + path.name,
                                       'sha256': hashlib.sha256(path.read_bytes()).hexdigest()},
                              'start_frame': start, 'duration_frames': duration, 'gain': 0.5,
                              'provenance': {'kind': 'fixture', 'fixture': True,
                                             'origin': 'Synthetic constant PCM test cue'},
                              'mouth_cues': []}]
        scene_path.write_text(json.dumps(scene), encoding='utf-8')
        refresh_project_hashes(root)
        project = json.loads((root / 'project.json').read_text(encoding='utf-8'))
        fps = project['render']['fps']
        bundle = load_project(root)
        render_scene(bundle, 'first-scene', home / 'render', track_layers=False)
        export_subtitles(root, home / 'captions', scene_id='first-scene')
        with wave.open(str(home / 'render' / 'audio.wav'), 'rb') as audio:
            self.assertEqual((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()), (2, 2, rate))
            frames = audio.getnframes()
            payload = audio.readframes(frames)
            self.assertEqual(len(payload), frames * 4)
        samples = list(struct.iter_unpack('<hh', payload))
        captions = {kind: (home / 'captions' / ('subtitles.' + kind)).read_text(encoding='utf-8')
                    for kind in ('srt', 'vtt')}
        return scene, fps, rate, samples, payload, captions

    def test_pcm_and_caption_alignment_across_cut_is_repeatable(self):
        outputs = []
        for _ in range(2):
            with tempfile.TemporaryDirectory(prefix='production-av-') as tmp:
                scene, fps, rate, samples, pcm, captions = self.render_fixture(Path(tmp))
                shots = scene['shots']
                num, den = fps['numerator'], fps['denominator']
                # Derive expectations from authored shot-local frames, never the render manifest.
                def sample(frame):
                    return (2 * frame * rate * den + num) // (2 * num)
                def ms(frame):
                    return frame * 1000 * den // num
                cut = shots[0]['duration_frames']
                total = sum(shot['duration_frames'] for shot in shots)
                lines = [shots[0]['audio'][0], shots[1]['audio'][0]]
                ranges = [(lines[0]['start_frame'], lines[0]['start_frame'] + lines[0]['duration_frames']),
                          (cut + lines[1]['start_frame'], cut + lines[1]['start_frame'] + lines[1]['duration_frames'])]
                (a, b), (c, d) = [(sample(start), sample(end)) for start, end in ranges]
                self.assertEqual(len(samples), sample(total))
                self.assertTrue(all(pair == (0, 0) for pair in samples[:a]))
                self.assertTrue(all(pair == (600, 600) for pair in samples[a:b]))
                self.assertTrue(all(pair == (0, 0) for pair in samples[b:c]))
                self.assertLess(b, sample(cut))
                self.assertLess(sample(cut), c)
                self.assertTrue(all(pair == (-900, -900) for pair in samples[c:d]))
                self.assertTrue(all(pair == (0, 0) for pair in samples[d:]))
                self.assertEqual(max(abs(value) for pair in samples for value in pair), 900)
                self.assertLess(max(abs(value) for pair in samples for value in pair), 32767)
                expected = [(ms(start), ms(end), text) for (start, end), text in
                            zip(ranges, ('Milo: Ready?', 'Luma: Ready.'))]
                for kind, text in captions.items():
                    with self.subTest(kind=kind):
                        self.assertEqual(parse_captions(text, kind), expected)
                outputs.append((pcm, captions))
        self.assertEqual(outputs[0], outputs[1])

    def test_exported_stems_decode_aligned_to_two_shot_captions(self):
        with tempfile.TemporaryDirectory(prefix='production-stems-') as tmp:
            home = Path(tmp)
            scene, fps, rate, _, _, captions = self.render_fixture(home)
            num, den = fps['numerator'], fps['denominator']
            def sample(frame):
                return (2 * frame * rate * den + num) // (2 * num)

            shots = scene['shots']
            cut = shots[0]['duration_frames']
            total = sum(shot['duration_frames'] for shot in shots)
            line_ranges = [(shots[0]['audio'][0]['start_frame'],
                            shots[0]['audio'][0]['start_frame'] + shots[0]['audio'][0]['duration_frames']),
                           (cut + shots[1]['audio'][0]['start_frame'],
                            cut + shots[1]['audio'][0]['start_frame'] + shots[1]['audio'][0]['duration_frames'])]
            frames = sample(total)
            dialogue = [[.30 if any(sample(a) <= i < sample(b) for a, b in line_ranges) else 0.0]
                        for i in range(frames)]
            # Continuous foley spans dialogue and silence so attack and release are observable.
            effects = [[.20] for _ in range(frames)]
            paths = export_stems(dialogue, effects, rate, home / 'stems',
                                 attack_ms=20, release_ms=100, duck_db=12, threshold=.05)
            self.assertEqual(set(paths), {'dialogue', 'sfx', 'master'})
            decoded = {}
            for name, path in paths.items():
                with wave.open(str(path), 'rb') as stream:
                    self.assertEqual((stream.getnchannels(), stream.getsampwidth(), stream.getframerate()),
                                     (1, 2, rate))
                    self.assertEqual(stream.getnframes(), frames)
                    data = stream.readframes(frames)
                decoded[name] = [value[0] / 32768 for value in struct.iter_unpack('<h', data)]

            speech_start, speech_end = (sample(line_ranges[0][0]), sample(line_ranges[0][1]))
            self.assertTrue(all(abs(value - .30) < 1 / 32768 for value in decoded['dialogue'][speech_start:speech_end]))
            self.assertTrue(all(value == 0 for value in decoded['dialogue'][:speech_start]))
            # Gain is applied after the attack ramp; silence after the cue recovers to unity.
            steady_start = speech_start + rate // 5
            before_power = sum(frame[0] * frame[0] for frame in effects[steady_start:speech_end])
            after_power = sum(value * value for value in decoded['sfx'][steady_start:speech_end])
            self.assertAlmostEqual(10 * math.log10(after_power / before_power), -12, delta=.5)
            recovery_start = speech_end + rate // 2
            self.assertGreater(decoded['sfx'][-1], .199)
            self.assertGreater(decoded['sfx'][-1], decoded['sfx'][recovery_start])
            self.assertLessEqual(max(abs(value) for value in decoded['master']), 1.0)
            expected = [parse_captions(captions[kind], kind) for kind in ('srt', 'vtt')]
            self.assertEqual(expected[0], expected[1])
            for (start_ms, end_ms, _), (start, end) in zip(expected[0], line_ranges):
                self.assertEqual(start_ms, start * 1000 * den // num)
                self.assertEqual(end_ms, end * 1000 * den // num)
                self.assertTrue(any(abs(value) > 0 for value in decoded['dialogue'][sample(start):sample(end)]))


if __name__ == '__main__':
    unittest.main()
