"""Decoded PCM and caption alignment on a synthetic two-shot production."""
import copy
import hashlib
import json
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


if __name__ == '__main__':
    unittest.main()
