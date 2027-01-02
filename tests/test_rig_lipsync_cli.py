import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import rig as rig_cli
from rig_animation import evaluate_track, validate_animation
from rig_facial import VISEMES
from rig_gltf import export_geometry
from rig_jobs import create_run, save_rig
from rig_models import load_rig
from rig_skinning import generate_skin_weights
from test_rig_math import chain_skeleton
from test_rig_skinning import test_geometry


def _run_snapshot(root: Path) -> dict[str, str]:
    snapshot = {}
    for path in sorted(root.rglob('*')):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            snapshot[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return snapshot


class LipSyncCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        geometry = test_geometry()
        mesh = geometry.meshes[0]
        delta = np.zeros_like(mesh.positions)
        for name in (*VISEMES, 'jawOpen'):
            morph_name = 'viseme_' + name if name != 'jawOpen' else name
            mesh.morphs[morph_name] = {'POSITION': delta.copy()}
        source = self.root / 'face.glb'
        export_geometry(geometry, source, provenance={'fixture': True})
        self.run_dir = self.root / 'run'
        rig = create_run(source, self.run_dir, identifier='face-rig')
        rig.manifest['skeleton'] = chain_skeleton(3)
        rig.weights = generate_skin_weights(rig.geometry, rig.skeleton)
        save_rig(rig, operation='test-fixture')
        self.rig = load_rig(self.run_dir)
        self.mesh = self.rig.geometry.meshes[0]
        self.morph_index = {name: i for i, name in enumerate(self.mesh.morphs)}
        self.morph_for = {name.lower(): name for name in self.mesh.morphs}
        self.audio = self.root / 'speech.wav'
        self.write_wav_tone(duration=1.0)
        self.before_snapshot = _run_snapshot(self.run_dir)

    def write_wav_tone(self, duration=1.0, rate=8000, freq=350, active=(0.1, 0.9)):
        count = round(duration * rate)
        t = np.arange(count) / rate
        start, end = active
        samples = np.where((t >= start) & (t < end), 0.7 * np.sin(2 * math.pi * freq * t), 0.0)
        data = (samples * 32767).astype('<i2')
        with wave.open(str(self.audio), 'wb') as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(rate)
            out.writeframes(data.tobytes())
        return count / rate

    def run_cli(self, *args):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = rig_cli.main(['generate-lipsync', *args])
        return code, json.loads(stdout.getvalue())

    def weight_track(self, clip):
        return next(t for t in clip['tracks'] if t['target'] == self.mesh.id and t['path'] == 'weights')

    def test_audio_only_cli_writes_validated_clip_and_preserves_run(self):
        output = self.root / 'audio-clip.json'
        code, payload = self.run_cli('--run-dir', str(self.run_dir), '--audio', str(self.audio),
                                     '--fps', '24', '--output', str(output))
        self.assertEqual(code, 0)
        self.assertTrue(output.is_file())
        reopened = json.loads(output.read_text(encoding='utf-8'))
        self.assertEqual(reopened, payload)
        validate_animation(self.rig, reopened)
        self.assertEqual(reopened['duration'], 1.0)
        self.assertEqual(reopened['fps'], 24)
        self.assertEqual(_run_snapshot(self.run_dir), self.before_snapshot)

    def test_transcript_cli_writes_validated_clip_and_preserves_run(self):
        output = self.root / 'transcript-clip.json'
        code, _payload = self.run_cli('--run-dir', str(self.run_dir), '--audio', str(self.audio),
                                      '--transcript', 'M AA P', '--fps', '24', '--output', str(output))
        self.assertEqual(code, 0)
        self.assertTrue(output.is_file())
        reopened = json.loads(output.read_text(encoding='utf-8'))
        validate_animation(self.rig, reopened)
        track = self.weight_track(reopened)
        self.assertTrue(any(row[self.morph_index['viseme_pp']] > 0 for row in track['values']))
        self.assertTrue(any(row[self.morph_index['viseme_aa']] > 0 for row in track['values']))
        self.assertEqual(_run_snapshot(self.run_dir), self.before_snapshot)

    def test_cues_cli_reopens_samples_boundaries_and_preserves_run(self):
        cues = [
            {'start': 0.0, 'end': 0.3, 'viseme': 'aa'},
            {'start': 0.3, 'end': 0.32, 'viseme': 'sil'},
            {'start': 0.32, 'end': 0.8, 'viseme': 'PP'},
        ]
        cues_path = self.root / 'cues.json'
        cues_path.write_text(json.dumps(cues), encoding='utf-8')
        output = self.root / 'nested' / 'cues-clip.json'
        code, _payload = self.run_cli('--run-dir', str(self.run_dir), '--audio', str(self.audio),
                                      '--cues', str(cues_path), '--fps', '24', '--output', str(output))
        self.assertEqual(code, 0)
        self.assertTrue(output.is_file())
        reopened = json.loads(output.read_text(encoding='utf-8'))
        validate_animation(self.rig, reopened)
        self.assertEqual(reopened['duration'], 1.0)
        track = self.weight_track(reopened)

        # Sample inside aa cue.
        at_aa = evaluate_track(track, 0.15)
        self.assertGreater(at_aa[self.morph_index['viseme_aa']], 0.9)
        self.assertGreater(at_aa[self.morph_index['jawopen']], 0.9)
        self.assertEqual(at_aa[self.morph_index['viseme_pp']], 0.0)

        # Sample explicit silence boundaries between 24 fps frames.
        for t in (0.3, 0.31, 0.32):
            row = evaluate_track(track, t)
            self.assertEqual(row[self.morph_index['viseme_sil']], 1.0)
            self.assertEqual(row[self.morph_index['viseme_aa']], 0.0)
            self.assertEqual(row[self.morph_index['viseme_pp']], 0.0)
            self.assertEqual(row[self.morph_index['jawopen']], 0.0)

        # Sample inside PP cue and trailing gap.
        at_pp = evaluate_track(track, 0.55)
        self.assertGreater(at_pp[self.morph_index['viseme_pp']], 0.9)
        self.assertEqual(at_pp[self.morph_index['jawopen']], 0.0)
        at_end = evaluate_track(track, 0.95)
        self.assertEqual(at_end[self.morph_index['viseme_sil']], 1.0)
        self.assertEqual(_run_snapshot(self.run_dir), self.before_snapshot)

    def test_simultaneous_transcript_and_cues_rejected_without_output(self):
        cues_path = self.root / 'cues.json'
        cues_path.write_text(json.dumps([{'start': 0.0, 'end': 0.2, 'viseme': 'aa'}]), encoding='utf-8')
        output = self.root / 'conflict.json'
        code, payload = self.run_cli('--run-dir', str(self.run_dir), '--audio', str(self.audio),
                                     '--transcript', 'M AA', '--cues', str(cues_path), '--output', str(output))
        self.assertEqual(code, 1)
        self.assertFalse(payload['ok'])
        self.assertFalse(output.exists())

    def test_existing_output_not_overwritten(self):
        output = self.root / 'existing.json'
        output.write_text('{"keep": true}\n', encoding='utf-8')
        code, payload = self.run_cli('--run-dir', str(self.run_dir), '--audio', str(self.audio),
                                     '--output', str(output))
        self.assertEqual(code, 1)
        self.assertFalse(payload['ok'])
        self.assertEqual(payload['error']['code'], 'RIG_OUTPUT_EXISTS')
        self.assertEqual(output.read_text(encoding='utf-8'), '{"keep": true}\n')

    def test_malformed_cues_leave_no_output_file(self):
        cases = {
            'unknown_symbol': [{'start': 0.0, 'end': 0.2, 'viseme': 'zz'}],
            'unordered': [{'start': 0.4, 'end': 0.6, 'viseme': 'aa'},
                          {'start': 0.1, 'end': 0.3, 'viseme': 'PP'}],
            'overlapping': [{'start': 0.1, 'end': 0.5, 'viseme': 'aa'},
                            {'start': 0.4, 'end': 0.7, 'viseme': 'PP'}],
            'past_recording': [{'start': 0.5, 'end': 1.2, 'viseme': 'aa'}],
            'negative_start': [{'start': -0.1, 'end': 0.2, 'viseme': 'aa'}],
            'zero_length': [{'start': 0.2, 'end': 0.2, 'viseme': 'aa'}],
            'extra_key': [{'start': 0.0, 'end': 0.2, 'viseme': 'aa', 'extra': 1}],
            'bool_time': [{'start': False, 'end': 0.2, 'viseme': 'aa'}],
            'not_a_list': {'cues': []},
        }
        for name, content in cases.items():
            with self.subTest(case=name):
                cues_path = self.root / f'{name}.json'
                cues_path.write_text(json.dumps(content), encoding='utf-8')
                output = self.root / f'{name}-out.json'
                code, payload = self.run_cli('--run-dir', str(self.run_dir), '--audio', str(self.audio),
                                             '--cues', str(cues_path), '--output', str(output))
                self.assertEqual(code, 1)
                self.assertFalse(payload['ok'])
                self.assertFalse(output.exists())

    def test_oversized_and_nonfinite_cue_json_rejected_without_output(self):
        cues_path = self.root / 'bad-json.json'
        cues_path.write_text('[{"start": 0.0, "end": NaN, "viseme": "aa"}]', encoding='utf-8')
        output = self.root / 'bad-json-out.json'
        code, payload = self.run_cli('--run-dir', str(self.run_dir), '--audio', str(self.audio),
                                     '--cues', str(cues_path), '--output', str(output))
        self.assertEqual(code, 1)
        self.assertFalse(payload['ok'])
        self.assertFalse(output.exists())

        big_path = self.root / 'big.json'
        big_path.write_bytes(b'[' + b' ' * (1024 * 1024 + 1) + b']')
        big_out = self.root / 'big-out.json'
        code, payload = self.run_cli('--run-dir', str(self.run_dir), '--audio', str(self.audio),
                                     '--cues', str(big_path), '--output', str(big_out))
        self.assertEqual(code, 1)
        self.assertFalse(payload['ok'])
        self.assertFalse(big_out.exists())

    def test_shared_expression_conflict_check_applies_to_cues_cli(self):
        rig = load_rig(self.run_dir)
        rig.manifest['facial']['expressions']['viseme-PP'] = dict(
            schema_version=1, morphs={self.morph_for['viseme_pp']: 1.0}, bones={}, incompatible=['jaw-open'])
        save_rig(rig, operation='mark-conflict')
        cues_path = self.root / 'conflict-cues.json'
        cues_path.write_text(json.dumps([
            {'start': 0.0, 'end': 0.25, 'viseme': 'PP'},
            {'start': 0.25, 'end': 0.6, 'viseme': 'aa'},
        ]), encoding='utf-8')
        output = self.root / 'conflict-cues-out.json'
        code, payload = self.run_cli('--run-dir', str(self.run_dir), '--audio', str(self.audio),
                                     '--cues', str(cues_path), '--fps', '25', '--output', str(output))
        self.assertEqual(code, 1)
        self.assertEqual(payload['error']['code'], 'RIG_EXPRESSION_CONFLICT')
        self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
