"""Check Godot SpriteFrames output without requiring an engine installation."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from test_export_game_2d import atlas, custom_profile, encoded, tree
from profile_spec import load_profile
from fixture_workflow import build_run


class GodotExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / 'source'
        self.source.mkdir()

    def run_cli(self, command, destination):
        source_option = '--source' if command == 'export-godot2d' else '--run-dir'
        return subprocess.run([sys.executable, str(ROOT / 'scripts/export_game_2d.py'), command,
                               source_option, str(self.source), '--destination', str(destination)],
                              capture_output=True, text=True, encoding='utf-8', timeout=120)

    def check_resource(self, profile, image_name):
        output = self.root / 'out'
        result = self.run_cli('export-godot2d', output)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        text = (output / 'spritesheet.spriteframes.tres').read_text(encoding='utf-8')
        self.assertTrue(text.startswith('[gd_resource type="SpriteFrames"'))
        self.assertIn('format=3]', text.splitlines()[0])
        self.assertIn('path="res://' + image_name + '"', text)
        self.assertEqual((output / image_name).read_bytes(), (self.source / image_name).read_bytes())
        receipt = json.loads((output / 'export-receipt.json').read_text())
        self.assertEqual(report['files'], receipt['files'])
        resources = re.findall(r'\[sub_resource type="AtlasTexture" id="([^"]+)"\]\natlas = ExtResource\("([^"]+)"\)\nregion = Rect2\((\d+), (\d+), (\d+), (\d+)\)', text)
        expected = [(row, column) for row, state in enumerate(profile['states']) for column in range(state['frames'])]
        self.assertEqual(len(resources), len(expected))
        self.assertEqual(len({r[0] for r in resources}), len(resources))
        for (ident, external, x, y, w, h), (row, col) in zip(resources, expected):
            self.assertEqual(external, 'atlas')
            self.assertEqual(tuple(map(int, (x, y, w, h))), (col * profile['layout']['cell_width'], row * profile['layout']['cell_height'], profile['layout']['cell_width'], profile['layout']['cell_height']))
        animations = re.findall(r'\{\n"frames": \[(.*?)\],\n"loop": (true|false),\n"name": &"([^"]+)",\n"speed": ([0-9.]+)\n\}', text, re.S)
        self.assertEqual(len(animations), len(profile['states']))
        offset = 0
        for state, (frames, looping, name, speed) in zip(profile['states'], animations):
            self.assertEqual(name, state['id'])
            mode = state.get('playback', {}).get('mode', 'loop')
            self.assertEqual(looping, 'false' if mode == 'once' else 'true')
            indices = [state.get('playback', {}).get('hold_frame', 0)] if mode == 'hold' else list(range(state['frames']))
            refs = re.findall(r'"duration": ([0-9.]+),\n"texture": SubResource\("([^"]+)"\)', frames)
            self.assertEqual(len(refs), len(indices))
            for (duration, ref), index in zip(refs, indices):
                self.assertEqual(ref, resources[offset + index][0])
                self.assertAlmostEqual(float(duration) / float(speed) * 1000, state['durations'][index], places=6)
            offset += state['frames']
        again = self.root / 'again'
        self.assertEqual(self.run_cli('export-godot2d', again).returncode, 0)
        self.assertEqual(tree(output), tree(again))
        before = tree(output)
        self.assertEqual(self.run_cli('export-godot2d', output).returncode, 2)
        self.assertEqual(tree(output), before)
        return report

    def test_irregular_profile_and_aseprite_unchanged(self):
        profile = custom_profile()
        (self.source / 'profile.json').write_text(json.dumps(profile), encoding='utf-8')
        (self.source / 'spritesheet.png').write_bytes(encoded(atlas(profile)))
        first = self.root / 'aseprite-before'
        self.assertEqual(self.run_cli('export-aseprite', first).returncode, 0)
        report = self.check_resource(profile, 'spritesheet.png')
        self.assertEqual(report['not_exported'], ['events', 'completion'])
        second = self.root / 'aseprite-after'
        self.assertEqual(self.run_cli('export-aseprite', second).returncode, 0)
        self.assertEqual(tree(first), tree(second))

    def test_fixed_pet(self):
        profile = load_profile()
        (self.source / 'pet.json').write_text(json.dumps({'spritesheetPath': 'spritesheet.webp'}))
        atlas(profile).save(self.source / 'spritesheet.webp', lossless=True, exact=True, method=0)
        self.check_resource(profile, 'spritesheet.webp')

    def test_validated_run_and_stale_rejection(self):
        self.source.rmdir()
        build_run(self.source)
        profile = load_profile(json.loads((self.source / 'profile.json').read_text()))
        atlas_path = self.source / 'final' / 'spritesheet.png'
        original = atlas_path.read_bytes()
        output = self.root / 'run-out'
        result = self.run_cli('export-godot2d', output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)['source_verified'])
        self.assertEqual((output / 'spritesheet.png').read_bytes(), original)
        self.assertEqual(json.loads(result.stdout)['frames'], sum(s['frames'] for s in profile['states']))
        atlas_path.write_bytes(original + b'changed')
        result = self.run_cli('export-godot2d', self.root / 'stale')
        self.assertEqual(result.returncode, 2)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'GAME2D_RUN')
        self.assertFalse((self.root / 'stale').exists())

    def test_godot_string_escaping(self):
        sys.path.insert(0, str(ROOT / 'scripts'))
        import export_game_2d
        self.assertEqual(export_game_2d._godot_string('a"b\\c\n'), '"a\\"b\\\\c\\n"')


if __name__ == '__main__':
    unittest.main()
