import copy
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from asset_contracts import hash_object
from profile_spec import load_profile
from bridge_2d3d_atlas import assemble_atlas


def png(size, color):
    image = Image.new('RGBA', size, (21, 31, 41, 0))
    ImageDraw.Draw(image).rectangle((20, 20, 50, 50), fill=color)
    output = io.BytesIO()
    image.save(output, format='PNG')
    return output.getvalue()


class BridgeAtlas(unittest.TestCase):
    def setUp(self):
        self.profile = load_profile(ROOT / 'profiles/codex-v1.json')
        self.clips = {s['id']: 'clip-' + s['id'] for s in self.profile['states']}
        self.request = {'schema_version': 1, 'kind': 'bridge-3d-to-2d-spec',
            'source': {'kind': 'RigAsset', 'sha256': 'a' * 64, 'derived_from_3d': True},
            'profile_sha256': hash_object(self.profile), 'clips': self.clips,
            'camera': {'azimuth_degrees': 45, 'elevation_degrees': 15},
            'margin': 0.1, 'supersample': 2, 'resampling': 'lanczos'}
        self.receipt = {'schema_version': 1, 'kind': 'bridge-sprite-sheet-receipt',
            'request_sha256': hash_object(self.request), 'source': copy.deepcopy(self.request['source']),
            'view_matrix': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            'viewport': [0, 0, 192, 208], 'rows': []}
        self.cells = {}
        for row_index, state in enumerate(self.profile['states']):
            frames, time = [], 0
            for index, duration in enumerate(state['durations']):
                data = png((192, 208), (row_index * 20 + 1, index * 20 + 1, 99, 255))
                self.cells[(state['id'], index)] = data
                frames.append({'index': index, 'time_ms': time, 'sha256': hashlib.sha256(data).hexdigest()})
                time += duration
            self.receipt['rows'].append({'state': state['id'], 'clip': self.clips[state['id']], 'frames': frames})

    def assemble(self):
        return assemble_atlas(self.request, self.receipt, self.profile, set(self.clips.values()), self.cells)

    def test_complete_atlas(self):
        atlas = self.assemble()
        self.assertEqual(atlas.size, (1536, 1872))
        for row, state in enumerate(self.profile['states']):
            for col in range(8):
                expected = (row * 20 + 1, col * 20 + 1, 99, 255) if col < state['frames'] else (0, 0, 0, 0)
                self.assertEqual(atlas.getpixel((col * 192 + 25, row * 208 + 25)), expected)
                self.assertEqual(atlas.getpixel((col * 192, row * 208)), (0, 0, 0, 0))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'atlas.png'
            atlas.save(path)
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/validate_atlas.py'), str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue(json.loads(result.stdout)['ok'])

    def test_missing_extra_and_altered(self):
        original = self.cells[('idle', 0)]
        for kind in ('missing', 'extra', 'altered'):
            with self.subTest(kind=kind):
                cells = self.cells.copy()
                if kind == 'missing': del cells[('idle', 0)]
                elif kind == 'extra': cells[('idle', 6)] = original
                else: cells[('idle', 0)] = original + b'altered'
                with self.assertRaises(ValueError):
                    assemble_atlas(self.request, self.receipt, self.profile, set(self.clips.values()), cells)

    def test_assembly_uses_verified_bytes_when_mapping_changes(self):
        replacement = png((192, 208), (250, 3, 4, 255))

        class ChangingCells(dict):
            def __init__(self, cells):
                super().__init__(cells)
                self.reads = 0

            def __getitem__(self, key):
                if key == ('idle', 0):
                    self.reads += 1
                    if self.reads > 1:
                        return replacement
                return super().__getitem__(key)

        self.cells = ChangingCells(self.cells)
        atlas = self.assemble()
        self.assertEqual(atlas.getpixel((25, 25)), (1, 1, 99, 255))
        self.assertEqual(self.cells.reads, 1)

    def test_dimensions_and_invalid_png(self):
        for data in (png((191, 208), (1, 2, 3, 255)), b'not a png'):
            with self.subTest(data=data[:12]):
                self.cells[('idle', 0)] = data
                self.receipt['rows'][0]['frames'][0]['sha256'] = hashlib.sha256(data).hexdigest()
                with self.assertRaises(ValueError): self.assemble()

    def test_receipt_and_inventory_are_validated(self):
        self.receipt['rows'][0]['frames'][1]['time_ms'] += 1
        with self.assertRaises(ValueError): self.assemble()
        self.receipt['rows'][0]['frames'][1]['time_ms'] -= 1
        with self.assertRaises(ValueError):
            assemble_atlas(self.request, self.receipt, self.profile, set(), self.cells)


if __name__ == '__main__':
    unittest.main()
