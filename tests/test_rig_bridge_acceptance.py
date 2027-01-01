"""Offline forward-path acceptance evidence for the 2D/3D atlas bridge."""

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
from bridge_2d3d_atlas import assemble_atlas
from bridge_2d3d_pixelart import process_frame
from profile_spec import load_profile


class ForwardBridgeAcceptance(unittest.TestCase):
    def setUp(self):
        self.profile = load_profile(ROOT / 'profiles/codex-v1.json')
        self.clips = {state['id']: 'fixture-' + state['id'] for state in self.profile['states']}
        self.request = {
            'schema_version': 1, 'kind': 'bridge-3d-to-2d-spec',
            'source': {'kind': 'RigAsset', 'sha256': 'c' * 64, 'derived_from_3d': True},
            'profile_sha256': hash_object(self.profile), 'clips': self.clips,
            'camera': {'azimuth_degrees': 45, 'elevation_degrees': 15},
            'margin': 0.1, 'supersample': 2, 'resampling': 'lanczos',
        }
        self.receipt = {
            'schema_version': 1, 'kind': 'bridge-sprite-sheet-receipt',
            'request_sha256': hash_object(self.request),
            'source': copy.deepcopy(self.request['source']),
            'view_matrix': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            'viewport': [0, 0, 192, 208], 'rows': [],
        }
        self.cells = {}
        self.sources = {}
        # Distinct supplied fixture cells exercise every profile row and frame.
        for row_index, state in enumerate(self.profile['states']):
            frames, elapsed = [], 0
            for index, duration in enumerate(state['durations']):
                source = Image.new('RGBA', (192, 208), (173, 91, 47, 0))
                draw = ImageDraw.Draw(source)
                left, top = 24 + index, 28 + row_index
                draw.rectangle((left, top, left + 27, top + 29), fill=(232, 24 + row_index, 51 + index, 255))
                # A second supplied color ensures quantization actually changes bytes.
                draw.rectangle((left + 8, top + 8, left + 16, top + 17), fill=(27, 195, 88 + row_index, 255))
                self.sources[(state['id'], index)] = source
                processed, settings = process_frame(
                    source, palette=['#e81833', '#1bc358', '#101820'],
                    alpha_threshold=128, outline_color='#101820', outline_connectivity=4,
                )
                self.assertEqual(settings['palette'], ['#e81833', '#1bc358', '#101820'])
                output = io.BytesIO()
                processed.save(output, format='PNG')
                data = output.getvalue()
                self.cells[(state['id'], index)] = data
                frames.append({'index': index, 'time_ms': elapsed, 'sha256': hashlib.sha256(data).hexdigest()})
                elapsed += duration
            self.receipt['rows'].append({'state': state['id'], 'clip': self.clips[state['id']], 'frames': frames})

    def test_complete_processed_forward_path_and_negative_byte_binding(self):
        atlas = assemble_atlas(self.request, self.receipt, self.profile, set(self.clips.values()), self.cells)
        layout = self.profile['layout']
        self.assertEqual(atlas.size, (layout['width'], layout['height']))

        # Independently decode each supplied processed cell and compare its placement.
        visible_palette = {(232, 24, 51), (27, 195, 88), (16, 24, 32)}
        cell_w, cell_h = layout['cell_width'], layout['cell_height']
        for row, state in enumerate(self.profile['states']):
            for col in range(layout['columns']):
                box = (col * cell_w, row * cell_h, (col + 1) * cell_w, (row + 1) * cell_h)
                actual = atlas.crop(box)
                if col >= state['frames']:
                    self.assertEqual(actual.getbbox(), None)
                    self.assertTrue(all(p == (0, 0, 0, 0) for p in actual.getdata()))
                    continue
                with Image.open(io.BytesIO(self.cells[(state['id'], col)])) as opened:
                    expected = opened.convert('RGBA')
                self.assertEqual(actual.tobytes(), expected.tobytes())
                colors = {pixel[:3] for pixel in actual.getdata() if pixel[3]}
                self.assertTrue(colors)
                self.assertLessEqual(colors, visible_palette)
                self.assertIn((16, 24, 32), colors)  # outline appears around silhouette
                self.assertTrue(all(pixel[:3] == (0, 0, 0) for pixel in actual.getdata() if pixel[3] == 0))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'spritesheet.webp'
            atlas.save(path, format='WEBP', lossless=True, exact=True)
            with Image.open(path) as decoded:
                self.assertEqual(decoded.format, 'WEBP')
                self.assertEqual(decoded.convert('RGBA').tobytes(), atlas.tobytes())
            result = subprocess.run(
                [sys.executable, str(ROOT / 'scripts/validate_atlas.py'), str(path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue(json.loads(result.stdout)['ok'])

        # The receipt is bound to processed PNG bytes, so raw source substitution is rejected.
        state = self.profile['states'][0]
        key = (state['id'], 0)
        raw = io.BytesIO()
        self.sources[key].save(raw, format='PNG')
        substituted = dict(self.cells)
        substituted[key] = raw.getvalue()
        with self.assertRaisesRegex(ValueError, 'cell digest differs'):
            assemble_atlas(self.request, self.receipt, self.profile, set(self.clips.values()), substituted)
