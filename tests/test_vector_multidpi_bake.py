"""Rest-pose multi-resolution rendering and rejection behavior."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rig_errors import RigError
from vector_multidpi_bake import bake_multidpi
from vector_svg import parse_svg, rasterize


def vertex(x, y, incoming=None, outgoing=None):
    point = [x, y]
    return dict(point=point, handle_in=incoming or point, handle_out=outgoing or point, mode='corner')


def fixture():
    rig = json.loads((ROOT / 'examples/vector-rig2d/mascot.rig.json').read_text())
    rig['view_box'] = [10, 20, 24, 24]
    rig['bones'] = [dict(id='child', parent='root', svg_id=None, matrix=[1, 0, 0, 1, 2, 3], pivot=[0, 0], pivot_source='authored'),
                    dict(id='root', parent=None, svg_id=None, matrix=[1, 0, 0, 1, 10, 20], pivot=[0, 0], pivot_source='authored')]
    rig['paths'] = [dict(id='shape', bone='child', svg_id=None,
                         outline=[dict(closed=True, vertices=[vertex(1, 1, outgoing=[4, 0]), vertex(19, 2, incoming=[16, 1]), vertex(3, 19)]),
                                  dict(closed=True, vertices=[vertex(4, 4), vertex(11, 4), vertex(4, 11)])],
                         fill=dict(color='#dd3300', opacity=1, rule='evenodd'),
                         stroke=dict(color='#000000', opacity=1, width=.5, width_mode='transform', cap='round', join='round', miter_limit=4))]
    rig['shape_keys'] = []
    return rig


class BakeCliTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.rig = self.root / 'rig.json'
        self.rig.write_text(json.dumps(fixture()))
        self.out = self.root / 'sheets'
        self.out.mkdir()

    def bake(self, scales, status=0):
        result = subprocess.run([sys.executable, ROOT / 'scripts/vector_rig2d.py', 'bake-multidpi',
                                 '--rig', self.rig, '--scales', scales, '--destination', self.out],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, status, result.stderr)
        self.assertEqual(result.stdout if status else result.stderr, '')
        self.assertNotIn(str(self.root), result.stderr)
        report = json.loads(result.stderr if status else result.stdout)
        self.assertEqual(report['ok'], status == 0)
        return report['error'] if status else report['manifest']

    def test_aligned_edges_sharper_than_bilinear(self):
        rig = fixture()
        # The child's translation puts the rectangle at (6, 5) in the 1x cell.
        corners = [vertex(4, 2), vertex(16, 2), vertex(16, 17), vertex(4, 17)]
        rig['paths'][0].update(stroke=None, outline=[dict(closed=True, vertices=corners)])
        self.rig.write_text(json.dumps(rig))
        manifest = self.bake('1,2,4')
        self.assertEqual(manifest, json.loads((self.out / 'multidpi-manifest.json').read_text()))
        for s in (1, 2, 4):
            entry = manifest['sheets'][str(s)]
            self.assertEqual(entry['cell'], dict(x=0, y=0, width=24*s, height=24*s))
            with Image.open(self.out / entry['file']) as sheet:
                self.assertEqual((sheet.mode, sheet.size), ('RGBA', (24*s, 24*s)))
                self.assertTrue(all(r == g == b == 0 for r, g, b, a in sheet.get_flattened_data() if a == 0))
                alpha = sheet.getchannel('A')
                self.assertEqual(alpha.point(lambda a: 255 if a >= 128 else 0).getbbox(), (6*s, 5*s, 18*s, 20*s))
                if s == 1:
                    base = alpha
                else:
                    # Compare the adjacent pixels straddling the known left edge.
                    def contrast(image):
                        return image.getpixel((6*s, 10*s)) - image.getpixel((6*s-1, 10*s))

                    self.assertGreater(contrast(alpha), contrast(base.resize(sheet.size, Image.Resampling.BILINEAR)))

    def test_selects_only_requested_tiers_in_existing_directory(self):
        other = self.out / 'sheet@1x.png'
        other.write_bytes(b'keep')
        self.assertEqual(set(self.bake('2')['sheets']), {'2'})
        self.assertEqual({p.name for p in self.out.iterdir()}, {'sheet@1x.png', 'sheet@2x.png', 'multidpi-manifest.json'})
        self.assertEqual(other.read_bytes(), b'keep')
        self.assertIn('exist', self.bake('4', 2)['message'])
        self.assertFalse((self.out / 'sheet@4x.png').exists())

    def test_negative_first_scale_reports_argument_error(self):
        error = self.bake('-1,2', 2)
        self.assertEqual(error['code'], 'VECTOR_RIG2D_ARGUMENT')
        self.assertIn('--scales', error['message'])
        self.assertNotIn('-1,2', str(error))
        self.assertEqual(list(self.out.iterdir()), [])

    def test_invalid_scales_rig_and_destination_publish_nothing(self):
        for scales in ('1,', '1.5', '1,1', '0', '17'):
            with self.subTest(scales=scales):
                self.assertIn('scale', self.bake(scales, 2)['message'].lower())
        self.rig.write_text('{"private":0,"private":1}')
        error = self.bake('1', 2)
        self.assertEqual(error['code'], 'RIG_JSON_DUPLICATE')
        self.assertNotIn('private', str(error))
        self.rig.unlink()
        self.assertIn('--rig', self.bake('1', 2)['message'])
        self.out.rmdir()
        self.rig.write_text(json.dumps(fixture()))
        self.assertIn('exist', self.bake('1', 2)['message'])
        self.assertFalse(self.out.exists())


class BakeTests(unittest.TestCase):
    def test_independent_renders_alignment_hole_and_transparent_rgb(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = bake_multidpi(fixture(), [1, 2, 4], folder)
            self.assertEqual(json.loads((Path(folder) / 'multidpi-manifest.json').read_text()), manifest)
            images = [Image.open(Path(folder) / f'sheet@{s}x.png').convert('RGBA') for s in (1, 2, 4)]
            for s, image in zip((1, 2, 4), images):
                self.assertEqual(image.size, (24*s, 24*s))
                self.assertEqual(manifest['sheets'][str(s)]['cell'], dict(x=0, y=0, width=24*s, height=24*s))
                self.assertEqual(image.getpixel((7*s, 8*s))[3], 0)
                self.assertTrue(all(pixel[:3] == (0, 0, 0) for pixel in image.getdata() if pixel[3] == 0))
            for s, image in zip((2, 4), images[1:]):
                scaled = images[0].resize(image.size, Image.Resampling.BILINEAR)
                # The directly rendered diagonal has more fully covered and empty edge pixels.
                alpha = list(image.getchannel('A').getdata())
                blur = list(scaled.getchannel('A').getdata())
                self.assertGreater(sum(abs(a-127.5) for a in alpha), sum(abs(a-127.5) for a in blur))
                for actual, base in zip(image.getbbox(), images[0].getbbox()):
                    self.assertLessEqual(abs(actual / s - base), 1)

    def test_matches_svg_for_parent_matrices_cubic_and_paint_order(self):
        rig = fixture()
        front = dict(rig['paths'][0], id='front', stroke=None,
                     fill=dict(color='#0022ff', opacity=.5, rule='evenodd'))
        rig['paths'].append(front)
        source = b'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="10 20 24 24" width="24" height="24">
          <g transform="translate(10 20)"><g transform="translate(2 3)">
          <path d="M1 1 C4 0 16 1 19 2 L3 19 Z M4 4 L11 4 L4 11 Z"
                fill="#dd3300" fill-rule="evenodd" stroke="#000000" stroke-width=".5"
                stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M1 1 C4 0 16 1 19 2 L3 19 Z M4 4 L11 4 L4 11 Z"
                fill="#0022ff" fill-opacity=".5" fill-rule="evenodd"/>
          </g></g></svg>'''
        with tempfile.TemporaryDirectory() as folder:
            bake_multidpi(rig, [2], folder)
            with Image.open(Path(folder) / 'sheet@2x.png') as actual:
                self.assertEqual(actual.tobytes(), rasterize(parse_svg(source), width=48, height=48).tobytes())

    def test_rejects_unsupported_and_checks_all_budgets_before_rendering(self):
        with tempfile.TemporaryDirectory() as folder:
            for mode in ('fixed', 'uniform'):
                rig = fixture(); rig['paths'][0]['stroke']['width_mode'] = mode
                with self.subTest(mode=mode), self.assertRaises(RigError):
                    bake_multidpi(rig, [1], folder)
            rig = fixture(); rig['omitted_features'] = [dict(feature='gradient', svg_id=None)]
            with self.assertRaises(RigError):
                bake_multidpi(rig, [1], folder)
            with patch('vector_multidpi_bake.rasterize', side_effect=AssertionError('rendered')), \
                    patch('vector_multidpi_bake.MAX_TOTAL_PIXELS', 1000), self.assertRaises(RigError):
                bake_multidpi(fixture(), [1, 2, 4], folder)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_invalid_scales(self):
        with tempfile.TemporaryDirectory() as folder:
            for scales in ([], [1, 1], [True], [1.5], [17]):
                with self.subTest(scales=scales), self.assertRaises(RigError):
                    bake_multidpi(fixture(), scales, folder)

    def test_render_failure_preserves_other_writers_file(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'sheet@1x.png'
            calls = 0

            def render(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    target.unlink(missing_ok=True)
                    target.write_bytes(b'replacement')
                    raise RuntimeError('render failed')
                return rasterize(*args, **kwargs)

            with patch('vector_multidpi_bake.rasterize', side_effect=render), self.assertRaises(RuntimeError):
                bake_multidpi(fixture(), [1, 4], folder)
            self.assertEqual(target.read_bytes(), b'replacement')
            self.assertEqual(list(Path(folder).iterdir()), [target])

    def test_publication_collision_preserves_replacement_and_existing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / 'sheet@1x.png'
            second = Path(folder) / 'sheet@4x.png'
            link = os.link

            def publish(source, target):
                if Path(target) == second:
                    first.unlink()
                    first.write_bytes(b'replacement')
                    second.write_bytes(b'other writer')
                link(source, target)

            with patch('vector_multidpi_bake.os.link', side_effect=publish), self.assertRaises(FileExistsError):
                bake_multidpi(fixture(), [1, 4], folder)
            self.assertEqual(first.read_bytes(), b'replacement')
            self.assertEqual(second.read_bytes(), b'other writer')
            self.assertEqual(set(Path(folder).iterdir()), {first, second})


if __name__ == '__main__':
    unittest.main()
