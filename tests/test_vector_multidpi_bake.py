"""Rest-pose and clip multi-resolution rendering and rejection behavior."""
import hashlib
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
from vector_clip2d_contracts import frame_ticks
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


def rotating_fixture():
    """Rig with a stroked child rotating around a fractional pivot."""
    rig = fixture()
    rig['view_box'] = [0, 0, 32, 32]
    rig['bones'] = [
        dict(id='root', parent=None, svg_id=None, matrix=[1, 0, 0, 1, 4, 4], pivot=[0, 0], pivot_source='authored'),
        dict(id='child', parent='root', svg_id=None, matrix=[1, 0, 0, 1, 2, 2], pivot=[10.5, 10.25], pivot_source='authored'),
    ]
    corners = [vertex(6, 8), vertex(20, 8), vertex(20, 13), vertex(6, 13)]
    rig['paths'] = [dict(id='arm', bone='child', svg_id=None,
                         outline=[dict(closed=True, vertices=corners)],
                         fill=dict(color='#2255cc', opacity=1, rule='nonzero'),
                         stroke=dict(color='#111111', opacity=1, width=1.25, width_mode='transform',
                                     cap='round', join='round', miter_limit=4))]
    rig['shape_keys'] = []
    return rig


def clip_fixture(rig_id='mascot', tracks=None, duration=30):
    if tracks is None:
        tracks = [dict(target='child', property='rotation', keyframes=[
            dict(frame=0, value=0, easing='linear', handle_out=None, handle_in=None),
            dict(frame=duration, value=90, easing=None, handle_out=None, handle_in=None),
        ])]
    return dict(schema_version=1, kind='vector-puppet-clip', id='spin', version='1.0.0',
                rig=rig_id, fps=dict(numerator=30, denominator=1), duration_frames=duration, tracks=tracks)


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


class ClipBakeTests(unittest.TestCase):
    def test_rotating_stroked_child_fractional_pivot_edges_alignment_and_packing(self):
        rig = rotating_fixture()
        clip = clip_fixture(rig_id=rig['id'])
        frames = [0, 15, 30]
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as reordered_folder:
            manifest = bake_multidpi(rig, [1, 2, 4], folder, clip=clip, frames=frames)
            reordered = bake_multidpi(rig, [1, 2, 4], reordered_folder, clip=clip, frames=[30, 0, 15])
            self.assertEqual(manifest, reordered)
            self.assertEqual(manifest['version'], 1)
            self.assertEqual(manifest['rig_id'], rig['id'])
            self.assertEqual(manifest['clip_id'], clip['id'])
            self.assertEqual(manifest['fps'], clip['fps'])
            self.assertEqual(manifest['grid'], dict(columns=2, rows=2))
            self.assertEqual(manifest['frame_size'], dict(width=32, height=32))
            self.assertEqual(len(manifest['sources']['rig']['sha256']), 64)
            self.assertEqual(len(manifest['sources']['clip']['sha256']), 64)
            self.assertEqual(json.loads((Path(folder) / 'multidpi-manifest.json').read_text()), manifest)

            base_sheet = Image.open(Path(folder) / 'sheet@1x.png').convert('RGBA')
            base_entries = manifest['sheets']['1']['frames']
            self.assertEqual([entry['frame'] for entry in base_entries], [0, 15, 30])
            self.assertEqual([entry['tick'] for entry in base_entries], [frame_ticks(f) for f in (0, 15, 30)])
            self.assertEqual([entry['index'] for entry in base_entries], [0, 1, 2])
            for s in (1, 2, 4):
                entry = manifest['sheets'][str(s)]
                self.assertEqual((entry['width'], entry['height']), (64 * s, 64 * s))
                with Image.open(Path(folder) / entry['file']) as sheet:
                    sheet = sheet.convert('RGBA')
                    self.assertEqual(sheet.size, (64 * s, 64 * s))
                    self.assertTrue(all(pixel[:3] == (0, 0, 0) for pixel in sheet.get_flattened_data() if pixel[3] == 0))
                    with Image.open(Path(reordered_folder) / entry['file']) as other:
                        self.assertEqual(sheet.tobytes(), other.convert('RGBA').tobytes())
                    for idx, (frame_entry, base_entry) in enumerate(zip(entry['frames'], base_entries)):
                        col, row = idx % 2, idx // 2
                        expected_cell = dict(x=col * 32 * s, y=row * 32 * s, width=32 * s, height=32 * s)
                        self.assertEqual(frame_entry['cell'], expected_cell)
                        box = (expected_cell['x'], expected_cell['y'],
                               expected_cell['x'] + expected_cell['width'],
                               expected_cell['y'] + expected_cell['height'])
                        base_box = (base_entry['cell']['x'], base_entry['cell']['y'],
                                    base_entry['cell']['x'] + base_entry['cell']['width'],
                                    base_entry['cell']['y'] + base_entry['cell']['height'])
                        cell_img = sheet.crop(box)
                        base_cell = base_sheet.crop(base_box)
                        for actual, ref in zip(cell_img.getbbox(), base_cell.getbbox()):
                            self.assertLessEqual(abs(actual / s - ref), 1)
                        if s > 1:
                            scaled = base_cell.resize(cell_img.size, Image.Resampling.BILINEAR)
                            alpha = list(cell_img.getchannel('A').get_flattened_data())
                            blur = list(scaled.getchannel('A').get_flattened_data())
                            self.assertGreater(sum(abs(a - 127.5) for a in alpha),
                                               sum(abs(a - 127.5) for a in blur))
            # Verify the child rotated between frame 0 and frame 30.
            c0 = base_sheet.crop((0, 0, 32, 32))
            c2 = base_sheet.crop((0, 32, 32, 64))
            self.assertNotEqual(c0.tobytes(), c2.tobytes())
            # Empty bottom-right grid slot is completely transparent zero-RGB.
            empty = base_sheet.crop((32, 32, 64, 64))
            self.assertIsNone(empty.getbbox())
            self.assertTrue(all(pixel == (0, 0, 0, 0) for pixel in empty.get_flattened_data()))

    def test_rejects_unsupported_tracks_and_mismatched_rig_before_rendering(self):
        rig = rotating_fixture()
        with tempfile.TemporaryDirectory() as folder:
            for prop, value in (('opacity', 0.5), ('weight', 0.5)):
                tracks = [dict(target='child' if prop == 'opacity' else 'smile', property=prop,
                               keyframes=[dict(frame=0, value=value, easing=None, handle_out=None, handle_in=None)])]
                if prop == 'weight':
                    rig_with_key = json.loads(json.dumps(rig))
                    rig_with_key['shape_keys'] = [dict(id='smile', targets=[dict(path='arm', outline=rig['paths'][0]['outline'])])]
                else:
                    rig_with_key = rig
                clip = clip_fixture(rig_id=rig_with_key['id'], tracks=tracks)
                with self.subTest(prop=prop), \
                        patch('vector_multidpi_bake.rasterize', side_effect=AssertionError('rendered')), \
                        self.assertRaises(RigError):
                    bake_multidpi(rig_with_key, [1], folder, clip=clip, frames=[0])
            mismatch = clip_fixture(rig_id='other-rig')
            with patch('vector_multidpi_bake.rasterize', side_effect=AssertionError('rendered')), \
                    self.assertRaises(RigError):
                bake_multidpi(rig, [1], folder, clip=mismatch, frames=[0])
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_rejects_invalid_and_oversize_frame_requests_before_rendering(self):
        rig = rotating_fixture()
        clip = clip_fixture(rig_id=rig['id'], duration=10)
        with tempfile.TemporaryDirectory() as folder:
            for bad_frames in ([], [-1], [11], [float('nan')], [float('inf')], [True], [0, 0]):
                with self.subTest(frames=bad_frames), \
                        patch('vector_multidpi_bake.rasterize', side_effect=AssertionError('rendered')), \
                        self.assertRaises(RigError):
                    bake_multidpi(rig, [1], folder, clip=clip, frames=bad_frames)
            with patch('vector_multidpi_bake.rasterize', side_effect=AssertionError('rendered')), \
                    self.assertRaises(RigError):
                bake_multidpi(rig, [1], folder, clip=None, frames=[0])
            with patch('vector_multidpi_bake.rasterize', side_effect=AssertionError('rendered')), \
                    self.assertRaises(RigError):
                bake_multidpi(rig, [1], folder, clip=clip, frames=None)
            # Aggregate sheet pixel budget exceeded across frames and tiers.
            with patch('vector_multidpi_bake.rasterize', side_effect=AssertionError('rendered')), \
                    patch('vector_multidpi_bake.MAX_TOTAL_PIXELS', 4096), \
                    self.assertRaises(RigError):
                bake_multidpi(rig, [1, 2], folder, clip=clip, frames=[0, 5, 10])
            # Frame count limit exceeded.
            with patch('vector_multidpi_bake.rasterize', side_effect=AssertionError('rendered')), \
                    patch('vector_multidpi_bake.LIMITS', dict(bones=1024, paths=4096, subpaths=1024,
                                                              vertices=50_000, shape_keys=256,
                                                              coordinate=1e6, frames=2, scales=8,
                                                              scale=16, pixels_per_side=16384,
                                                              pixels=2**26, file_bytes=256 * 1024**2)), \
                    self.assertRaises(RigError):
                bake_multidpi(rig, [1], folder, clip=clip, frames=[0, 5, 10])
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_clip_render_failure_and_collision_preserve_files(self):
        rig = rotating_fixture()
        clip = clip_fixture(rig_id=rig['id'])
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / 'sheet@1x.png'
            calls = 0

            def render(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 3:
                    target.unlink(missing_ok=True)
                    target.write_bytes(b'replacement')
                    raise RuntimeError('render failed')
                return rasterize(*args, **kwargs)

            with patch('vector_multidpi_bake.rasterize', side_effect=render), self.assertRaises(RuntimeError):
                bake_multidpi(rig, [1, 2], folder, clip=clip, frames=[0, 15])
            self.assertEqual(target.read_bytes(), b'replacement')
            self.assertEqual(list(Path(folder).iterdir()), [target])

        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / 'sheet@1x.png'
            second = Path(folder) / 'sheet@2x.png'
            link = os.link

            def publish(source, target):
                if Path(target) == second:
                    first.unlink()
                    first.write_bytes(b'replacement')
                    second.write_bytes(b'other writer')
                link(source, target)

            with patch('vector_multidpi_bake.os.link', side_effect=publish), self.assertRaises(FileExistsError):
                bake_multidpi(rig, [1, 2], folder, clip=clip, frames=[0, 15])
            self.assertEqual(first.read_bytes(), b'replacement')
            self.assertEqual(second.read_bytes(), b'other writer')
            self.assertEqual(set(Path(folder).iterdir()), {first, second})


class ClipBakeCliTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.rig = self.root / 'rig.json'
        self.clip = self.root / 'clip.json'
        self.rig.write_text(json.dumps(rotating_fixture()), encoding='utf-8')
        self.clip.write_text(json.dumps(clip_fixture()), encoding='utf-8')
        self.out = self.root / 'sheets'
        self.out.mkdir()

    def run_bake(self, extra_args, scales='1,2,4', status=0):
        cmd = [sys.executable, ROOT / 'scripts/vector_rig2d.py', 'bake-multidpi',
               '--rig', self.rig, '--scales', scales, '--destination', self.out, *extra_args]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, status, result.stderr)
        self.assertEqual(result.stdout if status else result.stderr, '')
        self.assertNotIn(str(self.root), result.stderr)
        report = json.loads(result.stderr if status else result.stdout)
        self.assertEqual(report['ok'], status == 0)
        return report['error'] if status else report['manifest']

    def test_cli_bakes_clip_with_source_hashes_and_preserves_existing(self):
        manifest = self.run_bake(['--clip', self.clip, '--frames', '0,15,30'])
        self.assertEqual(manifest, json.loads((self.out / 'multidpi-manifest.json').read_text()))
        self.assertEqual(manifest['sources']['rig']['sha256'], hashlib.sha256(self.rig.read_bytes()).hexdigest())
        self.assertEqual(manifest['sources']['clip']['sha256'], hashlib.sha256(self.clip.read_bytes()).hexdigest())
        for s in (1, 2, 4):
            self.assertTrue((self.out / manifest['sheets'][str(s)]['file']).is_file())
        existing = (self.out / 'sheet@1x.png').read_bytes()
        self.assertIn('exist', self.run_bake(['--clip', self.clip, '--frames', '0,15'], status=2)['message'])
        self.assertEqual((self.out / 'sheet@1x.png').read_bytes(), existing)

    def test_cli_rejects_bad_clip_and_frame_arguments(self):
        self.assertEqual(self.run_bake(['--frames', '0,1'], status=2)['code'], 'VECTOR_RIG2D_ARGUMENT')
        self.assertEqual(self.run_bake(['--clip', self.clip], status=2)['code'], 'VECTOR_RIG2D_ARGUMENT')
        for bad in ('-1,0', '1,', 'nan', 'inf', 'abc'):
            with self.subTest(frames=bad):
                err = self.run_bake(['--clip', self.clip, '--frames', bad], status=2)
                self.assertEqual(err['code'], 'VECTOR_RIG2D_ARGUMENT')
                self.assertIn('--frames', err['message'])
                self.assertNotIn(bad, str(err))
        self.clip.write_text('{"secret":0,"secret":1}', encoding='utf-8')
        err = self.run_bake(['--clip', self.clip, '--frames', '0'], status=2)
        self.assertEqual(err['code'], 'RIG_JSON_DUPLICATE')
        self.assertNotIn('secret', str(err))
        self.clip.unlink()
        err = self.run_bake(['--clip', self.clip, '--frames', '0'], status=2)
        self.assertIn('--clip', err['message'])
        self.assertEqual(list(self.out.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
