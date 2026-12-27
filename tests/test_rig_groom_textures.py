"""Offline hair-card PNG contract and numerical checks."""
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import groom_textures as groom


def pixels(data):
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return np.array(image)


class GroomTextureTests(unittest.TestCase):
    def test_strand_coverage_stays_connected_from_root_to_tip(self):
        for width, height, seed in ((32, 64, 0), (17, 96, 1), (3, 64, 0), (5, 64, 4), (5, 64, 142)):
            with self.subTest(width=width, height=height, seed=seed):
                alpha = pixels(groom.generate_textures(
                    width=width, height=height, seed=seed, strand_count=1)['alpha_opacity'])
                rows = np.flatnonzero(alpha.any(axis=1))
                self.assertGreater(len(rows), height // 2)
                np.testing.assert_array_equal(rows, np.arange(rows[-1] + 1))

    def test_strand_coverage_spans_the_height_of_a_short_card_texel(self):
        width = 2048
        alpha = pixels(groom.generate_textures(
            width=width, height=2, seed=0, strand_count=1)['alpha_opacity'])
        columns = np.flatnonzero(alpha[0])
        self.assertGreater(len(columns), width // 24)
        np.testing.assert_array_equal(columns, np.arange(columns[0], columns[-1] + 1))

    def test_flow_follows_strand_in_image_pixels(self):
        for width, height in ((1024, 64), (128, 512)):
            with self.subTest(width=width, height=height):
                maps = groom.generate_textures(width=width, height=height, seed=0, strand_count=1)
                alpha = pixels(maps['alpha_opacity'])
                flow = pixels(maps['flow_map'])
                column = int(alpha[0].argmax())
                self.assertGreater(alpha[0, column], 0)
                rng = np.random.default_rng(0)
                rng.uniform(.08, .92)  # center
                bend = rng.uniform(-.10, .10)
                wave = rng.uniform(-.025, .025)
                phase = rng.uniform(0, 2 * np.pi)
                slope = (bend + np.pi * wave * np.cos(phase)) * (width - 1) / (height - 1)
                expected = np.array([slope, 1]) / np.hypot(slope, 1)
                encoded = flow[0, column, :2].astype(float) / 127.5 - 1
                np.testing.assert_allclose(encoded, expected, atol=1 / 127.5)

    def test_cli_rejects_existing_outputs_and_symlinks(self):
        for kind in ('file', 'symlink', 'dangling symlink'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / 'maps'
                output.mkdir()
                target = Path(tmp) / 'source.png'
                target.write_bytes(b'original source')
                collision = output / 'normal_opengl.png'
                if kind == 'file':
                    collision.write_bytes(b'existing output')
                else:
                    try:
                        collision.symlink_to(target if kind == 'symlink' else Path(tmp) / 'missing.png')
                    except (OSError, NotImplementedError) as exc:
                        self.skipTest(f'symlinks unavailable: {exc}')
                result = subprocess.run(
                    [sys.executable, str(ROOT / 'scripts/groom_textures.py'), str(output),
                     '--width', '32', '--height', '64', '--seed', '5', '--strand-count', '12'],
                    capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(target.read_bytes(), b'original source')
                self.assertEqual(list(output.iterdir()), [collision])
                if kind == 'file':
                    self.assertEqual(collision.read_bytes(), b'existing output')
                else:
                    self.assertTrue(collision.is_symlink())
                    self.assertFalse((Path(tmp) / 'missing.png').exists())

    def test_cli_exclusive_creation_handles_collision_after_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            collision = output / 'alpha_opacity.png'
            collision.write_bytes(b'concurrent output')
            argv = ['groom_textures.py', str(output), '--width', '32', '--height', '64',
                    '--seed', '5', '--strand-count', '12']
            with mock.patch.object(sys, 'argv', argv), mock.patch.object(groom.os.path, 'lexists', return_value=False):
                with mock.patch('sys.stderr', new_callable=io.StringIO), self.assertRaises(SystemExit):
                    groom.main()
            self.assertEqual(collision.read_bytes(), b'concurrent output')

    def test_outer_column_preserves_interior_coverage(self):
        # At row 22 the entire strand lies in [0.875, 0.92], before the fade.
        alpha = pixels(groom.generate_textures(
            width=5, height=64, seed=4, strand_count=1)['alpha_opacity'])
        self.assertEqual(int(alpha[22, -1]), 14)
        for count, seed in ((1, 4), (100, 0)):
            maps = groom.generate_textures(width=3, height=2, seed=seed, strand_count=count)
            self.assertGreater(int(pixels(maps['alpha_opacity']).max()), 0)

    def test_empty_opacity_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'width'):
            groom.generate_textures(width=2, height=16, strand_count=100)

        # Simulate coverage below 8-bit precision even in the brightest texel.
        integral = groom._profile_integral
        with mock.patch.object(groom, '_profile_integral', side_effect=lambda d: integral(d) * .001):
            with self.assertRaisesRegex(ValueError, 'empty opacity'):
                groom.generate_textures(width=3, height=2, seed=4, strand_count=1)

    def test_cli_rejects_width_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "maps"
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/groom_textures.py"), str(output), "--width", "2"],
                capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("error:", result.stderr)
            self.assertFalse(output.exists())

    def test_cli_rejects_empty_opacity_without_writing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'maps'
            argv = ['groom_textures.py', str(output), '--width', '3', '--height', '2',
                    '--seed', '4', '--strand-count', '1']
            with mock.patch.object(groom, '_profile_integral', side_effect=np.zeros_like), \
                    mock.patch.object(sys, 'argv', argv), mock.patch('sys.stderr', new_callable=io.StringIO) as err:
                with self.assertRaises(SystemExit) as raised:
                    groom.main()
            self.assertNotEqual(raised.exception.code, 0)
            self.assertIn('empty opacity', err.getvalue())
            self.assertFalse(output.exists())

    def test_pngs_repeat_and_seed_changes_strands(self):
        a = groom.generate_textures(width=96, height=128, seed=42, strand_count=60)
        b = groom.generate_textures(width=96, height=128, seed=42, strand_count=60)
        c = groom.generate_textures(width=96, height=128, seed=43, strand_count=60)
        self.assertEqual(set(a), {'alpha_opacity', 'flow_map', 'root_tip_id', 'normal_opengl', 'albedo_gradient'})
        for name in a:
            self.assertEqual(hashlib.sha256(a[name]).digest(), hashlib.sha256(b[name]).digest())
            self.assertEqual(pixels(a[name]).shape[:2], (128, 96))
        self.assertNotEqual(a['alpha_opacity'], c['alpha_opacity'])

    def test_taper_and_density(self):
        sparse = pixels(groom.generate_textures(width=128, height=192, seed=2, strand_count=10)['alpha_opacity'])
        dense = pixels(groom.generate_textures(width=128, height=192, seed=2, strand_count=100)['alpha_opacity'])
        self.assertEqual(int(dense[:, 0].max()), 0)
        self.assertEqual(int(dense[:, -1].max()), 0)
        self.assertEqual(int(dense[-1, :].max()), 0)
        self.assertLess(float(dense[-5:].mean()), float(dense[-30:-20].mean()))
        self.assertGreater(np.count_nonzero(dense), np.count_nonzero(sparse))
        self.assertGreater(float(dense[0].mean()), 0)

    def test_data_maps_and_validation(self):
        maps = groom.generate_textures(width=64, height=128, seed=9, strand_count=45)
        root_tip = pixels(maps['root_tip_id'])
        self.assertEqual(int(root_tip[0, 0]), 0)
        self.assertEqual(int(root_tip[-1, 0]), 255)
        color = pixels(maps['albedo_gradient'])
        self.assertLess(float(color[0].mean()), float(color[-1].mean()))
        normals = pixels(maps['normal_opengl'])
        self.assertGreater(int(normals[:, :, 2].min()), 127)
        self.assertGreater(int(normals[:, :, 0].max()), int(normals[:, :, 0].min()))
        flow = pixels(maps['flow_map'])
        self.assertGreater(int(flow[:, :, 1].mean()), 200)
        for args in ({'width': 0}, {'height': 1}, {'strand_count': 0}, {'seed': -1}, {'strand_count': True}):
            with self.assertRaises(ValueError):
                groom.generate_textures(**args)

    def test_cli_writes_five_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, str(ROOT / 'scripts/groom_textures.py'), tmp,
                            '--width', '32', '--height', '64', '--seed', '5', '--strand-count', '12'], check=True)
            self.assertEqual({p.name for p in Path(tmp).iterdir()},
                             {name + '.png' for name in ('alpha_opacity', 'flow_map', 'root_tip_id', 'normal_opengl', 'albedo_gradient')})


if __name__ == '__main__':
    unittest.main()
