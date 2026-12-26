"""Offline hair-card PNG contract and numerical checks."""
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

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
