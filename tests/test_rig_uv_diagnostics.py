"""UV measurements and the native model command."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Mesh, Geometry
from rig_gltf import export_geometry
from uv_diagnostics import inspect_uvs

ROOT = Path(__file__).resolve().parents[1]


def square():
    return Mesh('quad', np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]),
                np.array([[0, 1, 2], [0, 2, 3]]), attributes={'TEXCOORD_0': np.array([[0., 0], [1, 0], [1, 1], [0, 1]])})


class UVTests(unittest.TestCase):
    def test_square_and_non_square(self):
        report = inspect_uvs(square())
        self.assertEqual(report['islands'][0]['bounds'], [[0., 0.], [1., 1.]])
        self.assertEqual(report['texel_density_px_per_m'], {'min': 1024., 'median': 1024., 'max': 1024.})
        self.assertEqual(report['area_stretch']['median'], 1.)
        self.assertEqual(report['overlapping_triangle_pairs'], 0)
        self.assertEqual(report['flipped_triangles'], 0)
        self.assertEqual(inspect_uvs(square(), (2048, 512))['texel_density_px_per_m']['median'], 1024.)

    def test_islands_flips_overlaps_and_bounds(self):
        mesh = square()
        mesh.positions = np.vstack([mesh.positions, mesh.positions + [2, 0, 0]])
        mesh.attributes['TEXCOORD_0'] = np.vstack([mesh.attributes['TEXCOORD_0'], [[1.2, 0], [1.5, 0], [1.5, 1], [1.2, 1]]])
        mesh.triangles = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 6, 7]])
        r = inspect_uvs(mesh)
        self.assertEqual(len(r['islands']), 2)
        self.assertEqual(r['out_of_range_ratio'], .5)
        self.assertEqual(r['flipped_triangles'], 1)
        self.assertEqual(r['overlapping_triangle_pairs'], 0)
        mesh.attributes['TEXCOORD_0'][4:] = mesh.attributes['TEXCOORD_0'][:4]
        r = inspect_uvs(mesh)
        self.assertEqual(r['overlapping_triangle_pairs'], 2)

    def test_degenerate_and_missing(self):
        mesh = square()
        mesh.attributes['TEXCOORD_0'][2] = mesh.attributes['TEXCOORD_0'][1]
        self.assertEqual(inspect_uvs(mesh)['degenerate_uv_triangles'], 1)
        mesh.attributes.clear()
        r = inspect_uvs(mesh)
        self.assertEqual(r['status'], 'missing-uvs')
        self.assertIn('TEXCOORD_0', r['message'])
        json.dumps(r, allow_nan=False)

    def test_wide_triangles_count_once(self):
        mesh = square()
        mesh.triangles = np.tile(np.array([[0, 1, 2]]), (100, 1))
        self.assertEqual(inspect_uvs(mesh)['overlapping_triangle_pairs'], 4950)

    def test_cli_glb(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'square.glb'
            export_geometry(Geometry([square()], materials=[{}]), path)
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/model3d.py'), 'check-uvs', '--file', str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report['meshes'][0]['texel_density_px_per_m']['median'], 1024.)
            self.assertEqual(report['meshes'][0]['overlapping_triangle_pairs'], 0)
            failure = subprocess.run([sys.executable, str(ROOT / 'scripts/model3d.py'), 'check-uvs', '--file', str(path) + '.missing'], capture_output=True, text=True)
            self.assertEqual(failure.returncode, 2)
            self.assertFalse(json.loads(failure.stderr)['ok'])

if __name__ == '__main__':
    unittest.main()
