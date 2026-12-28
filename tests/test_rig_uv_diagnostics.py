"""UV measurements and the native model command."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from rig_models import Mesh, Geometry
from rig_gltf import export_geometry
from uv_diagnostics import inspect_uvs

ROOT = Path(__file__).resolve().parents[1]


def square():
    return Mesh('quad', np.array([[0., 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]),
                np.array([[0, 1, 2], [0, 2, 3]]), attributes={'TEXCOORD_0': np.array([[0., 0], [1, 0], [1, 1], [0, 1]])})


class UVTests(unittest.TestCase):
    def test_cancellation_and_tiny_areas_in_cyclic_orders(self):
        unit = np.array([[0., 0.], [1., 0.], [0., 1.]])
        for small in (7.3e-16, 1e-17, 1e-200):
            thin = np.array([[1., 1.], [0., 0.], [0., small]])
            for axis in range(3):
                thin_3d = np.zeros((3, 3))
                thin_3d[:, [i for i in range(3) if i != axis]] = thin
                unit_3d = np.column_stack((unit, np.zeros(3)))
                for offset in range(3):
                    for uvs, positions, expected in ((thin, unit_3d, small),
                                                      (unit, thin_3d, 1 / small),
                                                      (thin, thin_3d, 1.)):
                        with self.subTest(small=small, axis=axis, offset=offset, expected=expected):
                            mesh = Mesh('thin', positions, np.array([[offset, (offset+1)%3, (offset+2)%3]]),
                                        attributes={'TEXCOORD_0': uvs})
                            report = inspect_uvs(mesh)
                            self.assertEqual(report['degenerate_uv_triangles'], 0)
                            self.assertEqual(report['degenerate_3d_triangles'], 0)
                            self.assertEqual(report['flipped_triangles'], int(uvs is thin))
                            self.assertAlmostEqual(report['area_stretch']['median'] / expected, 1.)
                            self.assertAlmostEqual(report['texel_density_px_per_m']['median'] / (1024 * expected**.5), 1.)

    def test_areas_below_float_range(self):
        uv = np.array([[0., 0.], [1e-200, 0.], [0., 1e-200]])
        mesh = Mesh('tiny', np.column_stack((uv, np.zeros(3))), np.array([[0, 1, 2]]),
                    attributes={'TEXCOORD_0': uv})
        report = inspect_uvs(mesh)
        self.assertEqual(report['degenerate_uv_triangles'], 0)
        self.assertEqual(report['degenerate_3d_triangles'], 0)
        self.assertEqual(report['area_stretch']['median'], 1.)
        self.assertEqual(report['texel_density_px_per_m']['median'], 1024.)

    def test_unrepresentable_stretch(self):
        unit = np.array([[0., 0.], [1., 0.], [0., 1.]])
        tiny = unit * 1e-200
        for uv, surface in ((tiny, unit), (unit, tiny)):
            with self.subTest(underflow=uv is tiny):
                mesh = Mesh('extreme', np.column_stack((surface, np.zeros(3))),
                            np.array([[0, 1, 2]]), attributes={'TEXCOORD_0': uv})
                with self.assertRaises(RigError) as error:
                    inspect_uvs(mesh)
                self.assertEqual(error.exception.report['code'], 'UV_INVALID')

    def test_density_preserves_subnormal_stretch_precision(self):
        mesh = square()
        mesh.attributes['TEXCOORD_0'] *= 2e-162
        report = inspect_uvs(mesh, (512, 2048))
        self.assertGreater(report['area_stretch']['median'], 0.)
        self.assertAlmostEqual(report['texel_density_px_per_m']['median'] / (1024 * 2e-162), 1.)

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

    def test_shared_edge_and_tiny_overlap_in_both_paths(self):
        for wide in (False, True):
            for reverse in (False, True):
                for overlaps in (False, True):
                    with self.subTest(wide=wide, reverse=reverse, overlaps=overlaps):
                        mesh = square()
                        mesh.attributes['TEXCOORD_0'] = np.array([
                            [0., 0.], [.8, 0.], [.2, .25],
                            [.8, 1e-14] if overlaps else [0., 1.]])
                        faces = [[0, 1, 2], [0, 2, 3]]
                        if reverse:
                            faces.reverse()
                        if wide:
                            faces.extend([[0, 0, 0]] * 4096)
                        mesh.triangles = np.array(faces)
                        self.assertEqual(inspect_uvs(mesh)['overlapping_triangle_pairs'], int(overlaps))

    def test_translated_integer_triangles(self):
        for dtype, offset in ((np.int64, 2**53), (np.uint64, 2**63)):
            for translate_uv in (False, True):
                with self.subTest(dtype=dtype, translate_uv=translate_uv):
                    x, u = (0, offset) if translate_uv else (offset, 0)
                    positions = np.array([[x, 0, 0], [x+1, 0, 0], [x, 1, 0]], dtype=dtype)
                    uv = np.array([[u, 0], [u+1, 0], [u, 1]], dtype=dtype)
                    mesh = Mesh('translated', positions, np.array([[0, 1, 2], [0, 2, 1]]),
                                attributes={'TEXCOORD_0': uv})
                    report = inspect_uvs(mesh)
                    self.assertEqual(report['degenerate_3d_triangles'], 0)
                    self.assertEqual(report['degenerate_uv_triangles'], 0)
                    self.assertEqual(report['flipped_triangles'], 1)
                    self.assertEqual(report['overlapping_triangle_pairs'], 1)
                    self.assertEqual(report['islands'][0]['bounds'], [[u, 0], [u+1, 1]])
                    self.assertEqual(report['area_stretch']['median'], 1.)
                    self.assertEqual(report['texel_density_px_per_m']['median'], 1024.)
                    json.dumps(report, allow_nan=False)

    @unittest.skipUnless(np.finfo(np.longdouble).nmant > 52, 'No extended precision')
    def test_lossy_extended_coordinates(self):
        for translate_uv in (False, True):
            with self.subTest(translate_uv=translate_uv):
                mesh = square()
                mesh.positions = mesh.positions.astype(np.longdouble)
                mesh.attributes['TEXCOORD_0'] = mesh.attributes['TEXCOORD_0'].astype(np.longdouble)
                points = mesh.attributes['TEXCOORD_0'] if translate_uv else mesh.positions
                points[:, 0] += 2**53
                with self.assertRaises(RigError) as error:
                    inspect_uvs(mesh)
                self.assertEqual(error.exception.report['code'], 'UV_INVALID')

    def test_tilted_stretch_rounds_ties_to_even(self):
        s = 2.**-1074
        # The cross product (0, -5, 12) has length exactly 13.
        mesh = Mesh('tilted', np.array([[0., 0, 0], [1, 0, 0], [0, 12, 5]]),
                    np.array([[0, 1, 2]]),
                    attributes={'TEXCOORD_0': np.array([[0., 0], [6.5, 0], [0, s]])})
        with self.subTest(stretch='0.5s'):
            with self.assertRaises(RigError) as error:
                inspect_uvs(mesh)
            self.assertEqual(error.exception.report['code'], 'UV_INVALID')
        for width in (19.5, 32.5):
            with self.subTest(width=width):
                mesh.attributes['TEXCOORD_0'][1, 0] = width
                self.assertEqual(inspect_uvs(mesh)['area_stretch'],
                                 dict(min=2*s, median=2*s, max=2*s))

        mesh.positions = np.vstack((mesh.positions, [1., 0, 0]))
        mesh.triangles = np.array([[0, 1, 2], [0, 3, 2]])
        mesh.attributes['TEXCOORD_0'] = np.array([[0., 0], [26., 0], [0, s], [39., 0]])
        self.assertEqual(inspect_uvs(mesh)['area_stretch'],
                         dict(min=2*s, median=2*s, max=3*s))

    def test_tilted_stretch_normal_and_overflow_midpoints(self):
        mesh = Mesh('tilted', np.array([[0., 0, 0], [1, 0, 0], [0, 12, 5]]),
                    np.array([[0, 1, 2]]),
                    attributes={'TEXCOORD_0': np.array([[0, 0], [13*(2**53 + 1), 0], [0, 1]])})
        self.assertEqual(inspect_uvs(mesh)['area_stretch']['median'], 2**53)
        mesh.positions[1, 0] = 2.**-970
        mesh.attributes['TEXCOORD_0'][1, 0] = 13*(2**54 - 2)
        self.assertEqual(inspect_uvs(mesh)['area_stretch']['max'], sys.float_info.max)
        mesh.attributes['TEXCOORD_0'][1, 0] += 13
        with self.assertRaises(RigError) as error:
            inspect_uvs(mesh)
        self.assertEqual(error.exception.report['code'], 'UV_INVALID')

    def test_subnormal_stretch_median(self):
        s = 2.**-1074
        mesh = square()
        mesh.attributes['TEXCOORD_0'] = np.array([[0., 0.], [1.25, 0.], [0., s], [2.25, 0.]])
        self.assertEqual(inspect_uvs(mesh)['area_stretch'],
                         {'min': s, 'median': 2*s, 'max': 2*s})
        # The same rounded endpoints can also have a median that rounds down.
        mesh.attributes['TEXCOORD_0'][[1, 3], 0] = [1.125, 1.625]
        self.assertEqual(inspect_uvs(mesh)['area_stretch']['median'], s)

    def test_large_finite_stretch_serializes(self):
        mesh = square()
        mesh.positions *= 1e-154
        report = inspect_uvs(mesh)
        self.assertAlmostEqual(report['area_stretch']['median'] / 1e308, 1.)
        json.dumps(report, allow_nan=False)

    def test_cli_large_finite_stretch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'small.obj'
            path.write_text("""o tiny
v 0 0 0
v 1e-154 0 0
v 1e-154 1e-154 0
v 0 1e-154 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 1/1 2/2 3/3
f 1/1 3/3 4/4
o normal
v 0 0 0
v 1 0 0
v 0 1 0
f 5/1 6/2 7/4
""")
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/model3d.py'),
                                     'check-uvs', '--file', str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout, parse_constant=lambda x: self.fail(x))
            ratios = [m['area_stretch']['median'] for m in report['meshes']]
            self.assertTrue(any(value > 1e307 for value in ratios))
            json.dumps(report, allow_nan=False)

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
