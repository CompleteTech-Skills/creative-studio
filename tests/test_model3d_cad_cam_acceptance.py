"""Offline integration of snap-fit geometry and support-site analysis."""
import sys
import subprocess
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cad_enclosure_joints import cantilever_snap_fit
from cad_print_support import select_support_sites
from model3d_topology import topology_report


ROOT = Path(__file__).resolve().parents[1]


class CadCamAcceptanceTests(unittest.TestCase):
    def test_snap_fit_acceptance_is_only_in_model3d_discovery(self):
        sys.path.insert(0, str(ROOT / 'scripts'))
        from verify_public_delivery import regression_modules
        filename = 'test_model3d_cad_cam_acceptance.py'
        old_filename = 'test_cad_cam_acceptance.py'
        self.assertIn(ROOT / 'tests' / filename, (ROOT / 'tests').glob('test_model3d_*.py'))
        self.assertNotIn(filename, regression_modules('2d'))
        self.assertNotIn(old_filename, regression_modules('2d'))
        code = '''import runpy, sys, unittest
from unittest.mock import patch
sys.argv = ['test_rig_gate.py', 'compatibility']
patterns = []
with patch.object(unittest.defaultTestLoader, 'discover', side_effect=lambda *a, **kw: patterns.append(kw['pattern']) or unittest.TestSuite()), patch.object(unittest.TextTestRunner, 'run', return_value=unittest.TestResult()):
 try: runpy.run_path('scripts/test_rig_gate.py', run_name='__main__')
 except SystemExit as exc: assert exc.code == 0
assert 'test_model3d_cad_cam_acceptance.py' not in patterns
assert 'test_cad_cam_acceptance.py' not in patterns
'''
        process = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)

    def test_snap_fit_support_sites_above_and_on_plate(self):
        # All dimensions, plate heights, gap and radius are in meters.
        mesh, _ = cantilever_snap_fit(
            length=.02, root_width=.01, tip_width=.005, thickness=.002,
            barb_height=.001, chamfer_length=.003, deflection=.001,
            yield_strain=.02)
        topology = topology_report(mesh)
        for key in ('boundary_edges', 'inconsistent_edges', 'degenerate_faces',
                    'nonmanifold_edges'):
            self.assertEqual(topology[key], [], key)
        self.assertEqual(len(topology['face_components']), 1)

        positions = mesh.positions.copy()
        triangles = mesh.triangles.copy()
        # The underside is flat at Y=0 and its outward normals point down.
        underside = []
        for index, face in enumerate(triangles):
            a, b, c = positions[face]
            if all(point[1] == 0 for point in (a, b, c)):
                self.assertLess(np.cross(b - a, c - a)[1], 0)
                underside.append(index)
        self.assertEqual(len(underside), 4)

        gap, radius = .0002, .0001
        for plate in (-.004, 0.0):
            with self.subTest(plate=plate):
                options = dict(buildplate_y=plate, tip_gap=gap,
                               pillar_radius=radius, overhang_deg=45)
                result = select_support_sites(mesh.positions, mesh.triangles, **options)
                self.assertEqual(result, select_support_sites(
                    mesh.positions, mesh.triangles, **options))
                self.assertEqual(result['clusters'], [underside])
                if plate == 0:
                    self.assertEqual(result['buildplate_faces'], underside)
                    self.assertEqual(result['sites'], [])
                else:
                    self.assertEqual(result['buildplate_faces'], [])
                    self.assertEqual([site['face'] for site in result['sites']], underside)
                    for site in result['sites']:
                        face = triangles[site['face']]
                        centroid = tuple(sum(Fraction(float(positions[i, axis]))
                                             for i in face) / 3 for axis in range(3))
                        self.assertEqual(site['position'], centroid)
                        self.assertEqual(site['status'], 'clear')
                        self.assertEqual(site['blocking_faces'], [])
                        self.assertAlmostEqual(site['tip_y'], -gap, places=12)
                        self.assertAlmostEqual(site['clearance'], -gap - plate, places=12)
                np.testing.assert_array_equal(mesh.positions, positions)
                np.testing.assert_array_equal(mesh.triangles, triangles)


if __name__ == '__main__':
    unittest.main()
