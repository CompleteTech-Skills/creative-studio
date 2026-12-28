"""Contracts for a tapered cantilever snap-fit."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cad_enclosure_joints import cantilever_snap_fit
from model3d_topology import topology_report


class SnapFitTests(unittest.TestCase):
    def parameters(self):
        return dict(length=0.02, root_width=0.01, tip_width=0.005,
                    thickness=0.002, barb_height=0.001, chamfer_length=0.003,
                    deflection=0.001, yield_strain=0.02)

    def test_closed_mesh_and_hand_calculated_beam(self):
        mesh, result = cantilever_snap_fit(**self.parameters())
        report = topology_report(mesh)
        for key in ('boundary_edges', 'inconsistent_edges', 'degenerate_faces', 'nonmanifold_edges'):
            self.assertEqual(report[key], [], key)
        self.assertEqual(len(report['face_components']), 1)
        self.assertAlmostEqual(mesh.positions[:, 0].max(), .02)
        self.assertAlmostEqual(mesh.positions[:, 1].max(), .003)
        self.assertAlmostEqual(mesh.positions[:, 2].max(), .005)
        # For tip/root width 1/2, integral (1-u)^2/(1-u/2) du = ln(4)-1.
        expected = .001 * .002 / (2 * .02**2 * (math.log(4) - 1))
        self.assertAlmostEqual(result['strain'], expected)
        self.assertEqual(result['yield_strain'], .02)
        self.assertTrue(result['within_yield'])

    def test_over_deflection_rejected(self):
        params = self.parameters()
        params['yield_strain'] = .001
        with self.assertRaisesRegex(ValueError, 'strain.*yield'):
            cantilever_snap_fit(**params)

    def test_uniform_beam_and_zero_deflection(self):
        params = self.parameters()
        params['tip_width'] = params['root_width']
        _, result = cantilever_snap_fit(**params)
        self.assertAlmostEqual(result['strain'], 1.5 * .001 * .002 / .02**2)
        params['deflection'] = 0
        _, result = cantilever_snap_fit(**params)
        self.assertEqual(result['strain'], 0)

    def test_equal_yield_is_accepted(self):
        params = self.parameters()
        params['tip_width'] = params['root_width']
        # Independently calculated uniform-beam limit: 1.5*d*t/L**2.
        params['yield_strain'] = .0075
        self.assertTrue(cantilever_snap_fit(**params)[1]['within_yield'])
        params['yield_strain'] = .007499999999999
        with self.assertRaisesRegex(ValueError, 'strain.*yield'):
            cantilever_snap_fit(**params)

    def test_tapered_near_yield_is_not_accepted_by_tolerance(self):
        params = self.parameters()
        # For tip/root = 1/2, J = ln(4)-1; this is below the true strain.
        params['yield_strain'] = .006471748623904
        with self.assertRaisesRegex(ValueError, 'strain.*yield'):
            cantilever_snap_fit(**params)
        params['yield_strain'] = .006471748623906
        self.assertTrue(cantilever_snap_fit(**params)[1]['within_yield'])

    def test_invalid_dimensions_and_numbers(self):
        for name, value in [('length', 0), ('tip_width', 0), ('root_width', -1),
                            ('thickness', float('nan')), ('barb_height', 0),
                            ('chamfer_length', .02), ('chamfer_length', .03),
                            ('deflection', -.01), ('yield_strain', 0),
                            ('deflection', float('inf')), ('length', True),
                            ('tip_width', .011)]:
            with self.subTest(name=name, value=value):
                params = self.parameters()
                params[name] = value
                with self.assertRaises(ValueError):
                    cantilever_snap_fit(**params)


if __name__ == '__main__':
    unittest.main()
