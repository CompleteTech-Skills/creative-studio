"""Parametric wheel prop solid, attachment frame, and GLB round-trip checks."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_kits_props import articulated_wheel_hub
from opencad_manifold import solid_measure_report
from rig_gltf import export_geometry
from rig_import import load_character_model
from rig_models import Geometry


class ArticulatedWheelHubTests(unittest.TestCase):
    def make_hub(self, radius=0.03, width=0.012, bore=0.006,
                 rim=0.002, tread=0.0008, count=12, segments=48):
        return articulated_wheel_hub(radius, width, bore, rim, tread,
                                     tread_count=count, segments=segments)

    def test_parameter_sweep_is_a_closed_positive_solid_with_clear_bore(self):
        cases = ((0.025, 0.010, 0.005, 0.0015, 0.0005, 10, 40),
                 (0.040, 0.016, 0.008, 0.0025, 0.0010, 16, 64),
                 (0.060, 0.020, 0.012, 0.0030, 0.0012, 20, 80))
        for values in cases:
            with self.subTest(values=values):
                result = self.make_hub(*values)
                mesh = result['mesh']
                report = solid_measure_report(mesh)
                self.assertEqual(report['topology']['boundary_edges'], [])
                self.assertEqual(report['topology']['nonmanifold_edges'], [])
                self.assertEqual(report['topology']['inconsistent_edges'], [])
                self.assertGreater(report['signed_volume_m3'], 0)
                self.assertEqual(len(report['components']), 1)
                self.assertEqual(report['components'][0]['euler_characteristic'], 0)

                # The wheel axle is +Y. The bore wall is the innermost radial
                # surface in XZ and must retain the requested radius.
                radii = np.hypot(mesh.positions[:, 0], mesh.positions[:, 2])
                self.assertAlmostEqual(float(radii.min()), values[2] / 2, delta=values[2] * 1e-6)
                self.assertGreater(float(radii.max()), values[0])
                # Select the tire's outer support rings by radius. Rim vertices
                # sit well inside this band, while raised tread samples project
                # beyond the support radius in a repeating angular pattern.
                support = radii >= values[0] * 0.9
                tread_radii = radii[support]
                tread_angles = np.mod(np.arctan2(mesh.positions[support, 2],
                                                 mesh.positions[support, 0]), 2 * np.pi)
                bins = values[5] * 4
                radial_profile = np.full(bins, -np.inf)
                indices = np.rint(tread_angles * bins / (2 * np.pi)).astype(int) % bins
                np.maximum.at(radial_profile, indices, tread_radii)
                self.assertTrue(np.isfinite(radial_profile).all())
                self.assertGreater(float(radial_profile.max() - radial_profile.min()),
                                   values[4] * 0.2)
                peaks = sum(radial_profile[i] > radial_profile[(i - 1) % bins]
                            and radial_profile[i] >= radial_profile[(i + 1) % bins]
                            for i in range(bins))
                self.assertGreaterEqual(peaks, values[5] // 2)
                frame = np.asarray(result['attachment_transform'], dtype=float)
                np.testing.assert_allclose(frame, np.eye(4), atol=0, rtol=0)
                np.testing.assert_allclose(frame[:3, 3], [0, 0, 0], atol=0, rtol=0)
                np.testing.assert_allclose(frame[:3, 1], [0, 1, 0], atol=0, rtol=0)

    def test_real_glb_export_reopen_preserves_mesh_extent(self):
        mesh = self.make_hub()['mesh']
        geometry = Geometry([mesh], materials=[{}])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'wheel-hub.glb'
            export_geometry(geometry, path)
            reopened = load_character_model(path).geometry.meshes[0]
        np.testing.assert_allclose(np.ptp(reopened.positions, axis=0),
                                   np.ptp(mesh.positions, axis=0), rtol=1e-6, atol=1e-7)
        self.assertEqual(reopened.triangles.shape, mesh.triangles.shape)

    def test_impossible_dimensions_and_resolution_are_rejected(self):
        bad_dimensions = ((0, .012, .006, .002, .001),
                          (.03, 0, .006, .002, .001),
                          (.03, .012, 0, .002, .001),
                          (.03, .012, .03, .002, .001),
                          (.03, .012, .006, .02, .001),
                          (.03, .012, .006, .002, .02))
        for args in bad_dimensions:
            with self.subTest(args=args), self.assertRaises(ValueError):
                articulated_wheel_hub(*args)
        for kwargs in ({'segments': 2}, {'segments': 1000000},
                       {'tread_count': 0}, {'tread_count': 1000000}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                articulated_wheel_hub(.03, .012, .006, .002, .001, **kwargs)


if __name__ == '__main__':
    unittest.main()
