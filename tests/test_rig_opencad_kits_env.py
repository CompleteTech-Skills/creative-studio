"""Native OpenCAD environment kit geometry and GLB round-trip tests."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_kits_env import build_truss_railing_bay, export_truss_railing_bay, main
from opencad_manifold import solid_measure_report
from model3d_topology import _normals
from rig_import import load_character_model


class TrussRailingBayTests(unittest.TestCase):
    expected_parts = {
        'post_left', 'post_right', 'top_rail', 'mid_rail',
        'brace_left', 'brace_right', 'toe_kick',
    }

    def test_brace_normals_follow_geometry_and_survive_glb_export(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'bay'
            native = build_truss_railing_bay(span_m=2.4)
            export_truss_railing_bay(output, span_m=2.4)
            loaded = load_character_model(output / 'model.glb').geometry
            for geometry in (native, loaded):
                parts = {mesh.name: mesh for mesh in geometry.meshes}
                for name in ('brace_left', 'brace_right'):
                    with self.subTest(geometry=geometry is native, part=name):
                        mesh = parts[name]
                        normals = mesh.attributes['NORMAL']
                        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
                        np.testing.assert_allclose(normals, _normals(mesh), atol=1e-6)
                        if geometry is native:
                            self.assertFalse(normals.flags.writeable)

    def test_two_spans_round_trip_as_named_closed_parts_and_tile_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, span in enumerate((1.8, 2.4)):
                with self.subTest(span=span):
                    output = root / f'bay-{index}'
                    export_truss_railing_bay(span_m=span, destination=output)
                    geometry = load_character_model(output / 'model.glb').geometry
                    parts = {mesh.name: mesh for mesh in geometry.meshes}
                    self.assertEqual(set(parts), self.expected_parts)

                    x_min = min(float(mesh.positions[:, 0].min()) for mesh in parts.values())
                    x_max = max(float(mesh.positions[:, 0].max()) for mesh in parts.values())
                    y_min = min(float(mesh.positions[:, 1].min()) for mesh in parts.values())
                    self.assertAlmostEqual(y_min, 0.0, delta=0.0001)
                    # GLB stores positions as float32, so compare at a
                    # sub-micrometer tolerance after the round trip.
                    self.assertAlmostEqual(x_min, -span / 2, delta=1e-7)
                    self.assertAlmostEqual(x_max, span / 2, delta=1e-7)

                    for name, mesh in parts.items():
                        with self.subTest(span=span, part=name):
                            report = solid_measure_report(mesh)
                            self.assertGreater(report['signed_volume_m3'], 0)
                            topology = report['topology']
                            for defect in ('boundary_edges', 'nonmanifold_edges',
                                           'inconsistent_edges', 'degenerate_faces',
                                           'isolated_vertices', 'duplicate_positions'):
                                self.assertFalse(topology[defect], defect)
                            self.assertFalse(report['nonmanifold_vertices'])
                            self.assertEqual(len(report['components']), 1)

                    # Translating a copy by one grid span makes the bay edges meet.
                    self.assertAlmostEqual(x_max, x_min + span, delta=1e-7)

    def test_rejects_dimensions_with_no_usable_opening(self):
        with self.assertRaises(ValueError):
            build_truss_railing_bay(span_m=0.08, post_thickness_m=0.08)

    def test_example_preset_runs_through_cli(self):
        preset = Path(__file__).resolve().parents[1] / 'examples/opencad/environment/truss_railing_bay.json'
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            destination = Path(directory) / 'bay'
            self.assertEqual(main(['--preset', str(preset), '--destination', str(destination)]), 0)
            self.assertTrue((destination / 'model.glb').is_file())


if __name__ == '__main__':
    unittest.main()
