"""Offline acceptance for the deterministic OpenCAD demonstration."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import demonstrate_opencad as demo
from opencad_manifold import solid_measure_report
from opencad_step import prepare_parts
from opencad_tolerance import wall_thickness_report


class OpenCADAcceptanceTests(unittest.TestCase):
    def run_demo(self, destination):
        return subprocess.run(
            [sys.executable, str(Path(demo.__file__)), '--destination', str(destination)],
            capture_output=True, text=True, check=False)

    def test_cli_is_repeatable_and_reports_analytical_geometry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            outputs = []
            for name in ('first', 'second'):
                result = self.run_demo(root / name)
                self.assertEqual(result.returncode, 0, result.stderr)
                outputs.append(json.loads((root / name / 'acceptance.json').read_text()))
            self.assertEqual(outputs[0], outputs[1])
            report = outputs[0]
            self.assertEqual(report['kind'], 'opencad-offline-acceptance')
            self.assertEqual(report['fixture']['id'], 'z-up-multipart-boxes-v1')
            self.assertTrue(report['fixture']['sha256'])
            self.assertTrue(report['fixture']['input_hashes'])
            expected = {'wall-4mm': (40, 20, 4), 'wall-2mm': (40, 20, 2)}
            self.assertEqual(len(report['parts']), 2)
            for part in report['parts']:
                x, y, z = expected[part['name']]
                self.assertEqual(part['source_dimensions_mm'], [x, y, z])
                self.assertEqual(part['bounds_m']['minimum'], [0.0, 0.0, -y / 1000])
                self.assertEqual(part['bounds_m']['maximum'], [x / 1000, z / 1000, 0.0])
                measured = part['solid_measure']['components'][0]['signed_volume_m3']
                self.assertAlmostEqual(measured, x*y*z / 1e9)
                self.assertAlmostEqual(part['wall_thickness']['sampled_minimum_mm'], z)
                self.assertIsInstance(part['wall_thickness']['unresolved_samples'], list)
            self.assertTrue(report['stages']['fixture_checks']['passed'])
            for stage in ('cad', 'blender', 'archive', 'external_validation'):
                self.assertFalse(report['stages'][stage]['executed'])

    def test_open_shell_fails_solid_and_wall_acceptance(self):
        source = demo.fixture_parts()[0]
        open_part = type(source)(source.name, source.points,
                                 np.asarray(source.triangles)[:-1].copy())
        prepared = prepare_parts([open_part], unit='mm', linear_deflection=0.1,
                                 angular_deflection=0.1)
        mesh = prepared.geometry.meshes[0]
        solid = solid_measure_report(mesh)
        self.assertIsNone(solid['components'][0]['signed_volume_m3'])
        self.assertTrue(any('open' in reason for reason in solid['components'][0]['unavailable_reasons']))
        with self.assertRaisesRegex(ValueError, 'suitable'):
            wall_thickness_report(mesh)

    def test_thin_wall_is_reported_as_a_tolerance_violation(self):
        source = demo.fixture_parts()[1]
        prepared = prepare_parts([source], unit='mm', linear_deflection=0.1,
                                 angular_deflection=0.1)
        result = wall_thickness_report(prepared.geometry.meshes[0], min_wall_mm=3.0)
        self.assertAlmostEqual(result['sampled_minimum_mm'], 2.0)
        self.assertTrue(result['violations'])

    def test_occupied_destination_is_rejected_without_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / 'existing'
            destination.mkdir()
            marker = destination / 'keep.txt'
            marker.write_text('keep')
            result = self.run_demo(destination)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(marker.read_text(), 'keep')
            self.assertFalse((destination / 'acceptance.json').exists())


if __name__ == '__main__':
    unittest.main()
