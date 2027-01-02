"""Behavioral coverage for native mesh rubric evaluation."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from rig_models import Geometry, Mesh, SkinWeights
from studio_qa_mesh import evaluate_mesh


def box(open_top=False, uv=False):
    positions = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.],
                          [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]])
    triangles = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                 [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                 [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    if open_top:
        triangles = triangles[:2] + triangles[4:]
    attributes = {'TEXCOORD_0': positions[:, :2].copy()} if uv else {}
    return Mesh('box', positions, np.asarray(triangles, dtype=np.int64), attributes=attributes)


def rubric(*rules):
    return {'kind': 'studio-qa-rubric', 'schema_version': 1,
            'evidence_scope': 'fixture_gate', 'rules': list(rules)}


def rule(identifier, kind, threshold):
    return {'id': identifier, 'rule': kind, 'threshold': threshold}


def by_id(report):
    return {item['id']: item for item in report['results']}


class StudioQAMeshTests(unittest.TestCase):
    def test_closed_box_passes_and_open_shell_fails_watertight(self):
        check = rule('closed', 'manifold_watertight', {'required': True})
        closed = by_id(evaluate_mesh(box(), rubric(check)))['closed']
        opened = by_id(evaluate_mesh(box(open_top=True), rubric(check)))['closed']
        self.assertEqual(closed['status'], 'pass')
        self.assertEqual(opened['status'], 'fail')
        self.assertGreater(opened['measurement']['meshes'][0]['boundary_edges'], 0)

    def test_world_bounds_are_reported_in_meters_and_equality_passes(self):
        report = evaluate_mesh(box(), rubric(rule('bounds', 'aabb_scale_m',
            {'min': 1, 'max': 1, 'unit': 'meters'})))
        result = by_id(report)['bounds']
        self.assertEqual(result['status'], 'pass')
        self.assertEqual(result['measurement']['size_m'], [1., 1., 1.])
        self.assertEqual(result['measurement']['scale_m'], 1.)
        json.dumps(report, allow_nan=False)

    def test_uv_density_uses_explicit_texture_dimensions(self):
        mesh = box(uv=True)
        result = by_id(evaluate_mesh(mesh, rubric(rule('density', 'texel_density',
            {'min': 1024, 'max': 1024, 'unit': 'pixels_per_meter'})),
            texture_dimensions=(1024, 1024)))['density']
        self.assertEqual(result['status'], 'pass')
        self.assertEqual(result['measurement']['meshes'][0]['density_px_per_m']['median'], 1024.)
        unavailable = by_id(evaluate_mesh(mesh, rubric(rule('density', 'texel_density',
            {'min': 1, 'max': 2000, 'unit': 'pixels_per_meter'}))))['density']
        self.assertEqual(unavailable['status'], 'unavailable')
        self.assertIn('resolution', str(unavailable).lower())

    def test_uv_density_is_unavailable_when_any_mesh_has_only_collapsed_uvs(self):
        body = box(uv=True)
        body.id = 'body'
        accessory = box(uv=True)
        accessory.id = 'accessory'
        accessory.attributes['TEXCOORD_0'][:] = 0
        report = evaluate_mesh(Geometry([body, accessory]), rubric(rule(
            'density', 'texel_density', {'min': 1, 'max': 2000, 'unit': 'pixels_per_meter'})),
            texture_dimensions=(1024, 1024))
        result = by_id(report)['density']
        self.assertEqual(result['status'], 'unavailable')
        self.assertIsNone(result['passed'])
        self.assertIn('accessory', result['evidence_limit'])
        self.assertFalse(report['passed'])

    def test_missing_uv_and_skin_are_explicit(self):
        results = by_id(evaluate_mesh(box(), rubric(
            rule('density', 'texel_density', {'min': 1, 'max': 2000, 'unit': 'pixels_per_meter'}),
            rule('weights', 'bone_weight_norm', {'max_error': 0.001}))))
        self.assertEqual(results['density']['status'], 'unavailable')
        self.assertEqual(results['weights']['status'], 'unavailable')
        self.assertTrue(results['density']['evidence_limit'])
        self.assertTrue(results['weights']['evidence_limit'])

    def test_weight_error_is_measured_from_actual_weights(self):
        weights = SkinWeights('box', ['root'], np.zeros((8, 1), dtype=np.int64),
                              np.array([[1.], [1.], [1.], [1.], [1.], [1.], [1.], [.8]]),
                              np.eye(4)[None, :, :])
        result = by_id(evaluate_mesh(box(), rubric(rule('weights', 'bone_weight_norm',
            {'max_error': 0.1})), skin=weights))['weights']
        self.assertEqual(result['status'], 'fail')
        self.assertAlmostEqual(result['measurement']['meshes'][0]['max_abs_error'], 0.2)

    def test_mixed_rubric_reports_ids_meshes_measurements_and_thresholds(self):
        report = evaluate_mesh(box(uv=True), rubric(
            rule('topology', 'manifold_watertight', {'required': True}),
            rule('bounds', 'aabb_scale_m', {'min': 1, 'max': 1, 'unit': 'meters'}),
            rule('density', 'texel_density', {'min': 1, 'max': 2000, 'unit': 'pixels_per_meter'})),
            texture_dimensions=(1024, 1024))
        self.assertEqual(set(by_id(report)), {'topology', 'bounds', 'density'})
        for result in report['results']:
            self.assertIn('mesh_ids', result)
            self.assertIn('measurement', result)
            self.assertIn('threshold', result)
        json.dumps(report, allow_nan=False)

    def test_pillow_atlas_measurement_does_not_import_numpy(self):
        code = '''
import importlib.abc, sys
class BlockNumpy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'numpy' or fullname.startswith('numpy.'):
            raise AssertionError('atlas measurement imported NumPy')
sys.meta_path.insert(0, BlockNumpy())
sys.path.insert(0, sys.argv[1])
from PIL import Image
from validate_atlas import transparent_rgb_residue_count
image = Image.new('RGBA', (2, 1)); image.putdata([(0, 0, 0, 0), (1, 2, 3, 0)])
assert transparent_rgb_residue_count(image) == 1
assert not any(name == 'numpy' or name.startswith('numpy.') for name in sys.modules)
'''
        result = subprocess.run([sys.executable, '-c', code, str(ROOT / 'scripts')],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
