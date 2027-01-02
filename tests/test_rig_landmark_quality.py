"""Semantic-region axis quality regressions for template fitting."""
from copy import deepcopy
import unittest

import numpy as np

from rig_demo import make_geometry
from rig_ik import validate_controllers
from rig_skeleton import validate_skeleton
from rig_templates import generate_skeleton


class SemanticAxisQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.template, _, _ = make_geometry('robotic')
        cls.bone_id = cls.template['bones'][0]['id']

    def geometry(self, points, *, order=None):
        """Reuse valid topology while making one named semantic point cloud."""
        geometry, _, _, _ = make_geometry('robotic')
        mesh = deepcopy(geometry.meshes[0])
        points = np.asarray(points, dtype=float)
        if order is not None:
            points = points[np.asarray(order, dtype=int)]
        mesh.positions = points
        mesh.triangles = np.asarray([[0, 1, 2]], dtype=np.int64)
        mesh.attributes = {}
        mesh.morphs = {}
        mesh.region = self.bone_id
        geometry.meshes = [mesh]
        return geometry

    def fit(self, points, *, order=None, **kwargs):
        result = generate_skeleton(self.geometry(points, order=order), self.template, **kwargs)
        validate_skeleton(result['skeleton'])
        validate_controllers(result['skeleton'], result['controllers'])
        return result

    def bone(self, result):
        return next(b for b in result['skeleton']['bones'] if b['id'] == self.bone_id)

    @staticmethod
    def corners(x, y, z):
        return np.asarray([[a, b, c] for a in (-x, x) for b in (-y, y) for c in (-z, z)])

    def assert_fallback_pending(self, result, points):
        bone = self.bone(result)
        self.assertEqual(bone['evidence']['source'], 'geometry-fit')
        lower = np.min(points, axis=0)
        upper = np.max(points, axis=0)
        dimensions = upper - lower
        source_bounds = np.asarray(self.template.get('rest_bounds', [[-.85, 0, -.35], [.85, 2.05, .35]]))
        factor = dimensions / (source_bounds[1] - source_bounds[0])
        factor = np.maximum(factor, max(float(dimensions.max()), 1e-3) * .01)
        offset = lower - source_bounds[0] * factor
        spec = next(b for b in self.template['bones'] if b['id'] == self.bone_id)
        np.testing.assert_allclose(bone['head'], np.asarray(spec['head']) * factor + offset)
        np.testing.assert_allclose(bone['tail'], np.asarray(spec['tail']) * factor + offset)
        self.assertTrue(any(u['element'] == self.bone_id and u['resolution'] == 'pending'
                            for u in result['uncertainties']))
        self.assertEqual(result['status'], 'needs-correction')

    def test_symmetric_and_nearly_symmetric_regions_fall_back(self):
        for dimensions in ((1., 1., 1.), (1., .999, .02)):
            with self.subTest(dimensions=dimensions):
                result = self.fit(self.corners(*dimensions))
                self.assert_fallback_pending(result, self.corners(*dimensions))

    def test_ambiguous_classification_is_stable_under_vertex_reordering(self):
        points = self.corners(1., .999, .02)
        first = self.fit(points)
        reordered = self.fit(points, order=np.arange(len(points))[::-1])
        self.assert_fallback_pending(first, points)
        self.assert_fallback_pending(reordered, points)
        np.testing.assert_allclose(self.bone(first)['head'], self.bone(reordered)['head'])
        np.testing.assert_allclose(self.bone(first)['tail'], self.bone(reordered)['tail'])

    def test_ambiguity_check_is_scale_relative(self):
        points = self.corners(1., .999, .02)
        for scale in (1e-3, 1., 1e3):
            with self.subTest(scale=scale):
                result = self.fit(points * scale)
                self.assert_fallback_pending(result, points * scale)

    def test_thin_elongated_limb_keeps_oriented_centerline(self):
        points = self.corners(.003, .004, .5)
        template = deepcopy(self.template)
        bone_spec = next(b for b in template['bones'] if b['id'] == self.bone_id)
        bone_spec['head'] = [0., 0., -.5]
        bone_spec['tail'] = [0., 0., .5]
        result = generate_skeleton(self.geometry(points), template)
        validate_skeleton(result['skeleton'])
        validate_controllers(result['skeleton'], result['controllers'])
        bone = self.bone(result)
        self.assertEqual(bone['evidence']['source'], 'semantic-part')
        axis = np.asarray(bone['tail']) - np.asarray(bone['head'])
        self.assertGreater(abs(axis[2]) / np.linalg.norm(axis), .99)

    def test_clear_axis_without_a_resolvable_direction_falls_back(self):
        points = self.corners(.003, .004, .5)
        result = self.fit(points)
        self.assert_fallback_pending(result, points)

    def test_approved_landmark_precedes_ambiguous_semantic_region(self):
        points = self.corners(1., 1., 1.)
        authored = {'head': [2., 3., 4.], 'tail': [2., 4., 4.], 'approved': True,
                    'source': 'human-landmark', 'confidence': 1., 'reference': 'approved test point'}
        result = self.fit(points, landmarks={self.bone_id: authored})
        bone = self.bone(result)
        np.testing.assert_array_equal(bone['head'], authored['head'])
        np.testing.assert_array_equal(bone['tail'], authored['tail'])
        self.assertEqual(bone['evidence']['source'], 'human-landmark')


if __name__ == '__main__':
    unittest.main()
