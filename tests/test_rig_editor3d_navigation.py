"""Numerical and session-contract checks for Editor3D viewport navigation."""
from copy import deepcopy
import json
import math
from pathlib import Path
import unittest

from camera3d_math import project, projection_matrix
from editor3d_contracts import contract_hash
from editor3d_navigation import (MAX_VIEW_DISTANCE, MIN_VIEW_DISTANCE, orbit, pan,
                                 dolly, front_view, top_view)
from rig_errors import RigError
from rig_math import transform_matrix

ROOT = Path(__file__).resolve().parents[1]


def example(name):
    return json.loads((ROOT / 'examples/editor3d-contracts' / (name + '.json')).read_text())


class Editor3DNavigationTests(unittest.TestCase):
    def setUp(self):
        self.project = example('project')
        self.scenes = [example('scene')]
        self.nodes = [example('node')]
        self.session = example('session')
        self.pivot = [0.25, 0.5, -0.2]
        self.optics = json.loads((ROOT / 'examples/camera3d/optics.json').read_text())
        self.render = json.loads((ROOT / 'examples/camera3d/render.json').read_text())
        self.kw = dict(project=self.project, scenes=self.scenes, nodes=self.nodes)

    def projection(self, width=360, height=240):
        render = deepcopy(self.render)
        render['width'], render['height'] = width, height
        return projection_matrix(self.optics, render)

    def pixel(self, session, width=64, height=48):
        render = deepcopy(self.render)
        render['width'], render['height'] = width, height
        return project(self.pivot, transform_matrix(session['viewport']),
                       projection_matrix(self.optics, render), width, height)['pixel']

    def test_repeated_orbit_keeps_explicit_pivot_projected_at_same_pixel(self):
        before = self.pixel(self.session)
        view = self.session
        for _ in range(12):
            view = orbit(view, self.pivot, azimuth=0.13, elevation=-0.07, **self.kw)
        for actual, expected in zip(self.pixel(view), before):
            self.assertAlmostEqual(actual, expected, places=9)
        self.assertEqual(self.session, example('session'))

    def test_pan_and_inverse_pan_restore_view(self):
        view = pan(self.session, 31, -17, self.pivot, self.projection(64, 48), 64, 48, **self.kw)
        restored = pan(view, -31, 17, self.pivot, self.projection(64, 48), 64, 48, **self.kw)
        for actual, expected in zip(restored['viewport']['translation'],
                                    self.session['viewport']['translation']):
            self.assertAlmostEqual(actual, expected, places=9)

    def test_near_pole_orbit_remains_finite_and_valid(self):
        view = top_view(self.session, self.pivot, distance=5, **self.kw)
        view = orbit(view, self.pivot, azimuth=0.2, elevation=1e-6, **self.kw)
        self.assertTrue(all(math.isfinite(value) for value in view['viewport']['rotation']))
        for actual, expected in zip(self.pixel(view), [32.0, 24.0]):
            self.assertAlmostEqual(actual, expected, delta=0.001)

    def test_dolly_is_bounded_even_for_large_numeric_step(self):
        near = dolly(self.session, -100000, self.pivot, **self.kw)
        far = dolly(self.session, 100000, self.pivot, **self.kw)
        distance = lambda value: math.dist(value['viewport']['translation'], self.pivot)
        self.assertGreaterEqual(distance(near), MAX_VIEW_DISTANCE - 1e-5)
        self.assertLessEqual(distance(far), MIN_VIEW_DISTANCE + 1e-8)
        self.assertTrue(all(math.isfinite(value) for value in far['viewport']['translation']))

    def test_front_and_top_views_center_explicit_pivot(self):
        for operation in (front_view, top_view):
            view = operation(self.session, self.pivot, distance=5, **self.kw)
            for actual, expected in zip(self.pixel(view), [32.0, 24.0]):
                self.assertAlmostEqual(actual, expected, places=9)
            self.assertEqual(view['selection'], self.session['selection'])
            self.assertEqual(view['playhead'], self.session['playhead'])

    def test_pan_uses_changed_viewport_aspect(self):
        before_square = project(self.pivot, transform_matrix(self.session['viewport']),
                                self.projection(48, 48), 48, 48)['pixel']
        before_wide = project(self.pivot, transform_matrix(self.session['viewport']),
                              self.projection(96, 48), 96, 48)['pixel']
        square = pan(self.session, 20, 0, self.pivot, self.projection(48, 48), 48, 48,
                     **self.kw)
        wide = pan(self.session, 20, 0, self.pivot, self.projection(96, 48), 96, 48,
                   **self.kw)
        square_pixel = project(self.pivot, transform_matrix(square['viewport']),
                               self.projection(48, 48), 48, 48)['pixel']
        wide_pixel = project(self.pivot, transform_matrix(wide['viewport']),
                             self.projection(96, 48), 96, 48)['pixel']
        for before, after in ((before_square, square_pixel), (before_wide, wide_pixel)):
            self.assertAlmostEqual(after[0] - before[0], -20, places=7)
            self.assertAlmostEqual(after[1], before[1], places=7)
        normalized_square_y = (before_square[1] - 24) / 48
        normalized_wide_y = (before_wide[1] - 24) / 48
        self.assertNotAlmostEqual(normalized_square_y, normalized_wide_y, places=7)

    def test_rejects_stale_session_nonfinite_inputs_and_singular_view(self):
        stale = deepcopy(self.session)
        stale['base_revision'] += 1
        with self.assertRaises(RigError):
            orbit(stale, self.pivot, azimuth=0.1, **self.kw)
        with self.assertRaises((RigError, ValueError)):
            orbit(self.session, [math.nan, 0, 0], azimuth=0.1, **self.kw)
        singular = deepcopy(self.session)
        singular['viewport']['scale'] = [0, 1, 1]
        with self.assertRaises((RigError, ValueError)):
            pan(singular, 1, 1, self.pivot, self.projection(64, 48), 64, 48, **self.kw)

    def test_operations_return_validated_copy_preserving_non_view_state(self):
        before = deepcopy(self.session)
        result = dolly(self.session, 1, self.pivot, **self.kw)
        self.assertIsNot(result, self.session)
        self.assertEqual(self.session, before)
        for key in ('selection', 'playhead', 'active_scene', 'base_revision',
                    'base_project_sha256', 'tool', 'overlays'):
            self.assertEqual(result[key], before[key])
        self.assertEqual(result['base_project_sha256'], contract_hash(self.project))


if __name__ == '__main__':
    unittest.main()
