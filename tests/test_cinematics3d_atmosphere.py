"""Offline depth-atmosphere admission and exponential response checks."""
import array
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
import cinematics3d_atmosphere as atmosphere
from cinematics3d_contracts import default_effect
from test_rig_cinematics3d_memory import render


def channel(*values):
    return array.array('f', values)


def make_fixture(points, *, camera=(0, 0, 0), alpha='straight', density=.2,
                 hidden=False, with_visibility=False, enabled=True, scope='scene'):
    """Make metric depth from scene positions and the selected camera position."""
    distances = [math.dist(camera, point) for point in points]
    if hidden:
        distances[-1] = -1.0  # background sentinel, exempted by visibility
    count = len(points)
    rgb = [(1.0, .5, .25, .5)] * count
    if alpha == 'premultiplied':
        rgb = [(r * a, g * a, b * a, a) for r, g, b, a in rgb]
    layout = {'beauty': ('rgba', ('R', 'G', 'B', 'A')),
              'distance': ('depth', ('Z',))}
    if hidden or with_visibility:
        layout['coverage'] = ('matte', ('M',))
    buffers = {}
    values = {
        'beauty': dict(zip(('R', 'G', 'B', 'A'), (channel(*(p[i] for p in rgb)) for i in range(4)))),
        'distance': {'Z': channel(*distances)},
    }
    if hidden or with_visibility:
        values['coverage'] = {'M': channel(*([1.0] * (count - 1) + ([0.0] if hidden else [1.0])))}
    for name, (kind, _) in layout.items():
        buffers[name] = {'kind': kind, 'width': count, 'height': 1,
                         'camera': 'cam', 'frame': 1, 'view_layer': 'main',
                         'channels': values[name]}
    effect = default_effect('depth-atmosphere', 'haze', scope=scope)
    effect['enabled'] = enabled
    effect['operation']['parameters']['density_per_meter'] = density
    return layout, buffers, effect, distances


class CinematicsAtmosphereTests(unittest.TestCase):
    def run_haze(self, points, **kwargs):
        alpha = kwargs.get('alpha', 'straight')
        layout, buffers, effect, distances = make_fixture(points, **kwargs)
        result = atmosphere.apply_depth_atmosphere(
            render(len(points), 1), effect, layout, buffers,
            scatter_rgb=(.1, .2, .3), alpha=alpha, budget_bytes=100_000,
            visibility='coverage' if kwargs.get('hidden') else None)
        return result, distances, buffers

    def test_independent_exponential_near_and_far_with_known_geometry(self):
        points = [(0, 0, 2), (0, 0, 8)]
        result, distances, _ = self.run_haze(points)
        rgb = np.asarray(result, dtype=np.float64)
        for i, distance in enumerate(distances):
            t = math.exp(-.2 * distance)
            expected = np.array([1, .5, .25]) * t + np.array([.1, .2, .3]) * (1 - t)
            np.testing.assert_allclose(rgb[0, i, :3], expected, rtol=1e-6, atol=1e-7)
        self.assertLess(rgb[0, 1, 0], rgb[0, 0, 0])

    def test_moving_camera_changes_metric_distance_response(self):
        points = [(0, 0, 5)]
        stationary, d0, _ = self.run_haze(points, camera=(0, 0, 0))
        moved, d1, _ = self.run_haze(points, camera=(0, 0, 3))
        self.assertEqual((d0[0], d1[0]), (5, 2))
        self.assertNotAlmostEqual(float(stationary[0, 0, 0]), float(moved[0, 0, 0]))

    def test_zero_density_returns_identical_rgba_and_fractional_coverage(self):
        result, _, buffers = self.run_haze([(0, 0, 4)], density=0, alpha='premultiplied')
        self.assertEqual(tuple(result[0, 0]), tuple([buffers['beauty']['channels'][c][0]
                                                    for c in ('R', 'G', 'B', 'A')]))
        layout, buffers, effect, _ = make_fixture([(0, 0, 4)], alpha='premultiplied', with_visibility=True)
        buffers['coverage']['channels']['M'][0] = .25
        effect['operation']['parameters']['density_per_meter'] = .8
        out = atmosphere.apply_depth_atmosphere(render(1, 1), effect, layout, buffers,
            scatter_rgb=(0, 0, 0), alpha='premultiplied', budget_bytes=100_000,
            visibility='coverage')
        t = math.exp(-.8 * 4 * .25)
        np.testing.assert_allclose(out[0, 0, :3], np.array([.5, .25, .125]) * t,
                                   rtol=1e-6, atol=1e-7)
        self.assertEqual(float(out[0, 0, 3]), .5)

    def test_hidden_background_sentinel_is_preserved(self):
        result, _, buffers = self.run_haze([(0, 0, 2), (0, 0, 3)], hidden=True)
        np.testing.assert_array_equal(result[0, 1], [buffers['beauty']['channels'][c][1]
                                                     for c in ('R', 'G', 'B', 'A')])

    def test_rejects_missing_depth_normalized_mist_layout_and_unsupported_scope(self):
        layout, buffers, effect, _ = make_fixture([(0, 0, 2)])
        with self.assertRaises(ValueError):
            atmosphere.apply_depth_atmosphere(render(1, 1), effect,
                {'beauty': layout['beauty']}, {'beauty': buffers['beauty']},
                scatter_rgb=(0, 0, 0), budget_bytes=100_000)
        bad_layout = dict(layout)
        bad_layout['distance'] = ('scalar', ('Z',))
        bad_buffers = dict(buffers)
        bad_buffers['distance'] = dict(buffers['distance'], kind='scalar')
        with self.assertRaises(ValueError):
            atmosphere.apply_depth_atmosphere(render(1, 1), effect, bad_layout, bad_buffers,
                scatter_rgb=(0, 0, 0), budget_bytes=100_000)
        layout, buffers, effect, _ = make_fixture([(0, 0, 2)])
        buffers['distance']['width'] = 2
        with self.assertRaises(ValueError):
            atmosphere.apply_depth_atmosphere(render(1, 1), effect, layout, buffers,
                scatter_rgb=(0, 0, 0), budget_bytes=100_000)
        effect['scope'] = 'object'
        with self.assertRaises(ValueError):
            atmosphere.apply_depth_atmosphere(render(1, 1), effect, layout, buffers,
                scatter_rgb=(0, 0, 0), budget_bytes=100_000)

    def test_disabled_effect_is_identity_and_budget_is_enforced(self):
        result, _, buffers = self.run_haze([(0, 0, 4)], enabled=False)
        np.testing.assert_array_equal(result[0, 0], [buffers['beauty']['channels'][c][0]
                                                     for c in ('R', 'G', 'B', 'A')])
        layout, buffers, effect, _ = make_fixture([(0, 0, 4)])
        with self.assertRaises(ValueError):
            atmosphere.apply_depth_atmosphere(render(1, 1), effect, layout, buffers,
                scatter_rgb=(0, 0, 0), budget_bytes=1)


if __name__ == '__main__':
    unittest.main()
