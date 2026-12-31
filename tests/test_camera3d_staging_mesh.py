"""World-space mesh obstacles in the read-only staging checker."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import camera3d_staging_qa as staging


def obstacle(vertices, triangles=((0, 1, 2),)):
    return {'minimum': [-5, -5, -12], 'maximum': [5, 5, 2],
            'mesh': {'vertices': vertices, 'triangles': triangles}}


def doorway():
    # The right jamb is 10 cm from the center line, the left one 1 m.
    return obstacle([[-4, -4, -5], [-1, -4, -5], [-1, 4, -5], [-4, 4, -5],
                     [0.1, -4, -5], [4, -4, -5], [4, 4, -5], [0.1, 4, -5]],
                    [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])


def shot(wall, x=0, **kwargs):
    sample = {'time': {'frame': 7, 'subframe_ticks': 125000},
              'world_matrix': [[1, 0, 0, x], [0, 1, 0, 0],
                               [0, 0, 1, 0], [0, 0, 0, 1]]}
    return staging.scene_shot(sample, subject_id='lead', subject_world=[0, 0, -10],
                              obstacles={'wall': wall}, **kwargs)


class StagingMeshTests(unittest.TestCase):
    def test_doorway_clears_center_but_jamb_clips_capsule(self):
        wall = doorway()
        before = deepcopy(wall)
        record = shot(wall)
        self.assertEqual(staging.check_staging([record]), [])
        self.assertEqual(staging.check_staging([record], sight_radius_m=0.099), [])
        for radius in (0.1, 0.11):
            with self.subTest(radius=radius):
                finding, = staging.check_staging([record], sight_radius_m=radius)
                self.assertEqual(finding['objects'], ['wall'])
                self.assertEqual(finding['frame'], record['time'])
                self.assertEqual(finding['nudge_status'], 'clear')
                moved = dict(record, camera_world=finding['nudge_m'])
                self.assertEqual(staging.check_staging([moved], sight_radius_m=radius), [])
        self.assertEqual(wall, before)
        del wall['mesh']
        self.assertEqual(staging.check_staging([shot(wall)], nudge_m=0)[0]['code'],
                         'CAM_OCCLUDED')

    def test_fan_hits_jamb_and_nudge_clears_every_sample_inside_box(self):
        record = shot(doorway(), subject_radius_m=0.4)
        finding, = staging.check_staging([record], nudge_m=0.1)
        self.assertEqual(finding['nudge_status'], 'clear')
        self.assertLess(finding['nudge_m'][0], -0.1)
        moved = dict(record, camera_world=finding['nudge_m'])
        self.assertEqual(staging.check_staging([moved]), [])

    def test_axis_nudge_rejects_first_crossing_when_it_hits_a_post(self):
        dialogue = dict(actors={'a': [0, 0, 0], 'b': [0, 0, -2]}, dialogue_pair=('a', 'b'))
        first = shot(doorway(), x=-0.1, **dialogue)
        post = obstacle([[-0.08, -1, -5], [-0.02, -1, -5], [-0.05, 1, -5]])
        second = shot(post, x=0.1, **dialogue)
        finding, = staging.check_staging([first, second], nudge_m=0.2)
        self.assertEqual(finding['code'], 'CAM_AXIS_CROSS')
        self.assertEqual(finding['nudge_status'], 'clear')
        self.assertAlmostEqual(finding['nudge_m'][0], -0.4)

    def test_coplanar_ray_enters_finite_face_through_an_edge(self):
        wall = obstacle([[0, -1, -3], [0, 1, -3], [0, 0, -6]])
        finding, = staging.check_staging([shot(wall)], nudge_m=0)
        self.assertEqual(finding['objects'], ['wall'])
        self.assertEqual(staging.check_staging([shot(wall, x=0.1)]), [])

    def test_face_interior_blocks_both_windings_and_retains_box_hits(self):
        for face in ([0, 1, 2], [0, 2, 1]):
            record = shot(obstacle([[-2, -1, -4], [2, -1, -5], [0, 3, -6]], [face]))
            record['obstacles']['box'] = {'minimum': [-1, -1, -4], 'maximum': [1, 1, -3]}
            finding, = staging.check_staging([record], nudge_m=0)
            self.assertEqual(finding['objects'], ['box', 'wall'])

    def test_parallel_face_edge_and_vertex_tangency(self):
        for vertices in (
                [[0.25, -2, 1], [0.25, 2, 1], [0.25, 0, -12]],
                [[0.25, -1, -4], [0.25, 1, -6], [2, 0, -5]],
                [[0.15, 0.2, -4], [1, 1, -4], [2, 1, -4]]):
            with self.subTest(vertices=vertices):
                record = shot(obstacle(vertices))
                self.assertEqual(staging.check_staging([record], sight_radius_m=0.249), [])
                finding, = staging.check_staging([record], sight_radius_m=0.25, nudge_m=0)
                self.assertEqual(finding['code'], 'CAM_OCCLUDED')

    def test_finite_sightline_excludes_terminal_contact_and_triangles_beyond(self):
        for z in (-10, -11, 1):
            record = shot(obstacle([[-2, -1, z], [2, -1, z], [0, 2, z]]))
            with self.subTest(z=z):
                self.assertEqual(staging.check_staging([record], sight_radius_m=0.1), [])

    def test_distant_box_skips_triangle_distance(self):
        wall = obstacle([[2, -1, -5], [3, -1, -5], [2, 1, -5]])
        wall['minimum'][0] = 2
        with patch('camera3d_staging_mesh.segment_triangle_distance_sq',
                   side_effect=AssertionError('expected box rejection')):
            self.assertEqual(staging.check_staging([shot(wall)]), [])

    def test_invalid_mesh_is_explicit_even_when_box_is_distant(self):
        for face in ([-1, 1, 2], [0, 1, 8], [True, 1, 2], [0, 1, 2.0], [1, 2], [1, 1, 2]):
            with self.subTest(face=face), self.assertRaisesRegex(ValueError, 'wall.*triangle'):
                shot(obstacle([[2, -1, -5], [3, -1, -5], [2, 1, -5]], [face]))
        for x in (float('nan'), float('inf'), True, 6, 10**400):
            wall = obstacle([[x, -1, -5], [3, -1, -5], [2, 1, -5]])
            wall['minimum'][0] = 2
            with self.subTest(x=x), self.assertRaisesRegex(ValueError, 'wall.*vertex'):
                shot(wall)
        for mesh in (None, {}, {'vertices': [], 'triangles': []}):
            with self.subTest(mesh=mesh), self.assertRaisesRegex(ValueError, 'wall.*mesh'):
                shot(dict(doorway(), mesh=mesh))

    def test_checker_revalidates_packaged_mesh(self):
        record = shot(doorway())
        record['obstacles']['wall']['mesh']['triangles'][0] = [0, 1, 9]
        with self.assertRaisesRegex(ValueError, 'wall.*triangle'):
            staging.check_staging([record])

    def test_geometry_and_total_work_are_bounded_before_testing(self):
        for key in ('vertices', 'triangles'):
            wall = doorway()
            wall['mesh'][key] = [None] * 100_001
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'budget'):
                shot(wall)
        record = shot(doorway(), subject_radius_m=0.4)
        with patch.object(staging, '_blocked', side_effect=AssertionError('late rejection')):
            with self.assertRaisesRegex(ValueError, 'budget'):
                staging.check_staging([record] * 100)
        self.assertEqual(len(staging.check_staging([record] * 100, nudge_m=0)), 100)


if __name__ == '__main__':
    unittest.main()
