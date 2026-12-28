import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cad_kinematics_clearance import check_clearance


def matrix(angle=0, x=0, y=0, z=0):
    c, s = math.cos(angle), math.sin(angle)
    return [[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


def box(center, half):
    return {'center': center, 'half_extents': half}


class ClearanceTests(unittest.TestCase):
    def test_affine_last_row_is_exact(self):
        links = {'a': box([-1e9, 0, 0], [1, 1, 1])}
        for column, value in ((0, 1e-9), (1, -1e-12), (2, 1e-12), (3, 1 + 1e-10)):
            with self.subTest(column=column):
                transform = matrix()
                transform[3][column] = value
                with self.assertRaisesRegex(ValueError, 'affine'):
                    check_clearance(links, [{'frame': 0, 'transforms': {'a': transform}}])

        # A slightly rounded rotation remains valid under the separate rigid tolerance.
        rounded = matrix()
        rounded[0][0] += 1e-10
        check_clearance(links, [{'frame': 0, 'transforms': {'a': rounded}}])

    def test_small_offsets_at_large_contact_distance(self):
        for offset, penetrations, touching in (
                (-2e-8, 1, 0), (-1e-9, 0, 1), (1e-9, 0, 1), (2e-8, 0, 0)):
            with self.subTest(offset=offset):
                links = {'a': box([0, 0, 0], [1e9, 1, 1]),
                         'b': box([offset, 0, 0], [1e9, 1, 1])}
                sample = [{'frame': 0, 'transforms': {'a': matrix(), 'b': matrix(x=2e9)}}]
                report = check_clearance(links, sample)
                self.assertEqual(len(report['penetrations']), penetrations)
                self.assertEqual(len(report['touching']), touching)

    def test_small_radius_contributes_to_large_projection(self):
        links = {'a': box([0, 0, 0], [1e9, 1, 1]),
                 'b': box([1e9, 0, 0], [2e-8, 1, 1])}
        sample = [{'frame': 0, 'transforms': {k: matrix() for k in links}}]
        self.assertEqual(len(check_clearance(links, sample)['penetrations']), 1)

    def test_adjacent_large_integer_centers_and_translations(self):
        positions = {'a': 2**53 + 1, 'b': 2**53 + 2}
        for translated in (False, True):
            with self.subTest(translated=translated):
                links = {k: box([0 if translated else x, 0, 0], [.75, 1, 1])
                         for k, x in positions.items()}
                transforms = {k: matrix(x=x if translated else 0) for k, x in positions.items()}
                report = check_clearance(links, [{'frame': 0, 'transforms': transforms}])
                self.assertEqual(len(report['penetrations']), 1)

    def test_common_rotation_preserves_small_penetration(self):
        links = {'a': box([1000000002, 0, 0], [1.00000001, 1, 1]),
                 'b': box([1000000004, 0, 0], [1.00000001, 1, 1])}
        rotation = [[.6, -.8, 0, 0], [.8, .6, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        sample = [{'frame': 0, 'transforms': {k: rotation for k in links}}]
        self.assertEqual(len(check_clearance(links, sample)['penetrations']), 1)

    def test_long_rotated_face_preserves_small_gap(self):
        u, v, w = (.6, .48, -.64), (-.8, .36, -.48), (0, .8, .6)
        rotation = [[u[i], v[i], w[i], 0] for i in range(3)] + [[0, 0, 0, 1]]
        # Along the face normal the cube projects to a half-width of 1.72.
        cube = matrix(x=2.72000001*u[0], y=2.72000001*u[1], z=2.72000001*u[2])
        for slab_id, cube_id in (('a', 'b'), ('b', 'a')):
            with self.subTest(slab=slab_id):
                links = {slab_id: box([0, 0, 0], [1, 1e10, 1e10]),
                         cube_id: box([0, 0, 0], [1, 1, 1])}
                transforms = {slab_id: rotation, cube_id: cube}
                result = check_clearance(links, [{'frame': 0, 'transforms': transforms}])
                self.assertEqual(result['penetrations'], [])
                self.assertEqual(result['touching'], [])

    def test_rotated_nearly_parallel_long_edges_separate(self):
        u, v, w = (.6, .48, -.64), (-.8, .36, -.48), (0, .8, .6)
        s = math.sin(7.071e-13) / math.sqrt(2)
        a = [[u[i], v[i], w[i], 0] for i in range(3)] + [[0, 0, 0, 1]]
        b = [[u[i] + s*(v[i]-w[i]), v[i]-s*u[i], w[i]+s*u[i],
              2.0000002*(v[i]+w[i])] for i in range(3)] + [[0, 0, 0, 1]]
        links = {k: box([0, 0, 0], [1e6, 1, 1]) for k in ('a', 'b')}
        result = check_clearance(links, [{'frame': 0, 'transforms': {'a': a, 'b': b}}])
        self.assertEqual(result['penetrations'], [])
        self.assertEqual(result['touching'], [])

    def test_common_translation_preserves_small_penetration(self):
        links = {'a': box([0, 0, 0], [.10000001, 1, 1]),
                 'b': box([.2, 0, 0], [.10000001, 1, 1])}
        for translation in (0, 1e9, -1e9):
            with self.subTest(translation=translation):
                sample = [{'frame': 0, 'transforms':
                           {k: matrix(x=translation) for k in links}}]
                self.assertEqual(len(check_clearance(links, sample)['penetrations']), 1)

    def test_nearly_parallel_long_edges_separate(self):
        angle = 7.071e-13
        s = math.sin(angle) / math.sqrt(2)
        c = math.cos(angle)
        tilted = [[c, -s, s, 0], [s, (1+c)/2, (1-c)/2, 2.0000002],
                  [-s, (1-c)/2, (1+c)/2, 2.0000002], [0, 0, 0, 1]]
        links = {k: box([0, 0, 0], [1e6, 1, 1]) for k in ('a', 'b')}
        sample = [{'frame': 0, 'transforms': {'a': matrix(), 'b': tilted}}]
        result = check_clearance(links, sample)
        self.assertEqual(result['penetrations'], [])
        self.assertEqual(result['touching'], [])

    def test_rotating_arm_and_cleared_obstacle(self):
        links = {'arm': box([1, 0, 0], [1, .1, .1]),
                 'obstacle': box([0, 1.5, 0], [.2, .2, .2])}
        samples = [{'frame': i, 'joint_angle': a, 'transforms':
                    {'arm': matrix(a), 'obstacle': matrix()}}
                   for i, a in enumerate((0, math.pi / 2))]
        report = check_clearance(links, samples)
        self.assertEqual(len(report['penetrations']), 1)
        self.assertEqual(report['penetrations'][0]['links'], ['arm', 'obstacle'])
        self.assertEqual(report['penetrations'][0]['frame'], 1)
        self.assertEqual(report['penetrations'][0]['joint_angle'], math.pi / 2)
        links['obstacle'] = box([0, 3, 0], [.2, .2, .2])
        self.assertEqual(check_clearance(links, samples)['penetrations'], [])

    def test_touch_and_explicit_allowed_pair(self):
        links = {'a': box([0, 0, 0], [1, 1, 1]), 'b': box([2, 0, 0], [1, 1, 1])}
        sample = [{'frame': 0, 'transforms': {'a': matrix(), 'b': matrix()}}]
        report = check_clearance(links, sample)
        self.assertEqual(len(report['touching']), 1)
        self.assertEqual(report['penetrations'], [])
        links['b']['center'][0] = 1
        self.assertEqual(check_clearance(links, sample, allowed_pairs=[('b', 'a')])['penetrations'], [])
        with self.assertRaises(ValueError):
            check_clearance(links, sample, allowed_pairs=[('a', 'missing')])

    def test_rotated_boxes_world_bounds_overlap_but_boxes_separate(self):
        links = {'a': box([0, 0, 0], [2, .1, .1]), 'b': box([0, 0, 0], [2, .1, .1])}
        sample = [{'frame': 0, 'transforms': {'a': matrix(math.pi/4), 'b': matrix(math.pi/4, 0, .5)}}]
        report = check_clearance(links, sample)
        self.assertEqual(report['penetrations'], [])
        self.assertEqual(report['touching'], [])

    def test_edge_cross_axis_separates(self):
        # All six face axes overlap, but a pair of edges supplies a separating axis.
        tilted = [[0.0836052555235335, 0.9525260727183735, 0.2927528685436858, -1.0347720076249223],
                  [-0.7555161945068474, 0.2521519493702771, -0.6046607927314792, -0.9515947775980962],
                  [-0.6497733767143251, -0.1706267130917112, 0.7407301017865972, 0.07261856451626936],
                  [0, 0, 0, 1]]
        links = {k: box([0, 0, 0], [1, .3, .2]) for k in ('a', 'b')}
        result = check_clearance(links, [{'joint_angle': 0, 'transforms': {'a': matrix(), 'b': tilted}}])
        self.assertEqual(result['penetrations'], [])
        self.assertEqual(result['touching'], [])

    def test_invalid_transforms_and_limits(self):
        links = {'a': box([0, 0, 0], [1, 1, 1]), 'b': box([0, 0, 0], [1, 1, 1])}
        for bad in ([[2,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
                    [[-1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],
                    [[1,0,0,float('nan')],[0,1,0,0],[0,0,1,0],[0,0,0,1]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_clearance(links, [{'frame': 0, 'transforms': {'a': bad, 'b': matrix()}}])
        with self.assertRaises(ValueError):
            check_clearance(links, [{'frame': i, 'transforms': {'a': matrix(), 'b': matrix()}} for i in range(1025)])


if __name__ == '__main__':
    unittest.main()
