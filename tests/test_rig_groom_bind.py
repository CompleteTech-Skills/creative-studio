"""Guide arc-length weights integrate with the native skinning contract."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from groom_rig_bind import bind_guide, guide_skin_influences
from rig_models import Mesh, SkinWeights
from rig_skeleton import evaluate_fk
from rig_skinning import deform_mesh, validate_skin
from test_rig_math import chain_skeleton
from rig_math import axis_angle, transform_points
from rig_skeleton import validate_skeleton


class GroomBindTests(unittest.TestCase):
    def test_bind_guide_builds_head_parented_arc_chain_and_native_skin(self):
        source = chain_skeleton(1)
        head = source['bones'][0]
        head['rest']['translation'] = [4.0, -2.0, 1.5]
        head['rest']['rotation'] = axis_angle([0, 0, 1], np.pi / 2).tolist()
        head['head'] = [4.0, -2.0, 1.5]
        head['tail'] = [4.0, -1.0, 1.5]
        validate_skeleton(source)
        head_world = evaluate_fk(source)['b0']

        # Segment lengths are 1 and 3. Child joints must land at total-arc
        # stations 2 and 4, including the bend, in world space.
        local_guide = np.array([[0., 1., 0.], [0., 2., 0.], [3., 2., 0.]])
        guide = transform_points(head_world, local_guide)
        locations = [[0, 0], [0, 1], [1, 1/3], [1, 1]]
        positions = np.array([guide[0], guide[1], guide[1] + (guide[2]-guide[1])/3, guide[2]])
        mesh = Mesh('card', positions, np.array([[0, 1, 2], [1, 2, 3]]))
        bound, skin = bind_guide(source, 'b0', mesh, guide, locations, ['g1', 'g2'])

        self.assertEqual([b['id'] for b in source['bones']], ['b0'])
        self.assertEqual([b['id'] for b in bound['bones']], ['b0', 'g1', 'g2'])
        self.assertEqual([b['parent'] for b in bound['bones'][1:]], ['b0', 'g1'])
        np.testing.assert_allclose(evaluate_fk(bound)['g1'][:3, 3], transform_points(head_world, [[1., 2., 0.]])[0])
        np.testing.assert_allclose(evaluate_fk(bound)['g2'][:3, 3], guide[2])
        self.assertEqual(skin.mesh, 'card')
        self.assertEqual(skin.joints, ['b0', 'g1', 'g2'])
        np.testing.assert_allclose(skin.weights.sum(axis=1), 1.)
        rest = evaluate_fk(bound)
        validate_skin(skin, mesh, bound)
        np.testing.assert_allclose(deform_mesh(mesh, skin, rest), positions, atol=1e-8)
        posed = {joint: matrix.copy() for joint, matrix in rest.items()}
        posed['g2'][:3, 3] += [0., 0., 1.]
        moved = deform_mesh(mesh, skin, posed)
        self.assertGreater(np.linalg.norm(moved[-1] - positions[-1]), .1)

    def test_bind_guide_rejects_degenerate_collision_and_bone_budget(self):
        source = chain_skeleton(1)
        guide = np.array([[0., 1., 0.], [1., 1., 0.]])
        mesh = Mesh('card', guide.copy(), np.array([[0, 1, 1]]))
        locations = [[0, 0], [0, 1]]
        for bad_guide, ids, limits in (
                (np.array([[0., 1., 0.], [0., 1., 0.]]), ['g1'], None),
                (guide, ['b0'], None),
                (guide, ['g1'], {'bones': 1})):
            with self.subTest(ids=ids, limits=limits), self.assertRaises(ValueError):
                bind_guide(source, 'b0', mesh, bad_guide, locations, ids, limits=limits)

    def test_bent_uneven_guide_rows_and_motion(self):
        guide = [[0, 0, 0], [0, 1, 0], [3, 1, 0]]
        # Coordinates are (segment index, fraction). Two vertices share each row.
        locations = [[0, 0], [0, 0], [0, 1], [1, 0],
                     [1, 1/3], [1, 1/3], [1, 1], [1, 1]]
        joints, indices, weights = guide_skin_influences(guide, 'b0', ['b1', 'b2'], locations)
        self.assertEqual(joints, ['b0', 'b1', 'b2'])
        self.assertEqual(indices.shape, (8, 4))
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        dense = np.zeros((8, len(joints)))
        for row in range(len(locations)):
            np.add.at(dense[row], indices[row], weights[row])
        np.testing.assert_allclose(dense, [[1, 0, 0], [1, 0, 0], [.5, .5, 0],
                                         [.5, .5, 0], [0, 1, 0], [0, 1, 0],
                                         [0, 0, 1], [0, 0, 1]], atol=1e-12)
        skeleton = chain_skeleton(3)
        rest = evaluate_fk(skeleton)
        skin = SkinWeights('card', joints, indices, weights,
                           np.array([np.linalg.inv(rest[j]) for j in joints]))
        mesh = Mesh('card', np.zeros((8, 3)), np.array([[0, 1, 2]]))
        validate_skin(skin, mesh, skeleton)
        moved = {j: mat.copy() for j, mat in rest.items()}
        moved['b0'][:3, 3] += [2, 0, 0]
        moved['b2'][:3, 3] += [0, 3, 0]
        result = deform_mesh(mesh, skin, moved)
        np.testing.assert_allclose(result[0], [2, 0, 0])
        np.testing.assert_allclose(result[2], [1, 0, 0])
        np.testing.assert_allclose(result[-1], [0, 3, 0])

    def test_uneven_subdivision_does_not_change_weights(self):
        a = guide_skin_influences([[0, 0, 0], [4, 0, 0]], 'head', ['a', 'b'], [[0, .375]])
        b = guide_skin_influences([[0, 0, 0], [1, 0, 0], [4, 0, 0]], 'head', ['a', 'b'], [[1, 1/6]])
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_allclose(a[2], b[2], atol=1e-12)
        np.testing.assert_allclose(a[2][0, :2], [.15625, .84375])

    def test_invalid_inputs(self):
        guide = [[0, 0, 0], [1, 0, 0]]
        cases = [([[0, 0, 0], [0, 0, 0]], 'head', ['a'], [[0, 0]]),
                 ([[0, 0, 0], [0, 0, 0], [1, 0, 0]], 'head', ['a'], [[0, 0]]),
                 ([[0, 0, 0], [float('nan'), 0, 0]], 'head', ['a'], [[0, 0]]),
                 (guide, 'head', [], [[0, 0]]), (guide, 'head', ['head'], [[0, 0]]),
                 (guide, 'head', ['a', 'a'], [[0, 0]]),
                 (guide, 'head', ['a'], [[1, 0]]), (guide, 'head', ['a'], [[0, -0.1]]),
                 (guide, 'head', ['a'], [[0, float('inf')]]),
                 (guide, 'head', ['a'], [[.5, .5]]), (guide, 'head', ['a'], [])]
        for args in cases:
            with self.subTest(args=args), self.assertRaises(ValueError):
                guide_skin_influences(*args)


if __name__ == '__main__':
    unittest.main()
