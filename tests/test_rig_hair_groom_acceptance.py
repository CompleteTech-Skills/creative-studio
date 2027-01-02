"""End-to-end offline acceptance for independently skinned spring hair clumps."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import groom_cards
from groom_rig_bind import guide_skin_influences
from physics_spring_chain import solve_chain
from vrm_springbone import build_springbone


class HairGroomAcceptanceTests(unittest.TestCase):
    def guide(self, controls):
        return groom_cards.generate_geometry({
            'spline': 'cubic',
            'control_points': controls,
            'width_profile': [0.08, 0.045],
            'twist_rad': 0.2,
            'cross_section': 'ribbon',
            'segments': 2,
        }).meshes[0]

    def test_two_curved_clumps_bind_simulate_and_keep_their_hierarchies(self):
        # Each real groomed card has three sampled rows. Recover the guide
        # polyline from the ribbon row centers and associate both card vertices
        # at each row with its explicit segment/fraction location.
        specs = {
            'left': [[-0.25, 0.0, 0.0], [-0.35, 0.35, 0.0],
                     [-0.55, 0.65, 0.05], [-0.50, 1.0, 0.1]],
            'right': [[0.25, 0.0, 0.0], [0.45, 0.25, 0.0],
                      [0.35, 0.75, -0.08], [0.65, 1.0, -0.12]],
        }
        meshes = {name: self.guide(points) for name, points in specs.items()}
        paths = {'left': ['left_mid', 'left_tip'],
                 'right': ['right_mid', 'right_tip']}
        bound = {}
        guides = {}
        all_joints = ['head', 'left_mid', 'left_tip', 'right_mid', 'right_tip']
        all_joint_indices = {joint: index for index, joint in enumerate(all_joints)}
        for name, mesh in meshes.items():
            rows = mesh.positions.reshape(3, 2, 3)
            guide = rows.mean(axis=1)
            guides[name] = guide
            locations = np.repeat([[0, 0], [1, 0], [1, 1]], 2, axis=0)
            joints, indices, weights = guide_skin_influences(
                guide, 'head', paths[name], locations)
            self.assertEqual(joints, ['head', *paths[name]])
            other = 'right' if name == 'left' else 'left'
            self.assertTrue(set(paths[name]).isdisjoint(paths[other]))
            self.assertFalse(set(joints) & set(paths[other]))
            self.assertEqual(indices.shape, (6, 4))
            self.assertTrue(np.isfinite(weights).all())
            np.testing.assert_allclose(weights.sum(axis=1), 1.0, rtol=0, atol=1e-12)
            dense = np.zeros((len(mesh.positions), len(joints)))
            for row in range(len(mesh.positions)):
                np.add.at(dense[row], indices[row], weights[row])
            np.testing.assert_allclose(dense[:2, 0], 1.0, atol=1e-12)
            np.testing.assert_allclose(dense[:2, 1:], 0.0, atol=1e-12)
            np.testing.assert_allclose(dense[-2:, -1], 1.0, atol=1e-12)
            np.testing.assert_allclose(dense[-2:, :-1], 0.0, atol=1e-12)
            bound[name] = (joints, indices, weights, dense)

        # The shared head branches into two independent, ordered node paths.
        document = {'nodes': [
            {'children': [1, 4]}, {'children': [2]}, {'children': [3]}, {},
            {'children': [5]}, {'children': [6]}, {},
        ]}
        springs = [
            {'name': 'left hair', 'joints': [{'node': n} for n in [1, 2, 3]]},
            {'name': 'right hair', 'joints': [{'node': n} for n in [4, 5, 6]]},
        ]
        extension = build_springbone(document, [], [], springs)
        spring_paths = [[j['node'] for j in spring['joints']]
                        for spring in extension['springs']]
        self.assertEqual(spring_paths, [[1, 2, 3], [4, 5, 6]])
        self.assertTrue(set(spring_paths[0]).isdisjoint(spring_paths[1]))
        self.assertNotEqual(extension['springs'][0]['joints'][-1]['node'],
                            extension['springs'][1]['joints'][-1]['node'])
        bad = [dict(springs[0]), {'name': 'right hair',
                                  'joints': [{'node': 4}, {'node': 6}, {'node': 5}]}]
        with self.assertRaisesRegex(ValueError, 'ancestry'):
            build_springbone(document, [], [], bad)

        # Both clumps share the head's short moving-root sequence, while their
        # independently curved rest segments and spring chains stay distinct.
        head_motion = np.array([[0.0, 0.0, 0.0], [0.06, 0.0, 0.02],
                                [0.11, 0.03, 0.0]])
        simulations = {}
        for name, guide in guides.items():
            rest = np.diff(guide, axis=0)
            roots = guide[0] + head_motion
            samples = solve_chain(roots, rest, fps=30, substeps=2, stiffness=12.0,
                                  drag=0.5, damping=1.0, max_angle_rad=1.2,
                                  gravity=(0.0, 0.0, 0.0))
            self.assertTrue(np.isfinite(samples).all())
            np.testing.assert_allclose(samples[:, 0], roots, rtol=0, atol=0)
            np.testing.assert_allclose(np.linalg.norm(np.diff(samples, axis=1), axis=2),
                                       np.broadcast_to(np.linalg.norm(rest, axis=1),
                                                       (len(roots), len(rest))),
                                       rtol=0, atol=1e-10)
            simulations[name] = samples

        def apply_weighted_displacement(name, frame, external_deltas=None):
            joints, indices, weights, dense = bound[name]
            # Evaluate all possible branch deltas through the same skinning
            # operation, remapping this card's actual influences into it.
            joint_delta = {
                joint: np.zeros(3) for joint in all_joints
            }
            for station, joint in enumerate(joints):
                joint_delta[joint] = simulations[name][frame, station] - guides[name][station]
            if external_deltas:
                joint_delta.update(external_deltas)
            joint_delta = np.asarray([joint_delta[joint] for joint in all_joints])
            global_indices = np.asarray([
                [all_joint_indices[joints[index]] for index in row]
                for row in indices
            ])
            row_delta = np.sum(joint_delta[global_indices] * weights[:, :, None], axis=1)
            return meshes[name].positions + row_delta, row_delta, dense

        moved = {name: apply_weighted_displacement(name, 2) for name in meshes}
        for name in meshes:
            output, displacement, dense = moved[name]
            self.assertTrue(np.isfinite(output).all())
            self.assertGreater(np.linalg.norm(displacement[-1]), 1e-3)
            np.testing.assert_allclose(displacement[:2],
                                       np.broadcast_to(head_motion[2], (2, 3)), atol=1e-12)
            np.testing.assert_allclose(displacement[-2:],
                                       np.broadcast_to(simulations[name][2, -1] - guides[name][-1],
                                                       (2, 3)), atol=1e-12)
            other = 'right' if name == 'left' else 'left'
            foreign = {joint: np.array([0.0, 10.0, -7.0]) for joint in paths[other]}
            foreign_output, foreign_displacement, _ = apply_weighted_displacement(
                name, 2, foreign)
            np.testing.assert_array_equal(foreign_output, output)
            np.testing.assert_array_equal(foreign_displacement, displacement)
            self.assertEqual(dense.shape, (len(meshes[name].positions), 3))


if __name__ == '__main__':
    unittest.main()
