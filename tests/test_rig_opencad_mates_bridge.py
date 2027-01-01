"""Compilation of solved flange and shaft mates into CAD kinematics."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cad_kinematics_contracts as cad
import opencad_mates_bridge as bridge
import opencad_mates_solver as solver
from cad_kinematics_rig import compile_revolute_constraints
from rig_errors import RigError
from rig_skeleton import skeleton_from_heads


def fixture():
    datum_sets = [
        {'schema_version': 1, 'kind': 'cad-datum-set', 'part_id': part, 'datums': [
            {'id': 'axis', 'type': 'axis', 'point_m': [0, 0, 0], 'direction': [0, 0, 1]},
            {'id': 'face', 'type': 'plane', 'point_m': [0, 0, 0], 'direction': [0, 0, 1]},
        ]} for part in ('flange', 'shaft')]
    graph = {'schema_version': 1, 'kind': 'cad-mate-graph', 'grounded_part_id': 'flange', 'mates': [
        {'type': 'concentric', 'part_a': 'flange', 'datum_a': 'axis', 'part_b': 'shaft', 'datum_b': 'axis'},
        {'type': 'coplanar', 'part_a': 'flange', 'datum_a': 'face', 'part_b': 'shaft', 'datum_b': 'face', 'offset_m': 0},
    ]}
    transforms = {
        'flange': {'translation': [1.2, -0.4, 0.7], 'quaternion': [0, 0, 0, 1]},
        'shaft': {'translation': [1.24, -0.37, 0.83], 'quaternion': [0, 0, 0, 1]},
    }
    metadata = {
        'flange': {'name': 'Flange', 'source': {'format': 'STEP', 'sha256': 'a' * 64},
                   'mass_kg': 2, 'center_of_mass_m': [0, 0, 0]},
        'shaft': {'name': 'Shaft', 'source': {'format': 'STEP', 'sha256': 'b' * 64},
                  'mass_kg': 1, 'center_of_mass_m': [0, 0, 0]},
    }
    return datum_sets, graph, transforms, metadata


def multiply_quaternions(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [aw*bx + ax*bw + ay*bz - az*by,
            aw*by - ax*bz + ay*bw + az*bx,
            aw*bz + ax*by - ay*bx + az*bw,
            aw*bw - ax*bx - ay*by - az*bz]


class OpenCadMatesBridgeTests(unittest.TestCase):
    def compile(self):
        datum_sets, graph, transforms, metadata = fixture()
        solved = solver.solve_mates(graph, datum_sets, transforms)
        result = bridge.compile_solved_mates(
            graph, datum_sets, solved, assembly_id='flange-assembly', assembly_name='Flange assembly',
            link_metadata=metadata,
            provenance={'source': 'procedural-fixture', 'reference': 'translated rotated fixture', 'confidence': 1.0},
            joint_limits={'angular_rad': [-0.8, 0.8]},
        )
        return datum_sets, graph, solved, result

    def test_solved_rotated_fixture_compiles_to_valid_revolute_and_rig_hinge(self):
        datum_sets, graph, solved, assembly = self.compile()
        self.assertEqual(solved['diagnostic'], 'CONVERGED')
        self.assertEqual(assembly['links'][0]['id'], 'flange')
        self.assertEqual(assembly['joints'][0]['type'], 'revolute')
        self.assertEqual(assembly['joints'][0]['parent'], 'flange')
        self.assertEqual(assembly['joints'][0]['child'], 'shaft')
        self.assertEqual(assembly['joints'][0]['limits'], {'angular_rad': [-0.8, 0.8]})
        cad.validate_contract(assembly, 'cad-assembly')

        skeleton = skeleton_from_heads([
            {'id': 'root', 'role': 'root', 'parent': None, 'head': [0, 0, 0], 'tail': [1, 0, 0]},
            {'id': 'shaft', 'role': 'arm', 'parent': 'root', 'head': [0, 0, 0], 'tail': [0, 1, 0]},
        ])
        constraints = compile_revolute_constraints(assembly, skeleton, {'flange': 'root', 'shaft': 'shaft'})
        self.assertEqual(next(c for c in constraints if c['type'] == 'hinge')['id'], assembly['joints'][0]['id'])

    def test_spin_preserves_both_mates_and_axial_shift_breaks_coplanar(self):
        datum_sets, graph, solved, _ = self.compile()
        poses = deepcopy(solved['transforms'])
        original_details = solver.mate_residuals(graph, datum_sets, poses)[1]
        spin = [0, 0, np.sin(0.37), np.cos(0.37)]
        poses['shaft']['quaternion'] = multiply_quaternions(spin, poses['shaft']['quaternion'])
        _, spin_details = solver.mate_residuals(graph, datum_sets, poses)
        for before, after in zip(original_details, spin_details):
            self.assertAlmostEqual(before['position_m'], after['position_m'], places=8)
            self.assertAlmostEqual(before['angle_rad'], after['angle_rad'], places=8)
        poses['shaft']['translation'][2] += 0.02
        _, shifted_details = solver.mate_residuals(graph, datum_sets, poses)
        self.assertLess(shifted_details[0]['position_m'], 1e-6)
        self.assertGreater(shifted_details[1]['position_m'], 0.01)

    def test_offset_child_datum_preserves_solved_origin_and_rejects_unrepresentable_poses(self):
        datum_sets, graph, transforms, metadata = fixture()
        for datum in datum_sets[1]['datums']:
            datum['point_m'] = [0, 0, 0.5]
        transforms['shaft'] = {'translation': [1.2, -0.4, 0.2], 'quaternion': [0, 0, 0, 1]}
        kwargs = dict(assembly_id='x', assembly_name='x', link_metadata=metadata,
                      provenance={'source': 'procedural-fixture', 'reference': 'offset', 'confidence': 1},
                      joint_limits={'angular_rad': [-1, 1]})
        solved = solver.solve_mates(graph, datum_sets, transforms)
        assembly = bridge.compile_solved_mates(graph, datum_sets, solved, **kwargs)
        joint = assembly['joints'][0]
        np.testing.assert_allclose(joint['origin_m'], [0, 0, -0.5], atol=1e-7)
        np.testing.assert_allclose(joint['axis'], [0, 0, 1], atol=1e-7)
        np.testing.assert_allclose(np.array(transforms['flange']['translation']) + joint['origin_m'],
                                   solved['transforms']['shaft']['translation'], atol=1e-7)
        skeleton = skeleton_from_heads([
            {'id': 'root', 'role': 'root', 'parent': None, 'head': [0, 0, 0], 'tail': [1, 0, 0]},
            {'id': 'shaft', 'role': 'arm', 'parent': 'root', 'head': [0, 0, -0.5], 'tail': [0, 1, -0.5]},
        ])
        compile_revolute_constraints(assembly, skeleton, {'flange': 'root', 'shaft': 'shaft'})

        # A lateral offset can satisfy both mates but cannot be a joint pivot.
        lateral = deepcopy(datum_sets)
        for datum in lateral[1]['datums']:
            datum['point_m'] = [0.1, 0, 0.5]
        poses = deepcopy(transforms)
        poses['shaft']['translation'][0] -= 0.1
        lateral_solved = solver.solve_mates(graph, lateral, poses)
        self.assertEqual(lateral_solved['diagnostic'], 'CONVERGED')
        with self.assertRaisesRegex(RigError, 'Child origin must lie'):
            bridge.compile_solved_mates(graph, lateral, lateral_solved, **kwargs)

        # A free spin is also a valid solve, but the contract has no rest rotation.
        spun = deepcopy(transforms)
        spun['shaft']['quaternion'] = [0, 0, np.sin(0.2), np.cos(0.2)]
        spun_solved = solver.solve_mates(graph, datum_sets, spun)
        self.assertEqual(spun_solved['diagnostic'], 'CONVERGED')
        with self.assertRaisesRegex(RigError, 'rest orientation'):
            bridge.compile_solved_mates(graph, datum_sets, spun_solved, **kwargs)

    def test_rejects_unsolved_pose_incompatible_normals_and_missing_metadata(self):
        datum_sets, graph, transforms, metadata = fixture()
        solved = solver.solve_mates(graph, datum_sets, transforms)
        kwargs = dict(assembly_id='x', assembly_name='x', link_metadata=metadata,
                      provenance={'source': 'procedural-fixture', 'reference': 'fixture', 'confidence': 1},
                      joint_limits={'angular_rad': [-1, 1]})
        bad = deepcopy(solved); bad['diagnostic'] = 'ITERATION_LIMIT'
        with self.assertRaises((RigError, ValueError)):
            bridge.compile_solved_mates(graph, datum_sets, bad, **kwargs)
        badsets = deepcopy(datum_sets); badsets[1]['datums'][0]['direction'] = [0, 1, 0]
        with self.assertRaises((RigError, ValueError)):
            bridge.compile_solved_mates(graph, badsets, solved, **kwargs)
        incomplete = deepcopy(metadata); del incomplete['shaft']
        with self.assertRaises((RigError, ValueError)):
            bridge.compile_solved_mates(graph, datum_sets, solved, **(kwargs | {'link_metadata': incomplete}))


if __name__ == '__main__':
    unittest.main()
