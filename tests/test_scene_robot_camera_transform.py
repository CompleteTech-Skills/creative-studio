"""Offline regression tests for synthetic dataset camera transforms."""
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import robotics_sim_contracts as contracts


def dataset(extrinsics):
    return {
        'schema_version': 1,
        'kind': 'synthetic-dataset-spec',
        'coordinate_units': 'meter',
        'camera': {
            'intrinsics': {
                'width': 640,
                'height': 480,
                'fx': 500,
                'fy': 510,
                'cx': 320,
                'cy': 240,
            },
            'extrinsics': extrinsics,
        },
        'modalities': ['rgb', 'depth_m_f32', 'semantic_mask'],
        'randomization': {'lighting': [0.2, 0.8], 'camera_distance_m': [1, 3]},
    }


class CameraTransformTest(unittest.TestCase):
    def test_accepts_nontrivial_proper_rotation_without_mutation(self):
        record = dataset([
            [0, -1, 0, 4],
            [1, 0, 0, -2],
            [0, 0, 1, 7],
            [0, 0, 0, 1],
        ])
        original = copy.deepcopy(record)

        self.assertIsNone(contracts.validate(record))
        self.assertEqual(record, original)

    def test_rejects_invalid_extrinsics_and_randomization_bounds(self):
        valid = [
            [0, -1, 0, 4],
            [1, 0, 0, -2],
            [0, 0, 1, 7],
            [0, 0, 0, 1],
        ]
        cases = []

        reflection = copy.deepcopy(valid)
        reflection[0][0] = -1
        reflection[0][1] = 0
        reflection[1][0] = 0
        reflection[1][1] = 1
        cases.append(('reflection', dataset(reflection)))

        scaled_axis = copy.deepcopy(valid)
        scaled_axis[0][1] = -2
        cases.append(('scaled axis', dataset(scaled_axis)))

        nonhomogeneous = copy.deepcopy(valid)
        nonhomogeneous[3][0] = 0.25
        cases.append(('nonhomogeneous last row', dataset(nonhomogeneous)))

        reversed_bounds = dataset(copy.deepcopy(valid))
        reversed_bounds['randomization']['lighting'] = [0.8, 0.2]
        cases.append(('reversed randomization bounds', reversed_bounds))

        for label, record in cases:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    contracts.validate(record)

    def test_accepts_translated_identity_and_equal_randomization_endpoints(self):
        record = dataset([
            [1, 0, 0, -3],
            [0, 1, 0, 5],
            [0, 0, 1, 9],
            [0, 0, 0, 1],
        ])
        record['randomization']['lighting'] = [0.5, 0.5]
        record['randomization']['camera_distance_m'] = [2, 2]
        original = copy.deepcopy(record)

        self.assertIsNone(contracts.validate(record))
        self.assertEqual(record, original)


if __name__ == '__main__':
    unittest.main()
