"""Independent acceptance checks for bridge receipt matrices and profile binding."""
import copy
import hashlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from asset_contracts import hash_object
from bridge_2d3d_contracts import validate_receipt
from profile_spec import validate_profile


class BridgeReceiptMatrixAcceptance(unittest.TestCase):
    def setUp(self):
        self.profile = validate_profile({
            'schema_version': 1, 'id': 'matrix-oracle',
            'layout': {'columns': 3, 'cell_width': 192, 'cell_height': 208},
            'states': [
                {'id': 'idle', 'frames': 2, 'durations': [100, 200], 'purpose': 'rest'},
                {'id': 'jump', 'frames': 3, 'durations': [50, 75, 100], 'purpose': 'jump'},
            ],
        })
        self.request = {
            'schema_version': 1, 'kind': 'bridge-3d-to-2d-spec',
            'source': {'kind': 'RigAsset', 'sha256': 'a' * 64, 'derived_from_3d': True},
            'profile_sha256': hash_object(self.profile),
            'clips': {'idle': 'rest', 'jump': 'leap'},
            'camera': {'azimuth_degrees': 45, 'elevation_degrees': 15},
            'margin': 0.1, 'supersample': 2, 'resampling': 'lanczos',
        }
        self.receipt = {
            'schema_version': 1, 'kind': 'bridge-sprite-sheet-receipt',
            'request_sha256': hash_object(self.request),
            'source': copy.deepcopy(self.request['source']),
            'view_matrix': [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            'viewport': [0, 0, 192, 208], 'rows': [],
        }
        for state in self.profile['states']:
            timestamp = 0
            frames = []
            for index, duration in enumerate(state['durations']):
                frames.append({'index': index, 'time_ms': timestamp,
                               'sha256': hashlib.sha256(f"{state['id']}{index}".encode()).hexdigest()})
                timestamp += duration
            self.receipt['rows'].append({
                'state': state['id'], 'clip': self.request['clips'][state['id']], 'frames': frames,
            })

    @staticmethod
    def determinant3(matrix):
        """Independent scalar determinant oracle for the upper-left 3x3."""
        a, b, c = (row[:3] for row in matrix[:3])
        return (a[0] * (b[1] * c[2] - b[2] * c[1])
                - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))

    def validate(self, receipt, profile=None):
        return validate_receipt(receipt, self.request, profile or self.profile, {'rest', 'leap'})

    def assert_z_rotation_basis(self, matrix):
        for column, expected in enumerate(((0, 1, 0), (-1, 0, 0), (0, 0, 1))):
            self.assertEqual(tuple(matrix[row][column] for row in range(3)), expected)

    def test_basis_oracle_rejects_rotation_with_same_row_sums(self):
        other_rotation = [
            [0, 0, -1, 3],
            [0, 1, 0, -2],
            [1, 0, 0, 5],
            [0, 0, 0, 1],
        ]
        candidate = copy.deepcopy(self.receipt)
        candidate['view_matrix'] = other_rotation
        self.assertIs(self.validate(candidate), candidate)
        self.assertAlmostEqual(self.determinant3(other_rotation), 1.0)
        self.assertEqual([sum(row[:3]) for row in other_rotation[:3]], [-1, 1, 1])
        with self.assertRaises(AssertionError):
            self.assert_z_rotation_basis(other_rotation)

    def test_rotation_translation_and_invalid_matrices_with_unchanged_bindings(self):
        # +90 degrees about Z maps x to y, y to -x; translation is (3, -2, 5).
        rotation_translation = [
            [0, -1, 0, 3],
            [1,  0, 0, -2],
            [0,  0, 1, 5],
            [0,  0, 0, 1],
        ]
        cases = [
            ('valid-rotation-translation', rotation_translation, True),
            ('reflection', [[-1, 0, 0, 3], [0, 1, 0, -2], [0, 0, 1, 5], [0, 0, 0, 1]], False),
            ('scaled-axis', [[2, 0, 0, 3], [0, 1, 0, -2], [0, 0, 1, 5], [0, 0, 0, 1]], False),
            ('non-affine-last-row', [[0, -1, 0, 3], [1, 0, 0, -2], [0, 0, 1, 5], [0.01, 0, 0, 1]], False),
        ]
        original = copy.deepcopy(self.receipt)
        for name, matrix, accepted in cases:
            with self.subTest(matrix_case=name):
                candidate = copy.deepcopy(original)
                candidate['view_matrix'] = matrix
                # The matrix is the only changed receipt field in every case.
                self.assertEqual(candidate['request_sha256'], original['request_sha256'])
                self.assertEqual(candidate['viewport'], [0, 0, 192, 208])
                self.assertEqual([r['clip'] for r in candidate['rows']], ['rest', 'leap'])
                self.assertEqual(candidate['rows'], original['rows'])
                if name == 'valid-rotation-translation':
                    self.assertAlmostEqual(self.determinant3(matrix), 1.0)
                    # Verify the transformed basis and translation numerically, independently.
                    self.assert_z_rotation_basis(matrix)
                    self.assertEqual([matrix[r][3] for r in range(3)], [3, -2, 5])
                elif name == 'reflection':
                    self.assertAlmostEqual(self.determinant3(matrix), -1.0)
                elif name == 'scaled-axis':
                    self.assertAlmostEqual(self.determinant3(matrix), 2.0)
                if accepted:
                    self.assertIs(self.validate(candidate), candidate)
                else:
                    with self.assertRaises(ValueError):
                        self.validate(candidate)
                # Each mutation remains isolated: the untouched original is valid.
                self.assertIs(self.validate(original), original)

    def test_normalized_profile_change_rejects_old_request(self):
        changed = copy.deepcopy(self.profile)
        changed['states'][0]['durations'][0] += 1
        changed = validate_profile(changed)
        self.assertNotEqual(hash_object(changed), self.request['profile_sha256'])
        with self.assertRaisesRegex(ValueError, 'profile hash'):
            self.validate(copy.deepcopy(self.receipt), changed)
        self.assertIs(self.validate(self.receipt), self.receipt)


if __name__ == '__main__':
    unittest.main()
