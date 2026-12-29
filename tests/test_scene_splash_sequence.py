"""Focused validation coverage for complete particle splash frame sequences."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from vfx_volumetrics_contracts import validate_contract


def splash(velocity_export='per-particle'):
    frames = [
        dict(frame=3, points=[[0, 0, 0], [1, 0, 0]], radii=[0.2, 0.3]),
        dict(frame=4, points=[], radii=[]),
        dict(frame=8, points=[[0, 1, 0]], radii=[0.4]),
    ]
    if velocity_export == 'per-particle':
        frames[0]['velocities'] = [[1, 0, 0], [0, 1, 0]]
        frames[1]['velocities'] = []
        frames[2]['velocities'] = [[0, 0, 1]]
    return dict(schema_version=1, kind='particle-splash-cache', iso_level=0.5,
                velocity_export=velocity_export, frames=frames)


class SplashSequence(unittest.TestCase):
    def test_valid_three_frame_sequences_are_preserved(self):
        for mode in ('per-particle', 'none'):
            with self.subTest(velocity_export=mode):
                record = splash(mode)
                supplied = copy.deepcopy(record)
                self.assertIs(validate_contract(record), record)
                self.assertEqual(record, supplied)

    def test_sequence_semantic_errors_report_frame_asset(self):
        cases = [
            ('repeated frame', 'per-particle', 1, 'frame', 3, '/frames/1/frame'),
            ('descending frame', 'per-particle', 2, 'frame', 2, '/frames/2/frame'),
            ('missing velocity', 'per-particle', 0, 'velocities', None, '/frames/0/velocities'),
            ('velocity in none mode', 'none', 0, 'velocities', [[1, 0, 0], [0, 1, 0]], '/frames/0/velocities'),
            ('point radius mismatch', 'per-particle', 0, 'radii', [0.2], '/frames/0/radii'),
        ]
        for label, mode, frame_index, field, value, asset in cases:
            with self.subTest(case=label):
                record = splash(mode)
                if value is None:
                    record['frames'][frame_index].pop(field)
                else:
                    if label == 'repeated frame':
                        value = record['frames'][0]['frame']
                    record['frames'][frame_index][field] = value
                with self.assertRaises(RigError) as caught:
                    validate_contract(record)
                self.assertEqual(caught.exception.report['asset'], asset)


if __name__ == '__main__':
    unittest.main()
