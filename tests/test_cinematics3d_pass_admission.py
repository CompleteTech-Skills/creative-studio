import array
import pathlib
import struct
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
import cinematics3d_pass_admission as admission
from test_rig_cinematics3d_memory import render


def half(*values):
    return memoryview(struct.pack(str(len(values)) + 'e', *values)).cast('e')


def buffer(kind, channels, width=2, height=1):
    return {'kind': kind, 'width': width, 'height': height, 'camera': 'camera',
            'frame': 4, 'view_layer': 'main', 'channels': channels}


class PassAdmissionTests(unittest.TestCase):
    def fixture(self):
        layout = {'beauty': ('rgba', ('R', 'G', 'B', 'A')),
                  'motion': ('vector', ('X', 'Y'))}
        buffers = {
            'beauty': buffer('rgba', {'R': array.array('f', [4, 0]),
                'G': array.array('f', [0, 0]), 'B': array.array('f', [0, 0]),
                'A': half(1, 1)}),
            'motion': buffer('vector', {'X': half(-3, 0),
                                        'Y': array.array('f', [2, 0])}),
        }
        return layout, buffers

    def test_exact_payload_budget_and_one_byte_under(self):
        layout, buffers = self.fixture()
        # Input payload is 40 bytes; 12 returned samples each use the 128-byte
        # detached-output allowance, for an admission bound of 1576 bytes.
        result = admission.admit_passes(render(2, 1), layout, buffers, budget_bytes=1576)
        self.assertEqual(result['beauty']['R'], (4.0, 0.0))
        self.assertEqual(result['motion']['X'], (-3.0, 0.0))
        with self.assertRaises(ValueError):
            admission.admit_passes(render(2, 1), layout, buffers, budget_bytes=1575)

    def test_metadata_mismatch_and_malformed_layout_rejected(self):
        layout, buffers = self.fixture()
        buffers['motion']['width'] = 1
        with self.assertRaises(ValueError):
            admission.admit_passes(render(2, 1), layout, buffers, budget_bytes=1000)
        layout, buffers = self.fixture()
        with self.assertRaises(ValueError):
            admission.admit_passes(render(2, 1), {'beauty': ('rgba', ('R', 'G', 'B'))},
                                   {'beauty': buffers['beauty']}, budget_bytes=1000)
        layout, buffers = self.fixture()
        layout['bad'] = ('cryptomatte', ('id',))
        buffers['bad'] = buffer('cryptomatte', {'id': array.array('f', [0, 0])})
        with self.assertRaises(ValueError):
            admission.admit_passes(render(2, 1), layout, buffers, budget_bytes=10000)

    def test_homogeneous_layout_cross_checks_existing_estimator(self):
        layout = {'mask': ('matte', ('coverage',))}
        buffers = {'mask': buffer('matte', {'coverage': array.array('f', [1, 0])})}
        with patch.object(admission, 'estimate_memory', wraps=admission.estimate_memory) as estimate:
            result = admission.admit_passes(render(2, 1), layout, buffers, budget_bytes=264)
        self.assertEqual(result['mask']['coverage'], (1.0, 0.0))
        estimate.assert_called_once()

    def test_over_budget_never_invokes_validator(self):
        layout, buffers = self.fixture()
        with patch.object(admission, 'validate_passes', side_effect=AssertionError('called')) as spy:
            with self.assertRaises(ValueError):
                admission.admit_passes(render(2, 1), layout, buffers, budget_bytes=1)
            spy.assert_not_called()


if __name__ == '__main__':
    unittest.main()
