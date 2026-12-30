import array
import pathlib
import struct
import sys
import unittest
from collections.abc import Mapping
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
import cinematics3d_pass_admission as admission
from test_rig_cinematics3d_memory import render


def half(*values):
    return np.array(values, dtype=np.float16)


def buffer(kind, channels, width=2, height=1):
    return {'kind': kind, 'width': width, 'height': height, 'camera': 'camera',
            'frame': 4, 'view_layer': 'main', 'channels': channels}


class PassAdmissionTests(unittest.TestCase):
    def test_half_fixture_exports_float16_samples(self):
        view = memoryview(half(-3, 0, 1))
        self.assertEqual(view.format, 'e')
        self.assertEqual(view.itemsize, 2)
        self.assertEqual(view.nbytes, 6)
        self.assertEqual(struct.unpack('3e', view.tobytes()), (-3.0, 0.0, 1.0))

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

    def test_identity_and_visibility_rejected_before_validation(self):
        for field, value in [('frame', 5), ('camera', 'other'), ('view_layer', 'other'),
                             ('frame', True), ('camera', ''), ('view_layer', '')]:
            with self.subTest(field=field, value=value):
                layout, buffers = self.fixture()
                buffers['motion'][field] = value
                with patch.object(admission, 'validate_passes') as spy:
                    with self.assertRaises(ValueError):
                        admission.admit_passes(render(2, 1), layout, buffers, budget_bytes=100000)
                    spy.assert_not_called()
        layout, buffers = self.fixture()
        with patch.object(admission, 'validate_passes') as spy:
            with self.assertRaises(ValueError):
                admission.admit_passes(render(2, 1), layout, buffers,
                                       budget_bytes=100000, visibility='beauty')
            spy.assert_not_called()

    def test_duplicate_identical_passes_are_counted_in_estimator(self):
        layout = {'first': ('matte', ('M',)), 'second': ('matte', ('M',))}
        buffers = {name: buffer('matte', {'M': array.array('f', [1, 0])}) for name in layout}
        with patch.object(admission, 'estimate_memory', wraps=admission.estimate_memory) as spy:
            admission.admit_passes(render(2, 1), layout, buffers, budget_bytes=528)
        self.assertEqual(spy.call_args.args[1],
                         [{'type': 'matte', 'count': 2, 'bytes_per_component': 4}])
        self.assertEqual(spy.call_args.kwargs['budget_bytes'], 16)

    def test_changing_buffer_mapping_cannot_replace_admitted_views(self):
        small = buffer('scalar', {'V': array.array('f', [7])}, 1, 1)
        large = buffer('scalar', {'V': array.array('f', [9] * 10000)}, 100, 100)
        class ChangingMapping(Mapping):
            def __init__(self):
                self.reads = 0
            def __iter__(self):
                return iter(('value',))
            def __len__(self):
                return 1
            def __getitem__(self, key):
                if key != 'value':
                    raise KeyError(key)
                self.reads += 1
                return small if self.reads <= 2 else large
        buffers = ChangingMapping()
        result = admission.admit_passes(render(1, 1), {'value': ('scalar', ('V',))},
                                        buffers, budget_bytes=132)
        self.assertEqual(result['value']['V'], (7.0,))
        self.assertEqual(buffers.reads, 1)

    def test_reference_excludes_result_mappings_from_allowance(self):
        text = (pathlib.Path(__file__).resolve().parents[1] /
                'references/cinematics3d-contracts.md').read_text()
        self.assertIn('allowance excludes the outer and per-pass dictionaries', text)

    def test_over_budget_never_invokes_validator(self):
        layout, buffers = self.fixture()
        with patch.object(admission, 'validate_passes', side_effect=AssertionError('called')) as spy:
            with self.assertRaises(ValueError):
                admission.admit_passes(render(2, 1), layout, buffers, budget_bytes=1)
            spy.assert_not_called()


if __name__ == '__main__':
    unittest.main()
