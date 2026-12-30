"""In-memory Cryptomatte identifier coverage; no EXR or native capture."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_alpha import composite
from cinematics3d_contracts import default_effect
from cinematics3d_cryptomatte import select_cryptomatte
from rig_errors import RigError


def fixture(manifest, *, invert=False):
    raw = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode('utf-8')
    effect = default_effect('cryptomatte-select', 'selection')
    effect['operation']['parameters']['invert'] = invert
    effect['inputs'] = [dict(id='crypto-manifest', version='1.0.0',
                             kind='cryptomatte-manifest', path='crypto-manifest.json',
                             sha256=hashlib.sha256(raw).hexdigest())]
    return effect, raw


def id_channel(*bits):
    return np.asarray(bits, dtype=np.uint32).view(np.float32)


def rank(ids, coverages):
    return dict(id0=id_channel(*ids), coverage0=np.asarray(coverages, dtype=np.float32),
                id1=id_channel(*([0] * len(ids))), coverage1=np.zeros(len(ids), dtype=np.float32))


class CryptomatteSelectTests(unittest.TestCase):
    def setUp(self):
        # Exact IEEE-754 bit patterns are the manifest identities.
        self.bits = {'A': '3f800000', 'B': '3f800001', 'C': '40000000'}
        self.effect, self.raw = fixture(self.bits)

    def test_fractional_edge_across_layers_and_duplicate_name(self):
        # A and B share an antialiased edge in each supplied layer. Coverage
        # adds across ranks/layers, while a repeated requested name is counted once.
        layers = [dict(id0=id_channel(0x3f800000, 0), coverage0=np.asarray([.25, 0], dtype=np.float32),
                       id1=id_channel(0x3f800001, 0), coverage1=np.asarray([.25, 0], dtype=np.float32))
                  for _ in range(2)]
        result = select_cryptomatte(self.effect, layers, self.raw, ['A', 'B', 'A'])
        np.testing.assert_array_equal(result, [1.0, 0.0])
        only_a = select_cryptomatte(self.effect, layers, self.raw, ['A', 'A'])
        np.testing.assert_array_equal(only_a, [.5, 0.0])

    def test_identifiers_use_exact_float_bits(self):
        # Adjacent float32 values compare approximately equal under loose
        # tolerances, but only the exact manifest identifier is selected.
        result = select_cryptomatte(self.effect,
                                    [rank([0x3f800000, 0x3f800001], [.4, .6])],
                                    self.raw, ['A'])
        np.testing.assert_allclose(result, [.4, 0.0], rtol=0, atol=1e-7)

    def test_background_and_inversion_are_applied_once(self):
        effect, raw = fixture(self.bits, invert=True)
        result = select_cryptomatte(effect,
                                    [rank([0x3f800000, 0, 0x40000000], [.5, 0, 1])],
                                    raw, ['A'])
        np.testing.assert_array_equal(result, [.5, 1.0, 1.0])

    def test_changed_manifest_bytes_fail_hash_binding(self):
        changed = json.dumps(self.bits, indent=1).encode('utf-8')
        with self.assertRaises(RigError):
            select_cryptomatte(self.effect, [rank([0x3f800000], [.5])], changed, ['A'])

    def test_unknown_name_is_rejected(self):
        with self.assertRaises(RigError):
            select_cryptomatte(self.effect, [rank([0x3f800000], [.5])], self.raw, ['missing'])

    def test_malformed_channel_layouts_are_rejected(self):
        good = rank([0x3f800000], [.5])
        bad = dict(good)
        bad['coverage1'] = np.zeros(2, dtype=np.float32)
        with self.assertRaises(RigError):
            select_cryptomatte(self.effect, [bad], self.raw, ['A'])
        bad = dict(good)
        bad['id0'] = bad['id0'].astype(np.float64)
        with self.assertRaises(RigError):
            select_cryptomatte(self.effect, [bad], self.raw, ['A'])
        bad = dict(reversed(list(good.items())))
        with self.assertRaises(RigError):
            select_cryptomatte(self.effect, [bad], self.raw, ['A'])

    def test_impossible_coverage_total_is_rejected(self):
        layers = [dict(id0=id_channel(0x3f800000), coverage0=np.asarray([.75], dtype=np.float32),
                       id1=id_channel(0x3f800000), coverage1=np.asarray([.75], dtype=np.float32))]
        with self.assertRaises(RigError):
            select_cryptomatte(self.effect, layers, self.raw, ['A'])

    def test_selected_edge_composites_over_contrasting_plate(self):
        matte = select_cryptomatte(self.effect,
                                   [rank([0x3f800000, 0x3f800000, 0], [0, .25, 0])],
                                   self.raw, ['A'])
        effect = default_effect('alpha-composite', 'plate')
        foreground = [[[1, 0, 0, 1]] * 3]
        background = [[[0, 0, 1, 1]] * 3]
        result = composite(foreground, background, [matte.tolist()], effect,
                           alpha='straight', output_alpha='straight')
        self.assertEqual(result[0][0], [0, 0, 1, 1])
        self.assertEqual(result[0][1], [.25, 0, .75, 1])
        self.assertEqual(result[0][2], [0, 0, 1, 1])


if __name__ == '__main__':
    unittest.main()
