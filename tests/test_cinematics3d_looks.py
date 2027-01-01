"""Reusable local cinematic looks and sample previews."""
from pathlib import Path
from hashlib import sha256
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_looks import noir, dreamy, preview
from cinematics3d_presets import preview as vintage_preview, vintage_grain
from cinematics3d_contracts import canonical_bytes, default_effect, validate_document
from rig_errors import RigError, decode_json


class CinematicLookTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((9, 9, 4), dtype=np.float64)
        self.image[..., 3] = 1.0
        self.image[4, 4] = (4.0, 2.0, 0.5, 1.0)

    def test_documents_are_deterministic_and_noir_is_grayscale(self):
        docs = noir()
        self.assertEqual(docs, noir())
        result = preview(docs, self.image)
        np.testing.assert_array_equal(result['original'], self.image)
        repeated = preview(docs, self.image)
        np.testing.assert_array_equal(result['original'], repeated['original'])
        np.testing.assert_array_equal(result['pixels'], repeated['pixels'])
        self.assertEqual(result['effective_settings'], repeated['effective_settings'])
        self.assertEqual(result['admission'], repeated['admission'])
        self.assertEqual(result['preview'], repeated['preview'])
        self.assertEqual(result['rendered'], repeated['rendered'])
        rgb = result['pixels'][4, 4, :3]
        self.assertEqual(rgb[0], rgb[1])
        self.assertEqual(rgb[1], rgb[2])
        self.assertTrue(np.any(result['pixels'][4, 4, :3] != self.image[4, 4, :3]))
        self.assertTrue(result['effective_settings'])
        self.assertFalse(result['admission']['executed'])
        self.assertEqual(result['admission']['effects'][0]['status'], 'unavailable')
        self.assertFalse(result['admission']['admitted'])

    def test_dreamy_glow_spreads_from_bright_patch(self):
        result = preview(dreamy(threshold=1, radius_pixels=2), self.image)
        self.assertGreater(result['pixels'][4, 5, 0], self.image[4, 5, 0])
        self.assertTrue(np.any(result['pixels'][4, 5, :3] != self.image[4, 5, :3]))

    def test_bypass_returns_original_samples(self):
        for documents in (noir(bypass=True), dreamy(bypass=True)):
            with self.subTest(preset=documents):
                result = preview(documents, self.image)
                np.testing.assert_array_equal(result['pixels'], self.image)
                self.assertEqual(result['original'].shape, self.image.shape)
                self.assertFalse(result['rendered'])

    def test_tampered_references_and_unavailable_operations_fail(self):
        docs = dreamy()
        changed = dict(docs)
        path = next(name for name in changed if name.endswith('/stack.json'))
        changed[path] += b' '
        with self.assertRaises(RigError):
            preview(changed, self.image)

        unavailable = dict(docs)
        effect_path = next(name for name in unavailable if name.endswith('/dreamy-glow.json'))
        unavailable[effect_path] = unavailable[effect_path].replace(b'"glow"', b'"bloom"', 1)
        with self.assertRaises((RigError, ValueError)):
            preview(unavailable, self.image)

        unsupported = dreamy()
        effect = default_effect('halation', 'dreamy-glow')
        effect_bytes = canonical_bytes(validate_document(effect))
        unsupported['dreamy/dreamy-glow.json'] = effect_bytes
        effect_ref = dict(id=effect['id'], kind=effect['kind'], version=effect['version'],
                          path='dreamy/dreamy-glow.json', sha256=sha256(effect_bytes).hexdigest())
        stack = decode_json(unsupported['dreamy/stack.json'])
        stack['effects'][0] = effect_ref
        stack_bytes = canonical_bytes(validate_document(stack))
        unsupported['dreamy/stack.json'] = stack_bytes
        preset = decode_json(unsupported['dreamy/preset.json'])
        preset['stack'] = dict(id=stack['id'], kind=stack['kind'], version=stack['version'],
                               path='dreamy/stack.json', sha256=sha256(stack_bytes).hexdigest())
        unsupported['dreamy/preset.json'] = canonical_bytes(validate_document(preset))
        with self.assertRaisesRegex(ValueError, 'unavailable sample operation'):
            preview(unsupported, self.image)

    def test_vintage_display_sample_preview_remains_compatible(self):
        display = np.clip(self.image, 0, 1).tolist()
        legacy = vintage_preview(vintage_grain(seed=42, strength=0.7), display, 3)
        self.assertEqual(legacy['preview'], 'straight display RGBA samples')
        self.assertFalse(legacy['rendered'])
        self.assertEqual(vintage_preview(vintage_grain(seed=42, strength=0.7), display, 3), legacy)
        self.assertEqual(legacy['pixels'][0][0][3], 1.0)


if __name__ == '__main__':
    unittest.main()
