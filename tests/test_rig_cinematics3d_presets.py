"""Vintage preset closure and display-sample preview."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cinematics3d_contracts import Registry
from cinematics3d_presets import vintage_grain, preview
from rig_errors import RigError


class VintagePresetTests(unittest.TestCase):
    def setUp(self):
        self.image = [[(0.5, 0.4, 0.3, 1.0), (0.2, 0.3, 0.4, 0.0)]]

    def test_reproducible_documents_and_preview(self):
        docs = vintage_grain(seed=42, strength=0.7)
        self.assertEqual(docs, vintage_grain(seed=42, strength=0.7))
        result = preview(docs, self.image, frame=3)
        self.assertEqual(result, preview(docs, self.image, frame=3))
        self.assertNotEqual(result['pixels'], self.image)
        self.assertFalse(result['admission']['admitted'])
        self.assertFalse(result['admission']['executed'])
        self.assertEqual(result['pixels'][0][1], self.image[0][1])
        supported = preview(docs, self.image, frame=3, capabilities={'film-grain': 'supported'})
        self.assertTrue(supported['admission']['admitted'])
        self.assertFalse(supported['admission']['executed'])
        self.assertEqual(result['pixels'], supported['pixels'])

    def test_settings_update_all_dependent_bytes_and_pixels(self):
        original = vintage_grain(seed=42, strength=0.7)
        for options in ({'seed': 43, 'strength': 0.7}, {'seed': 42, 'strength': 0.4}):
            changed = vintage_grain(**options)
            self.assertEqual(set(original), set(changed))
            for path in original:
                self.assertNotEqual(original[path], changed[path], path)
            self.assertNotEqual(preview(original, self.image, 3)['pixels'], preview(changed, self.image, 3)['pixels'])

    def test_referenced_bytes_must_match(self):
        docs = vintage_grain()
        for path in ('vintage/effect.json', 'vintage/stack.json'):
            bad = dict(docs)
            bad[path] += b' '
            with self.subTest(path=path), self.assertRaises(RigError):
                Registry(list(bad.items()))
            with self.assertRaises(RigError):
                preview(bad, self.image, 0)

    def test_bypass_and_validation(self):
        docs = vintage_grain(bypass=True)
        self.assertEqual(preview(docs, self.image, 0)['pixels'], self.image)
        for options in ({'seed': -1}, {'seed': True}, {'strength': 1.1}, {'strength': float('nan')}, {'bypass': 1}):
            with self.subTest(options=options), self.assertRaises((RigError, ValueError)):
                vintage_grain(**options)
        with self.assertRaises(ValueError):
            preview(docs, [[(2, 0, 0, 1)]], 0)
        with self.assertRaises(ValueError):
            preview(docs, self.image, -1)


if __name__ == '__main__':
    unittest.main()
