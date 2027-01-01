"""Regression for crop bytes changing after package validation."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import bridge_2d_to_3d_cards
from test_decomposition_package import approved_fixture


class DecompositionCardReadRaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        _, self.run, self.manifest = approved_fixture(Path(self.temp.name), 'overlap')

    def test_crop_changed_after_validation_fails_at_converter_hash_check(self):
        component = self.manifest['components'][0]
        crop_path = self.run / component['asset']['path']
        original_safe_path = bridge_2d_to_3d_cards.safe_path
        reads = []

        class ChangedRead:
            def __init__(self, path):
                self.path = path

            def read_bytes(self):
                reads.append(self.path)
                return self.path.read_bytes() + b'changed after validation'

        def intercept_crop_read(root, relative_path):
            path = original_safe_path(root, relative_path)
            if path == crop_path:
                return ChangedRead(path)
            return path

        result = None
        with patch.object(bridge_2d_to_3d_cards, 'safe_path', intercept_crop_read):
            with self.assertRaisesRegex(ValueError, 'component bytes changed during conversion: ' + component['id']):
                result = bridge_2d_to_3d_cards.cards_from_decomposition(self.run)

        self.assertEqual(reads, [crop_path])
        self.assertIsNone(result)

    def test_unmodified_control_returns_original_crop_and_accepted_review(self):
        result = bridge_2d_to_3d_cards.cards_from_decomposition(self.run)

        self.assertTrue(result.provenance['accepted'])
        self.assertEqual(result.provenance['review']['status'], 'approved')
        for component, image in zip(self.manifest['components'], result.geometry.images):
            self.assertEqual(image.data, (self.run / component['asset']['path']).read_bytes())


if __name__ == '__main__':
    unittest.main()
