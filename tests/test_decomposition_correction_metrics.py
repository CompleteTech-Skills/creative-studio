from copy import deepcopy
from pathlib import Path
import sys
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from decomposition_correction_metrics import correction_metrics


def part(identity, label, box=None, size=(4, 3)):
    mask = Image.new('L', size)
    if box:
        mask.paste(255, box)
    return {'component_id': identity, 'label': label, 'mask': mask}


class CorrectionMetricsTests(unittest.TestCase):
    def test_repeated_labels_are_matched_by_identity(self):
        original = [part('left', 'eye', (0, 0, 1, 1)), part('right', 'eye', (3, 0, 4, 1)), part('old', 'ear')]
        reviewed = [part('right', 'eye', (3, 0, 4, 1)), part('left', 'eye', (0, 0, 1, 1)), part('new', 'ear')]
        result = correction_metrics(original, reviewed, (4, 3))
        self.assertEqual((result['added_parts'], result['removed_parts']), (1, 1))
        self.assertEqual((result['changed_labels'], result['changed_masks']), (0, 0))
        self.assertEqual(result['missing_pixels'], 0)
        self.assertEqual(result['extra_pixels'], 0)

    def test_relabel_and_boundary_changes_are_independent(self):
        original = [part('a', 'eye', (0, 0, 2, 2)), part('b', 'eye', (0, 0, 2, 2))]
        reviewed = [part('a', 'brow', (0, 0, 2, 2)), part('b', 'eye', (1, 0, 3, 2))]
        result = correction_metrics(original, reviewed, (4, 3))
        self.assertEqual(result['changed_labels'], 1)
        self.assertEqual(result['changed_masks'], 1)
        self.assertEqual((result['missing_pixels'], result['extra_pixels']), (2, 2))
        self.assertEqual(result['matched']['b']['iou'], 1 / 3)

    def test_untouched_and_empty_are_read_only(self):
        original = [part('a', 'eye', (0, 0, 2, 2))]
        reviewed = deepcopy(original)
        before = original[0]['mask'].tobytes(), reviewed[0]['mask'].tobytes()
        result = correction_metrics(original, reviewed, (4, 3))
        for key in ('added_parts', 'removed_parts', 'changed_labels', 'changed_masks', 'missing_pixels', 'extra_pixels'):
            self.assertEqual(result[key], 0)
        self.assertEqual(before, (original[0]['mask'].tobytes(), reviewed[0]['mask'].tobytes()))
        self.assertEqual(correction_metrics([], [], (4, 3))['matched'], {})

    def test_bad_canvas_and_duplicate_identities(self):
        for original, reviewed, size in [
            ([part('a', 'eye')], [part('a', 'eye', size=(3, 3))], (4, 3)),
            ([part('a', 'eye'), part('a', 'eye')], [], (4, 3)),
            ([], [part('a', 'eye'), part('a', 'eye')], (4, 3)),
            ([], [], (0, 3)),
        ]:
            with self.subTest(size=size), self.assertRaises(ValueError):
                correction_metrics(original, reviewed, size)

    def test_invalid_masks_and_identity_are_rejected_even_for_unmatched_parts(self):
        for bad in [{'component_id': '', 'label': 'eye', 'mask': Image.new('L', (4, 3))},
                    {'component_id': 'a', 'label': '', 'mask': Image.new('L', (4, 3))},
                    {'component_id': 'a', 'label': 'eye', 'mask': Image.new('L', (4, 3), 127)},
                    {'component_id': 'a', 'label': 'eye', 'mask': Image.new('RGB', (4, 3))}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                correction_metrics([bad], [], (4, 3))
