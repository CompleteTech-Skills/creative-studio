from pathlib import Path
import sys
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from decomposition_instance_metrics import DEFAULT_MAX_PIXELS, instance_metrics


def part(label, box=None, size=(8, 4)):
    mask = Image.new('L', size)
    if box is not None:
        mask.paste(255, box)
    return {'label': label, 'mask': mask}


def evaluation(parts, source='sha256:fixture', size=(8, 4)):
    return {'source_identity': source, 'canvas_size': size, 'parts': parts}


class InstanceMetricsTests(unittest.TestCase):
    def test_duplicate_predictions_cannot_claim_both_reviewed_eyes(self):
        reference = evaluation([part('eye', (0, 0, 2, 2)), part('eye', (6, 0, 8, 2))])
        proposal = evaluation([part('eye', (0, 0, 2, 2)), part('eye', (0, 0, 2, 2))])
        result = instance_metrics(reference, proposal, threshold=0.5)
        self.assertEqual(result['matched_instances'], 1)
        self.assertEqual(result['misses'], {'eye': 1})
        self.assertEqual(result['extra_predictions'], {'eye': 1})
        self.assertEqual(result['categories']['eye']['precision'], 0.5)
        self.assertEqual(result['categories']['eye']['recall'], 0.5)

    def test_matching_is_independent_of_input_order_and_ties_are_deterministic(self):
        refs = [part('eye', (0, 0, 2, 2)), part('eye', (2, 0, 4, 2))]
        preds = [part('eye', (1, 0, 3, 2)), part('eye', (0, 0, 2, 2))]
        first = instance_metrics(evaluation(refs), evaluation(preds), threshold=0.25)
        second = instance_metrics(evaluation(refs[::-1]), evaluation(preds[::-1]), threshold=0.25)
        self.assertEqual(first['matched_instances'], 2)
        self.assertEqual(first['matched_ious'], second['matched_ious'])
        self.assertEqual(first['matches'], second['matches'])

    def test_disconnected_markings_remain_one_reviewed_instance(self):
        mask = Image.new('L', (8, 4)); mask.paste(255, (0, 0, 1, 1)); mask.paste(255, (7, 3, 8, 4))
        result = instance_metrics(evaluation([{'label': 'marking', 'mask': mask}]),
                                  evaluation([{'label': 'marking', 'mask': mask.copy()}]))
        self.assertEqual(result['matched_instances'], 1)
        self.assertEqual(result['matched_ious'], [1.0])

    def test_different_labels_on_identical_pixels_do_not_match(self):
        reference = evaluation([part('eye', (1, 1, 3, 3))])
        proposal = evaluation([part('brow', (1, 1, 3, 3))])
        result = instance_metrics(reference, proposal)
        self.assertEqual(result['matched_instances'], 0)
        self.assertEqual(result['misses'], {'eye': 1})
        self.assertEqual(result['extra_predictions'], {'brow': 1})

    def test_partial_occlusion_uses_visible_mask_iou_and_threshold(self):
        reference = evaluation([part('wing', (0, 0, 4, 4))])
        proposal = evaluation([part('wing', (0, 0, 3, 4))])
        accepted = instance_metrics(reference, proposal, threshold=0.7)
        rejected = instance_metrics(reference, proposal, threshold=0.8)
        self.assertAlmostEqual(accepted['matched_ious'][0], 0.75)
        self.assertEqual(accepted['matched_instances'], 1)
        self.assertEqual(rejected['matched_instances'], 0)

    def test_unknown_labels_are_separate_from_scored_categories(self):
        reference = evaluation([part('eye', (0, 0, 1, 1)), part('unknown', (2, 0, 3, 1))])
        proposal = evaluation([part('eye', (0, 0, 1, 1)), part('uncertain', (2, 0, 3, 1))])
        result = instance_metrics(reference, proposal)
        self.assertEqual(result['matched_instances'], 1)
        self.assertEqual(result['unknown_reference_instances'], 1)
        self.assertEqual(result['unknown_proposal_instances'], 1)
        self.assertEqual(set(result['categories']), {'eye'})

    def test_mystery_is_a_scored_label_not_an_unknown_sentinel(self):
        result = instance_metrics(evaluation([part('mystery')]), evaluation([]))
        self.assertEqual(result['misses'], {'mystery': 1})
        self.assertEqual(result['unknown_reference_instances'], 0)

    def test_default_pixel_bound_allows_documented_work_above_source_double(self):
        size = (2000, 1000)
        reference = evaluation([part('eye', (0, 0, 1, 1), size)], size=size)
        proposal = evaluation([part('eye', (0, 0, 1, 1), size)], size=size)

        for kwargs in ({}, {'max_pixels': DEFAULT_MAX_PIXELS}):
            with self.subTest(kwargs=kwargs):
                result = instance_metrics(reference, proposal, **kwargs)
                self.assertEqual(result['matched_instances'], 1)

    def test_empty_category_denominators_are_null(self):
        result = instance_metrics(evaluation([]), evaluation([part('eye', (0, 0, 1, 1))]))
        self.assertIsNone(result['categories']['eye']['recall'])
        result = instance_metrics(evaluation([part('eye', (0, 0, 1, 1))]), evaluation([]))
        self.assertIsNone(result['categories']['eye']['precision'])

    def test_empty_empty_masks_do_not_match(self):
        result = instance_metrics(evaluation([part('eye')]), evaluation([part('eye')]))
        self.assertEqual(result['matched_instances'], 0)
        self.assertEqual(result['misses'], {'eye': 1})
        self.assertEqual(result['extra_predictions'], {'eye': 1})

    def test_source_identity_and_canvas_dimensions_must_match(self):
        base = evaluation([part('eye', (0, 0, 1, 1))])
        bad_cases = [evaluation(base['parts'], source='sha256:other'),
                     evaluation([part('eye', (0, 0, 1, 1), (4, 4))], size=(4, 4))]
        for proposal in bad_cases:
            with self.subTest(proposal=proposal['source_identity'], size=proposal['canvas_size']):
                with self.assertRaises(ValueError):
                    instance_metrics(base, proposal)

    def test_invalid_masks_and_bounds_are_rejected(self):
        invalid = [part('eye', (0, 0, 1, 1), size=(4, 4)),
                   {'label': 'eye', 'mask': Image.new('RGB', (8, 4))},
                   {'label': 'eye', 'mask': Image.new('L', (8, 4), 127)},
                   {'label': '', 'mask': Image.new('L', (8, 4))}]
        for item in invalid:
            with self.subTest(label=item['label']):
                with self.assertRaises(ValueError):
                    instance_metrics(evaluation([item]), evaluation([]))
        with self.assertRaises(ValueError):
            instance_metrics(evaluation([part('eye', (0, 0, 1, 1))]),
                             evaluation([]), max_pixels=31)
        with self.assertRaises(ValueError):
            instance_metrics(evaluation([part('eye', (0, 0, 1, 1))] * 2),
                             evaluation([part('eye', (0, 0, 1, 1))] * 2), max_pixels=64)
        with self.assertRaises(ValueError):
            instance_metrics(evaluation([part('eye', (0, 0, 1, 1))]),
                             evaluation([]), max_assignment_work=0)
        with self.assertRaises(ValueError):
            instance_metrics(evaluation([part('eye', (0, 0, 1, 1))]),
                             evaluation([part('eye', (0, 0, 1, 1))]),
                             max_assignment_work=7)


if __name__ == '__main__':
    unittest.main()
