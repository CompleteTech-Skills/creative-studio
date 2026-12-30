import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from packaging_planar import validate_layout


class PackagingPlanarTests(unittest.TestCase):
    def test_valid_slotted_layout_allows_shared_crease_and_adjoining_cut_endpoint(self):
        panels = {
            'body': ((0, 0), (2, 0), (2, 1), (0, 1)),
            'flap': ((2, 0), (3, 0), (3, 1), (2, 1)),
        }
        cuts = {
            'slot-left': ((0.5, 0.5), (1, 0.5)),
            'slot-right': ((1, 0.5), (1.5, 0.5)),
        }
        creases = {'body-flap': ((2, 0), (2, 1))}

        self.assertEqual(validate_layout(panels, cuts, creases), [])

    def test_bow_tie_panel_reports_self_intersection(self):
        diagnostics = validate_layout({
            'bow': ((0, 0), (2, 2), (0, 2), (2, 0)),
        })

        self.assertIn({
            'code': 'PANEL_SELF_INTERSECTION',
            'panel_ids': ('bow',),
            'segment_ids': (),
        }, diagnostics)

    def test_nested_faces_report_containment(self):
        diagnostics = validate_layout({
            'outer': ((0, 0), (4, 0), (4, 4), (0, 4)),
            'inner': ((1, 1), (2, 1), (2, 2), (1, 2)),
        })

        self.assertIn({
            'code': 'PANEL_CONTAINMENT',
            'panel_ids': ('inner', 'outer'),
            'segment_ids': (),
        }, diagnostics)

    def test_partially_overlapping_panels_report_positive_area_intersection(self):
        diagnostics = validate_layout({
            'left': ((0, 0), (2, 0), (2, 2), (0, 2)),
            'right': ((1, 1), (3, 1), (3, 3), (1, 3)),
        })

        self.assertIn({
            'code': 'PANEL_INTERSECTION',
            'panel_ids': ('left', 'right'),
            'segment_ids': (),
        }, diagnostics)

    def test_nearly_touching_flaps_have_no_positive_area_intersection(self):
        gap = 1e-9
        panels = {
            'left': ((0, 0), (1, 0), (1, 1), (0, 1)),
            'right': ((1 + gap, 0), (2, 0), (2, 1), (1 + gap, 1)),
        }

        self.assertEqual(validate_layout(panels), [])

    def test_collinear_overlaps_and_boundary_contacts(self):
        square = ((0, 0), (2, 0), (2, 2), (0, 2))
        cases = [
            (((1, 0), (3, 0), (3, 2), (1, 2)), True),
            (((0, 0), (1, 0), (2, 0), (2, 2), (0, 2)), True),
            (((2, 0), (3, 0), (3, 2), (2, 2)), False),
            (((2, 2), (3, 2), (3, 3), (2, 3)), False),
        ]
        expected = {'code': 'PANEL_INTERSECTION', 'panel_ids': ('a', 'b'),
                    'segment_ids': ()}
        for other, overlaps in cases:
            for a in (square, tuple(reversed(square))):
                for b in (other, tuple(reversed(other))):
                    with self.subTest(other=other, a=a, b=b):
                        result = validate_layout({'b': b, 'a': a})
                        if overlaps:
                            self.assertIn(expected, result)
                        else:
                            self.assertEqual(result, [])

    def test_partially_coincident_cuts_report_overlap_with_both_ids(self):
        diagnostics = validate_layout({}, {
            'cut-a': ((0, 0), (2, 0)),
            'cut-b': ((1, 0), (3, 0)),
        })

        self.assertIn({
            'code': 'SEGMENT_OVERLAP',
            'panel_ids': (),
            'segment_ids': ('cut-a', 'cut-b'),
        }, diagnostics)

    def test_duplicate_and_zero_length_cuts_are_identified(self):
        diagnostics = validate_layout({}, {
            'cut-a': ((0, 0), (1, 0)),
            'cut-b': ((1, 0), (0, 0)),
            'cut-zero': ((3, 3), (3, 3)),
        })

        self.assertIn({
            'code': 'SEGMENT_DUPLICATE',
            'panel_ids': (),
            'segment_ids': ('cut-a', 'cut-b'),
        }, diagnostics)
        self.assertIn({
            'code': 'SEGMENT_ZERO_LENGTH',
            'panel_ids': (),
            'segment_ids': ('cut-zero',),
        }, diagnostics)

    def test_diagnostic_order_does_not_depend_on_mapping_order(self):
        panels_a = {
            'z-bow': ((0, 0), (2, 2), (0, 2), (2, 0)),
            'b-outer': ((4, 0), (8, 0), (8, 4), (4, 4)),
            'a-inner': ((5, 1), (6, 1), (6, 2), (5, 2)),
        }
        cuts_a = {
            'z-cut': ((10, 0), (12, 0)),
            'a-cut': ((11, 0), (13, 0)),
        }
        panels_b = dict(reversed(tuple(panels_a.items())))
        cuts_b = dict(reversed(tuple(cuts_a.items())))

        self.assertEqual(validate_layout(panels_a, cuts_a),
                         validate_layout(panels_b, cuts_b))

    def test_candidate_pair_budget_is_enforced(self):
        panels = {
            'a': ((0, 0), (1, 0), (1, 1), (0, 1)),
            'b': ((3, 0), (4, 0), (4, 1), (3, 1)),
            'c': ((6, 0), (7, 0), (7, 1), (6, 1)),
        }

        with self.assertRaisesRegex(ValueError, 'budget'):
            validate_layout(panels, max_candidate_pairs=1)


if __name__ == '__main__':
    unittest.main()
