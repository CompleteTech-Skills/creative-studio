from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from decomposition_quality import semantic_label_metrics


class SemanticLabelCounts(unittest.TestCase):
    def test_repeated_labels_are_order_independent_and_inputs_are_preserved(self):
        reference = ['mouth', 'eye', 'wing', 'eye', 'tail', 'fin']
        proposal = ['horn', 'eye', 'mouth', 'eye', 'claw', 'wing', 'wing']
        reference_before, proposal_before = reference.copy(), proposal.copy()

        # Independent multiset oracle: match each proposed label against one
        # remaining reference instance, then retain the leftovers on both sides.
        remaining = reference.copy()
        matched = 0
        unsupported = []
        for label in proposal:
            if label in remaining:
                remaining.remove(label)
                matched += 1
            else:
                unsupported.append(label)
        expected_missing = {label: remaining.count(label) for label in sorted(set(remaining))}
        expected_unsupported = {label: unsupported.count(label) for label in sorted(set(unsupported))}
        expected = {
            'reference_parts': len(reference),
            'proposed_parts': len(proposal),
            'matched_parts': matched,
            'missing_parts': expected_missing,
            'unsupported_or_incorrect_parts': expected_unsupported,
            'precision': matched / len(proposal),
            'recall': matched / len(reference),
            'semantic_approval': False,
        }

        report = semantic_label_metrics(reference, proposal)
        reordered_report = semantic_label_metrics(list(reversed(reference)), list(reversed(proposal)))
        self.assertEqual(report, expected)
        self.assertEqual(reordered_report, report)
        self.assertEqual(report['missing_parts'], {'fin': 1, 'tail': 1})
        self.assertEqual(report['unsupported_or_incorrect_parts'], {'claw': 1, 'horn': 1, 'wing': 1})
        self.assertEqual(reference, reference_before)
        self.assertEqual(proposal, proposal_before)

    def test_empty_proposal_keeps_undefined_precision_and_no_approval(self):
        report = semantic_label_metrics(['eye', 'eye'], [])
        self.assertEqual(report['matched_parts'], 0)
        self.assertEqual(report['missing_parts'], {'eye': 2})
        self.assertEqual(report['unsupported_or_incorrect_parts'], {})
        self.assertIsNone(report['precision'])
        self.assertEqual(report['recall'], 0)
        self.assertFalse(report['semantic_approval'])


if __name__ == '__main__':
    unittest.main()
