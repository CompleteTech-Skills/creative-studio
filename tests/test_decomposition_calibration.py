from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from decomposition_calibration import calibration_metrics, MAX_OBSERVATIONS


class CalibrationTests(unittest.TestCase):
    def test_hand_calculated_mixture_and_repeated_categories(self):
        observations = [
            {'category': 'wing', 'probability': .8, 'outcome': True},
            {'category': 'eye', 'probability': .25, 'outcome': False},
            {'category': 'wing', 'probability': .5, 'outcome': False},
            {'category': 'wing', 'probability': .9, 'outcome': None},
            {'category': 'eye', 'probability': None, 'outcome': True},
            {'category': 'eye', 'probability': None, 'outcome': None},
        ]
        result = calibration_metrics(observations, evaluation_kind='fixture')
        self.assertEqual(result['evaluation_kind'], 'fixture')
        overall = result['overall']
        self.assertEqual(overall['sample_count'], 3)
        self.assertEqual(overall['unknown_outcome_count'], 2)
        self.assertEqual(overall['uncalibrated_count'], 2)
        self.assertAlmostEqual(overall['mean_probability'], 1.55 / 3)
        self.assertAlmostEqual(overall['observed_accuracy'], 1 / 3)
        self.assertAlmostEqual(overall['mean_squared_probability_error'], (.04 + .0625 + .25) / 3)
        self.assertEqual(list(result['by_category']), ['eye', 'wing'])
        self.assertEqual(result['by_category']['wing']['sample_count'], 2)
        self.assertAlmostEqual(result['by_category']['wing']['observed_accuracy'], .5)
        self.assertEqual(result, calibration_metrics(list(reversed(observations)), evaluation_kind='fixture'))

    def test_all_withheld_and_empty(self):
        for observations in [[], [{'category': 'eye', 'probability': None, 'outcome': None}]]:
            score = calibration_metrics(observations, evaluation_kind='real')['overall']
            self.assertEqual(score['sample_count'], 0)
            for field in ('mean_probability', 'observed_accuracy', 'mean_squared_probability_error'):
                self.assertIsNone(score[field])

    def test_extreme_probabilities(self):
        result = calibration_metrics([{'category': 'a', 'probability': 0, 'outcome': True},
                                      {'category': 'a', 'probability': 1, 'outcome': False}], evaluation_kind='real')
        self.assertEqual(result['overall']['mean_squared_probability_error'], 1)

    def test_observation_bound_is_inclusive(self):
        item = {'category': 'eye', 'probability': None, 'outcome': None}
        result = calibration_metrics([item] * MAX_OBSERVATIONS, evaluation_kind='fixture')
        self.assertEqual(result['overall']['observation_count'], MAX_OBSERVATIONS)
        self.assertEqual(result['overall']['uncalibrated_count'], MAX_OBSERVATIONS)

    def test_invalid_inputs(self):
        for probability in [-.01, 1.01, float('nan'), float('inf'), -float('inf'), True, '0.5', [], {}]:
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                calibration_metrics([{'category': 'x', 'probability': probability, 'outcome': True}], evaluation_kind='fixture')
        for observation in [
            {'category': '', 'probability': .5, 'outcome': True},
            {'category': 'x' * 257, 'probability': .5, 'outcome': True},
            {'category': 'x', 'confidence': .5, 'outcome': True},
            {'category': 'x', 'probability': .5, 'outcome': 1},
            {'category': 'x', 'probability': .5},
            None,
        ]:
            with self.subTest(observation=observation), self.assertRaises(ValueError):
                calibration_metrics([observation], evaluation_kind='fixture')
        for values in ['bad', {}, [None] * (MAX_OBSERVATIONS + 1)]:
            with self.assertRaises(ValueError):
                calibration_metrics(values, evaluation_kind='fixture')
        for kind in ['mixed', None, 'Fixture']:
            with self.assertRaises(ValueError):
                calibration_metrics([], evaluation_kind=kind)


if __name__ == '__main__':
    unittest.main()
