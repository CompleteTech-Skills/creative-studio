import math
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

    def test_reliability_bins_and_weighted_error_by_category(self):
        observations = [
            {'category': 'wing', 'probability': .21, 'outcome': True},
            {'category': 'eye', 'probability': .22, 'outcome': False},
            {'category': 'wing', 'probability': .23, 'outcome': False},
            {'category': 'wing', 'probability': .24, 'outcome': True},
            {'category': 'wing', 'probability': .85, 'outcome': False},
            {'category': 'wing', 'probability': .89, 'outcome': None},
            {'category': 'eye', 'probability': None, 'outcome': True},
            {'category': 'eye', 'probability': None, 'outcome': None},
        ]
        result = calibration_metrics(observations, evaluation_kind='fixture')
        overall = result['overall']
        wing = result['by_category']['wing']
        eye = result['by_category']['eye']

        for summary, counts, expected_error in [
            (overall, [0, 0, 4, 0, 0, 0, 0, 0, 1, 0], (4 * .275 + .85) / 5),
            (wing, [0, 0, 3, 0, 0, 0, 0, 0, 1, 0], (3 * .44 + .85) / 4),
            (eye, [0, 0, 1, 0, 0, 0, 0, 0, 0, 0], .22),
        ]:
            self.assertEqual([row['sample_count'] for row in summary['reliability_bins']], counts)
            self.assertAlmostEqual(summary['expected_calibration_error'], expected_error)
            empty_row = summary['reliability_bins'][0]
            for field in ('observed_accuracy', 'mean_probability', 'absolute_gap'):
                self.assertIsNone(empty_row[field])

        for summary, index, accuracy, probability, gap in [
            (overall, 2, .5, .225, .275),
            (overall, 8, 0, .85, .85),
            (wing, 2, 2 / 3, .68 / 3, .44),
            (wing, 8, 0, .85, .85),
            (eye, 2, 0, .22, .22),
        ]:
            row = summary['reliability_bins'][index]
            self.assertAlmostEqual(row['observed_accuracy'], accuracy)
            self.assertAlmostEqual(row['mean_probability'], probability)
            self.assertAlmostEqual(row['absolute_gap'], gap)

        self.assertEqual(result, calibration_metrics(list(reversed(observations)), evaluation_kind='fixture'))

    def test_reliability_bin_boundaries(self):
        edges = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1]
        below_nine_tenths = math.nextafter(.9, 0)
        observations = [
            {'category': 'eye', 'probability': edge, 'outcome': True}
            for edge in edges[:-1]
        ] + [
            {'category': 'eye', 'probability': below_nine_tenths, 'outcome': False},
            {'category': 'eye', 'probability': 1, 'outcome': False},
        ]
        rows = calibration_metrics(observations, evaluation_kind='fixture')['overall']['reliability_bins']
        self.assertEqual([(row['lower_bound'], row['upper_bound']) for row in rows],
                         list(zip(edges, edges[1:])))
        self.assertEqual([row['sample_count'] for row in rows], [1] * 8 + [2, 2])
        for row, edge in zip(rows[:8], edges):
            self.assertEqual(row['mean_probability'], edge)
        self.assertAlmostEqual(rows[8]['mean_probability'], (.8 + below_nine_tenths) / 2)
        self.assertAlmostEqual(rows[9]['mean_probability'], .95)
        self.assertEqual(rows[8]['observed_accuracy'], .5)
        self.assertEqual(rows[9]['observed_accuracy'], .5)

    def test_all_withheld_and_empty(self):
        for observations in [[], [{'category': 'eye', 'probability': None, 'outcome': None}]]:
            result = calibration_metrics(observations, evaluation_kind='real')
            self.assertEqual(list(result['by_category']), ['eye'] if observations else [])
            for score in [result['overall'], *result['by_category'].values()]:
                self.assertEqual(score['sample_count'], 0)
                for field in ('mean_probability', 'observed_accuracy', 'mean_squared_probability_error',
                              'expected_calibration_error'):
                    self.assertIsNone(score[field])
                self.assertEqual(len(score['reliability_bins']), 10)
                for row in score['reliability_bins']:
                    self.assertEqual(row['sample_count'], 0)
                    for field in ('mean_probability', 'observed_accuracy', 'absolute_gap'):
                        self.assertIsNone(row[field])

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
