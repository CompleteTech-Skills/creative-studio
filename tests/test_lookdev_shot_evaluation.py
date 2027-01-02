from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_color import configuration, validate_configuration
from lookdev_contracts import content_hash
from lookdev_shot_evaluation import evaluate_shot
from lookdev_styles import look_state
from rig_errors import RigError


def track(start, end):
    return {'property': 'scalar', 'interpolation': 'linear',
            'keys': [{'frame': 0, 'value': start}, {'frame': 10, 'value': end}]}


class LookdevShotEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.base = look_state(
            materials={'body': {'palette': 'warm', 'roughness': .5}},
            lighting={'key': {'intensity': 2.0}},
            environment={'map': 'studio', 'rotation': 0.0},
            color=configuration(exposure=0.0),
        )

    def test_combines_whole_property_overrides_and_tracks_then_refreshes_digests(self):
        result = evaluate_shot(
            self.base,
            {'lighting': {'key': {'intensity': 4.0}},
             'environment': {'map': 'night'}, 'color': {'exposure_stops': 1.0}},
            [{'path': ['lighting', 'key', 'intensity'], 'track': track(4.0, 8.0)},
             {'path': ['environment', 'rotation'], 'track': track(0.0, 2.0)}],
            5,
        )
        self.assertEqual(result['lighting']['key']['intensity'], 6.0)
        self.assertEqual(result['environment'], {'map': 'night', 'rotation': 1.0})
        self.assertEqual(validate_configuration(result['color']), configuration(exposure=1.0))
        self.assertEqual(result['sha256'], content_hash({k: v for k, v in result.items() if k != 'sha256'}))
        self.assertEqual(self.base['lighting']['key']['intensity'], 2.0)

    def test_locks_cover_descendants_inside_replaced_dictionaries_across_both_stages(self):
        lock = ['materials', 'body', 'palette']
        result = evaluate_shot(
            self.base,
            {'materials': {'body': {'palette': 'warm', 'roughness': .8}}},
            [{'path': ['materials', 'body', 'palette'],
              'track': {'property': 'discrete', 'interpolation': 'step',
                        'keys': [{'frame': 0, 'value': 'warm'}, {'frame': 10, 'value': 'warm'}]}}],
            10, locks=[lock],
        )
        self.assertEqual(result['materials']['body'], {'palette': 'warm', 'roughness': .8})

        for overrides, tracks in (
            ({'materials': {'body': {'palette': 'cool', 'roughness': .8}}}, []),
            ({}, [{'path': lock, 'track': {'property': 'discrete', 'interpolation': 'step',
                                          'keys': [{'frame': 0, 'value': 'warm'},
                                                   {'frame': 10, 'value': 'cool'}]}}]),
        ):
            with self.subTest(overrides=overrides), self.assertRaises(RigError):
                evaluate_shot(self.base, overrides, tracks, 10, locks=[lock])

    def test_rejects_missing_paths_and_derived_hash_animation(self):
        with self.assertRaises(RigError):
            evaluate_shot(self.base, {}, [{'path': ['lighting', 'missing'], 'track': track(0, 1)}], 5)
        for path in (['sha256'], ['color', 'sha256'], ['schema_version']):
            with self.subTest(path=path), self.assertRaises(RigError):
                evaluate_shot(self.base, {}, [{'path': path, 'track': track(0, 1)}], 5)

    def test_random_access_starts_each_shot_from_original_base(self):
        original = deepcopy(self.base)
        args_a = ({'lighting': {'key': {'intensity': 10.0}}},
                  [{'path': ['environment', 'rotation'], 'track': track(0.0, 10.0)}])
        args_b = ({'environment': {'map': 'dusk'}},
                  [{'path': ['lighting', 'key', 'intensity'], 'track': track(2.0, 4.0)}])
        a10 = evaluate_shot(self.base, *args_a, 10)
        b5 = evaluate_shot(self.base, *args_b, 5)
        a0 = evaluate_shot(self.base, *args_a, 0)
        self.assertEqual(a10['lighting']['key']['intensity'], 10.0)
        self.assertEqual(a0['lighting']['key']['intensity'], 10.0)
        self.assertEqual(a0['environment']['rotation'], 0.0)
        self.assertEqual(b5['lighting']['key']['intensity'], 3.0)
        self.assertEqual(b5['environment']['map'], 'dusk')
        self.assertEqual(self.base, original)

    def test_forbidden_palette_replacement_and_stale_input_reject(self):
        with self.assertRaises(RigError):
            evaluate_shot(self.base, {'materials': {'body': {'palette': 'cool', 'roughness': .5}}}, [], 0,
                          locks=[['materials', 'body', 'palette']])
        stale = deepcopy(self.base)
        stale['environment']['map'] = 'tampered'
        with self.assertRaises(RigError):
            evaluate_shot(stale, {}, [], 0)

    def test_noop_lock_preserves_authored_value_and_representation(self):
        base = look_state(materials={}, lighting={'position': (1, 2)}, environment={}, color=configuration())
        result = evaluate_shot(
            base, {'lighting': {'position': [1, 2]}},
            [{'path': ['lighting', 'position'], 'track': {
                'property': 'vector', 'interpolation': 'linear',
                'keys': [{'frame': 0, 'value': [1, 2]}, {'frame': 10, 'value': [3, 4]}]}}],
            0, locks=[['lighting', 'position']],
        )
        self.assertEqual(result['lighting']['position'], (1, 2))


if __name__ == '__main__':
    unittest.main()
