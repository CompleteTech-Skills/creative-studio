from copy import deepcopy
import tempfile
import unittest
import numpy as np

from rig_test_helpers import fixture
from rig_facs import CHANNELS, CHANNEL_RANGES, BILATERAL_PAIRS, normalize_channel, inspect_facial_coverage


CANONICAL = (
    'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight',
    'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight', 'eyeBlinkLeft', 'eyeBlinkRight',
    'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight',
    'eyeLookOutLeft', 'eyeLookOutRight', 'eyeLookUpLeft', 'eyeLookUpRight',
    'eyeSquintLeft', 'eyeSquintRight',
    'eyeWideLeft', 'eyeWideRight', 'jawForward', 'jawLeft', 'jawOpen', 'jawRight',
    'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight', 'mouthFrownLeft', 'mouthFrownRight',
    'mouthFunnel', 'mouthLeft', 'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthPressLeft',
    'mouthPressRight', 'mouthPucker', 'mouthRight', 'mouthRollLower', 'mouthRollUpper',
    'mouthShrugLower', 'mouthShrugUpper', 'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft',
    'mouthStretchRight', 'mouthUpperUpLeft', 'mouthUpperUpRight',
    'noseSneerLeft', 'noseSneerRight', 'tongueOut',
)

# The ARKit names are kept here as a fixed contract, independent of the implementation table.


class RigFacsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)

    def add_morph(self, rig, mesh_id, name):
        mesh = next(item for item in rig.geometry.meshes if item.id == mesh_id)
        delta = np.zeros_like(mesh.positions)
        delta[0, 2] = .01
        mesh.morphs[name] = {'POSITION': delta}

    def test_defines_all_canonical_channels_ranges_and_bilateral_pairs(self):
        self.assertEqual(set(CHANNELS), set(CANONICAL))
        self.assertEqual(len(CHANNELS), 52)
        for name in CANONICAL:
            self.assertEqual(CHANNEL_RANGES[name], (0.0, 1.0))
        self.assertIn(('eyeBlinkLeft', 'eyeBlinkRight'), BILATERAL_PAIRS)
        self.assertIn(('mouthSmileLeft', 'mouthSmileRight'), BILATERAL_PAIRS)

    def test_aliases_normalize_blink_spellings_to_canonical(self):
        self.assertEqual(normalize_channel('eyeBlinkLeft'), 'eyeBlinkLeft')
        self.assertEqual(normalize_channel('eye_blink_l'), 'eyeBlinkLeft')
        self.assertEqual(normalize_channel('blink.L'), 'eyeBlinkLeft')
        self.assertEqual(normalize_channel('blinkLeft'), 'eyeBlinkLeft')
        self.assertEqual(normalize_channel('eye_blink_r'), 'eyeBlinkRight')
        self.assertEqual(normalize_channel('blink.R'), 'eyeBlinkRight')
        self.assertEqual(normalize_channel('blinkRight'), 'eyeBlinkRight')

    def test_compact_blink_left_and_right_morphs_are_mapped(self):
        self.rig.manifest['facial']['expressions'] = {}
        self.rig.geometry.meshes[0].morphs.pop('blink')
        self.add_morph(self.rig, 'strip', 'blinkLeft')
        self.add_morph(self.rig, 'strip', 'blinkRight')

        report = inspect_facial_coverage(self.rig)

        self.assertEqual(report['mapped'], [
            {'channel': 'eyeBlinkLeft', 'target': 'strip::blinkLeft', 'range': [0.0, 1.0]},
            {'channel': 'eyeBlinkRight', 'target': 'strip::blinkRight', 'range': [0.0, 1.0]},
        ])
        self.assertEqual(report['unused_targets'], [])

    def test_wink_catalog_controls_map_to_bilateral_blink_channels(self):
        self.rig.manifest['facial']['expressions'] = {}
        self.rig.geometry.meshes[0].morphs.pop('blink')
        self.add_morph(self.rig, 'strip', 'winkLeft')
        self.add_morph(self.rig, 'strip', 'winkRight')

        report = inspect_facial_coverage(self.rig)

        self.assertEqual(report['mapped'], [
            {'channel': 'eyeBlinkLeft', 'target': 'strip::winkLeft', 'range': [0.0, 1.0]},
            {'channel': 'eyeBlinkRight', 'target': 'strip::winkRight', 'range': [0.0, 1.0]},
        ])
        self.assertEqual(report['unused_targets'], [])

    def test_catalogued_smile_and_sadness_map_to_bilateral_channels(self):
        self.add_morph(self.rig, 'strip', 'mouthSmile')
        self.add_morph(self.rig, 'strip', 'mouthFrown')

        report = inspect_facial_coverage(self.rig)

        mapped = {(item['channel'], item['target']) for item in report['mapped']}
        self.assertTrue({
            ('mouthSmileLeft', 'strip::mouthSmile'),
            ('mouthSmileRight', 'strip::mouthSmile'),
            ('mouthFrownLeft', 'strip::mouthFrown'),
            ('mouthFrownRight', 'strip::mouthFrown'),
        }.issubset(mapped))
        self.assertEqual(report['unused_targets'], [])

    def test_authored_brow_raise_label_maps_its_target(self):
        self.add_morph(self.rig, 'strip', 'custom-brow')
        self.rig.manifest['facial']['expressions'] = {
            'brow-raise': {'morphs': {'strip::custom-brow': 1.0}}
        }

        report = inspect_facial_coverage(self.rig)

        self.assertIn({'channel': 'browInnerUp', 'target': 'strip::custom-brow', 'range': [0.0, 1.0]}, report['mapped'])
        self.assertNotIn('strip::custom-brow', report['unused_targets'])

    def test_authored_bilateral_label_maps_each_target_to_its_own_side(self):
        self.rig.geometry.meshes[0].morphs.pop('blink')
        self.add_morph(self.rig, 'strip', 'browDownLeft')
        self.add_morph(self.rig, 'strip', 'browDownRight')
        self.rig.manifest['facial']['expressions'] = {
            'brow-lower': {'morphs': {
                'strip::browDownLeft': 1.0,
                'strip::browDownRight': 1.0,
            }}
        }

        report = inspect_facial_coverage(self.rig)

        self.assertEqual(report['ambiguous'], [])
        self.assertEqual([
            (item['channel'], item['target']) for item in report['mapped']
            if item['channel'] in ('browDownLeft', 'browDownRight')
        ], [
            ('browDownLeft', 'strip::browDownLeft'),
            ('browDownRight', 'strip::browDownRight'),
        ])

    def test_authored_bilateral_label_does_not_fill_missing_opposite_side(self):
        self.rig.geometry.meshes[0].morphs.pop('blink')
        self.add_morph(self.rig, 'strip', 'eyeBlinkLeft')
        self.rig.manifest['facial']['expressions'] = {
            'blink': {'morphs': {'strip::eyeBlinkLeft': 1.0}}
        }

        report = inspect_facial_coverage(self.rig)

        self.assertIn(
            {'channel': 'eyeBlinkLeft', 'target': 'strip::eyeBlinkLeft', 'range': [0.0, 1.0]},
            report['mapped'],
        )
        self.assertIn('eyeBlinkRight', report['missing'])
        self.assertFalse(any(item['channel'] == 'eyeBlinkRight' for item in report['mapped']))

    def test_mesh_qualified_alias_and_unused_target_inventory(self):
        self.rig.geometry.meshes[0].morphs.pop('blink')
        self.rig.manifest['facial']['expressions'] = {}
        self.add_morph(self.rig, 'strip', 'eye_blink_l')
        self.add_morph(self.rig, 'strip', 'custom-cheek')
        report = inspect_facial_coverage(self.rig)
        self.assertEqual(report['ambiguous'], [])
        self.assertEqual(report['mapped'][0]['channel'], 'eyeBlinkLeft')
        self.assertEqual(report['mapped'][0]['target'], 'strip::eye_blink_l')
        self.assertEqual(report['unused_targets'], ['strip::custom-cheek'])

    def test_partial_character_reports_missing_channels_and_mapped_authored_control(self):
        report = inspect_facial_coverage(self.rig)
        self.assertEqual([row['channel'] for row in report['mapped']], ['eyeBlinkLeft', 'eyeBlinkRight'])
        self.assertEqual(report['mapped'][0]['target'], 'strip::blink')
        self.assertEqual(report['mapped'][1]['target'], 'strip::blink')
        self.assertEqual(report['missing'], sorted(set(CANONICAL) - {'eyeBlinkLeft', 'eyeBlinkRight'}))

    def test_same_morph_name_on_multiple_meshes_is_qualified_and_ambiguous(self):
        other = deepcopy(self.rig.geometry.meshes[0])
        other.id = 'second-face'
        self.rig.geometry.meshes.append(other)
        report = inspect_facial_coverage(self.rig)
        self.assertEqual(report['ambiguous'], [
            {'channel': 'eyeBlinkLeft', 'targets': ['second-face::blink', 'strip::blink'], 'range': [0, 1]},
            {'channel': 'eyeBlinkRight', 'targets': ['second-face::blink', 'strip::blink'], 'range': [0, 1]},
        ])

    def test_conflicting_aliases_are_reported_as_ambiguous_without_losing_targets(self):
        self.add_morph(self.rig, 'strip', 'eyeBlinkLeft')
        report = inspect_facial_coverage(self.rig)
        self.assertEqual(report['ambiguous'], [
            {'channel': 'eyeBlinkLeft', 'targets': ['strip::blink', 'strip::eyeBlinkLeft'], 'range': [0, 1]},
        ])
        self.assertEqual([row['channel'] for row in report['mapped']], ['eyeBlinkRight'])

    def test_empty_rig_has_all_channels_missing_and_empty_inventory(self):
        self.rig.geometry.meshes.clear()
        self.rig.manifest['facial']['expressions'] = {}
        report = inspect_facial_coverage(self.rig)
        self.assertEqual(report['missing'], list(CANONICAL))
        self.assertEqual(report['mapped'], [])
        self.assertEqual(report['unused_targets'], [])

    def test_visemes_and_jaw_are_separate_inventory(self):
        report = inspect_facial_coverage(self.rig)
        self.assertEqual([item['label'] for item in report['visemes']], ['sil', 'PP', 'FF', 'TH', 'DD', 'kk', 'CH', 'SS', 'nn', 'RR', 'aa', 'E', 'ih', 'oh', 'ou'])
        self.assertFalse(report['jaw_bone_available'])
        self.assertIn('jawOpen', report['missing'])

    def test_inspection_does_not_mutate_expressions_eyelid_ownership_or_deltas(self):
        self.rig.manifest['facial']['eyes'] = ['b0']
        self.rig.manifest['facial']['eyelids'] = []
        before_expressions = deepcopy(self.rig.manifest['facial']['expressions'])
        before_eyelids = deepcopy(self.rig.manifest['facial']['eyelids'])
        before_deltas = {mesh.id: {name: data['POSITION'].copy() for name, data in mesh.morphs.items()}
                         for mesh in self.rig.geometry.meshes}
        inspect_facial_coverage(self.rig)
        self.assertEqual(self.rig.manifest['facial']['expressions'], before_expressions)
        self.assertEqual(self.rig.manifest['facial']['eyelids'], before_eyelids)
        for mesh in self.rig.geometry.meshes:
            for name, delta in before_deltas[mesh.id].items():
                np.testing.assert_array_equal(mesh.morphs[name]['POSITION'], delta)
