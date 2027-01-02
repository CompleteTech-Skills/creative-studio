"""Shot-time evaluation of existing catalog recipes on native rig clips."""
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rig_animation import evaluate_animation
from rig_errors import RigError
from rig_skinning import evaluate_deformation
from rig_test_helpers import fixture
from animation3d_catalog import sample_catalog_recipe


class CatalogShotSamplingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)

    def sample(self, state='idle', recipes=None, **kwargs):
        return sample_catalog_recipe(self.rig, state, Fraction(0), recipes=recipes, **kwargs)

    def test_nonsequential_shot_samples_match_direct_clip_and_native_deformation(self):
        recipe = {'idle': ['bend', 'neutral']}
        before_manifest = deepcopy(self.rig.manifest)
        before_clips = deepcopy(self.rig.clips)
        for shot_time, clip_id, local_time in [
            (Fraction(3, 4), 'bend', Fraction(3, 4)),
            (Fraction(1, 4), 'bend', Fraction(1, 4)),
            (Fraction(3, 2), 'neutral', Fraction(1, 2)),
        ]:
            result = sample_catalog_recipe(self.rig, 'idle', shot_time, recipes=recipe)
            direct = evaluate_animation(self.rig, clip_id, float(local_time))['pose']
            np.testing.assert_allclose(
                evaluate_deformation(self.rig, result['pose'])['strip']['positions'],
                evaluate_deformation(self.rig, direct)['strip']['positions'], atol=1e-10)
            self.assertEqual(result['clip']['id'], clip_id)
            self.assertEqual(result['local_time'], {'numerator': local_time.numerator,
                                                                  'denominator': local_time.denominator})
            self.assertEqual(result['shot_time'], {'numerator': shot_time.numerator,
                                                                 'denominator': shot_time.denominator})
        self.assertEqual(self.rig.manifest, before_manifest)
        self.assertEqual(self.rig.clips, before_clips)

    def test_alias_boundary_terminal_and_review_provenance_are_explicit(self):
        recipe = {'idle': ['bend', 'neutral']}
        boundary = sample_catalog_recipe(self.rig, 'resting-idle', Fraction(1), recipes=recipe)
        terminal = sample_catalog_recipe(self.rig, 'idle', Fraction(2), recipes=recipe)
        self.assertEqual(boundary['state'], {'requested': 'resting-idle', 'id': 'idle'})
        self.assertEqual(boundary['clip']['id'], 'neutral')
        self.assertEqual(boundary['local_time'], {'numerator': 0, 'denominator': 1})
        self.assertEqual(terminal['clip']['id'], 'neutral')
        self.assertEqual(terminal['local_time'], {'numerator': 1, 'denominator': 1})
        self.assertEqual(terminal['catalog']['version'], boundary['catalog']['version'])
        self.assertEqual(len(terminal['catalog']['sha256']), 64)
        self.assertIn('review', terminal)
        self.assertIn('limitation', terminal['review'])

    def test_unavailable_anatomy_props_and_missing_motion_are_rejected(self):
        for state, recipes, kwargs in [
            ('blinking', {'blinking': ['bend']}, {}),
            ('hatch', {'hatch': ['bend']}, {}),
            ('idle', {}, {}),
            ('idle', {'idle': ['unknown-clip']}, {}),
        ]:
            with self.subTest(state=state, recipes=recipes):
                with self.assertRaises(RigError) as caught:
                    sample_catalog_recipe(self.rig, state, Fraction(0), recipes=recipes, **kwargs)
                self.assertEqual(caught.exception.report['code'], 'RIG_CATALOG_UNAVAILABLE')

    def test_props_are_admitted_only_when_explicitly_approved(self):
        recipe = {'hatch': ['bend']}
        with self.assertRaises(RigError):
            sample_catalog_recipe(self.rig, 'hatch', Fraction(0), recipes=recipe)
        result = sample_catalog_recipe(self.rig, 'hatch', Fraction(0), recipes=recipe,
                                       approved_props=['hatch-enclosure'])
        self.assertEqual(result['state']['id'], 'hatch')

    def test_time_is_bounded_to_recipe_duration(self):
        with self.assertRaises(RigError) as caught:
            sample_catalog_recipe(self.rig, 'idle', Fraction(9, 2), recipes={'idle': ['bend']})
        self.assertEqual(caught.exception.report['code'], 'RIG_CATALOG_TIME')
