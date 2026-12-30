"""Shared limits and easing declarations for the 2D vector contracts."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import vector_clip2d
import vector_clip2d_contracts
import vector_rig2d
import vector_rig2d_contracts
import _vector2d_shared


class SharedVectorContractTests(unittest.TestCase):
    def test_easing_names_match_capabilities_and_schemas(self):
        expected = ['hold', 'linear', 'cubic-bezier']
        self.assertIs(vector_rig2d_contracts.EASING_MODES, _vector2d_shared.EASING_MODES)
        self.assertIs(vector_clip2d_contracts.EASING_MODES, _vector2d_shared.EASING_MODES)
        rig_schemas = vector_rig2d_contracts.schemas()
        clip_schema = vector_clip2d_contracts.schemas()['vector-puppet-clip.schema.json']
        profile = rig_schemas['lottie-export-profile.schema.json']
        key_easing = clip_schema['properties']['tracks']['items']['properties']['keyframes']['items']
        self.assertEqual(vector_rig2d.capabilities()['easing_modes'], expected)
        self.assertEqual(vector_clip2d.capabilities()['easing_modes'], expected)
        self.assertEqual(profile['properties']['easing_modes']['items']['enum'], expected)
        self.assertEqual(key_easing['properties']['easing']['enum'], [*expected, None])

    def test_track_limit_is_derived_from_rig_schema_maxima(self):
        rig_schema = vector_rig2d_contracts.schemas()['vector-puppet-rig.schema.json']
        bone_max = rig_schema['properties']['bones']['maxItems']
        shape_key_max = rig_schema['properties']['shape_keys']['maxItems']
        published_limits = vector_rig2d.capabilities()['limits']
        self.assertEqual((published_limits['bones'], published_limits['shape_keys']), (bone_max, shape_key_max))
        expected = 4 * bone_max + shape_key_max
        self.assertEqual((bone_max, shape_key_max, expected), (1024, 256, 4352))
        clip_schema = vector_clip2d_contracts.schemas()['vector-puppet-clip.schema.json']
        self.assertEqual(vector_clip2d_contracts.LIMITS['tracks'], expected)
        self.assertEqual(vector_clip2d.capabilities()['limits']['tracks'], expected)
        self.assertEqual(clip_schema['properties']['tracks']['maxItems'], expected)


if __name__ == '__main__':
    unittest.main()
