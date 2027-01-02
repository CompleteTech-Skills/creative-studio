"""Opt-in reference suggestions preserve extraction and bridge contracts."""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from bridge_2d_identity_extract import extract_reference
from bridge_reference_hints import apply_framing, build_hints, recommend_framing
from bridge_2d3d_contracts import validate_request
from asset_contracts import hash_object
from lookdev_contracts import validate_resource
from profile_spec import validate_profile


def provenance():
    return dict(origin='derived', tool='reference-hints-test',
                created_at='2026-12-30T00:00:00Z', source_hashes=['a' * 64],
                attribution='Caller supplied test source',
                license=dict(identifier='CC0-1.0', source='caller supplied'))


class BridgeReferenceHintsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'offset.png'
        image = Image.new('RGBA', (8, 10), (0, 0, 0, 0))
        image.putpixel((2, 1), (255, 0, 0, 255))
        image.putpixel((3, 2), (255, 0, 0, 100))
        image.putpixel((4, 6), (0, 0, 255, 1))
        image.save(self.path)
        self.extracted = extract_reference(self.path, {'coat': '#808080'})

    def test_cli_measurements_and_palette_remain_compatible_on_offset_fixture(self):
        palette_path = Path(self.tmp.name) / 'palette.json'
        palette_path.write_text(json.dumps({'coat': '#808080'}), encoding='utf-8')
        run = subprocess.run([sys.executable, str(ROOT / 'scripts/bridge_2d_identity_extract.py'),
                              str(self.path), '--palette-json', str(palette_path)],
                             check=True, capture_output=True, text=True)
        result = json.loads(run.stdout)
        self.assertEqual(result['image_size'], [8, 10])
        self.assertEqual(result['bounds'], [2, 1, 5, 7])
        self.assertEqual(result['aspect_ratio'], 0.5)
        self.assertEqual(result['bottom_margin_pixels'], 3)
        self.assertEqual(result['histogram'], [dict(hex='#FF0000', count=2),
                                               dict(hex='#0000FF', count=1)])
        self.assertEqual(result['suggested_colors'][0]['name'], 'coat')
        self.assertEqual(result['suggested_colors'][0]['linear_srgb'],
                         [0.21586050011389926] * 3)

    def test_suggestions_are_bounded_identity_first_and_use_linear_once(self):
        hints = build_hints(self.extracted, provenance=provenance(), max_swatches=2,
                            canvas_size=[100, 100], bottom_margin_pixels=3)
        materials = hints['material_resources']
        self.assertEqual(len(materials), 2)
        self.assertEqual([m['id'] for m in materials], ['reference-1', 'reference-2'])
        self.assertEqual(materials[0]['surface']['base_color'],
                         [*self.extracted['suggested_colors'][0]['linear_srgb'], 1.0])
        for material in materials:
            self.assertEqual(material['surface']['base_color_space'], 'linear-srgb')
            self.assertEqual(material['provenance'], provenance())
            validate_resource(material)

    def test_provenance_required_and_each_resource_validated(self):
        with self.assertRaises((TypeError, ValueError)):
            build_hints(self.extracted, canvas_size=[100, 100], bottom_margin_pixels=3, max_swatches=2)
        with patch('bridge_reference_hints.validate_resource', wraps=validate_resource) as validate:
            hints = build_hints(self.extracted, provenance=provenance(), max_swatches=3,
                               canvas_size=[100, 100], bottom_margin_pixels=3)
        self.assertEqual(validate.call_count, len(hints['material_resources']))

    def test_framing_recommendation_uses_bounds_and_applies_to_caller_request(self):
        profile = validate_profile({'schema_version': 1, 'id': 'hints-test',
            'layout': {'columns': 1, 'cell_width': 100, 'cell_height': 100},
            'states': [{'id': 'idle', 'frames': 1, 'durations': [100], 'purpose': 'rest'}]})
        request = {'schema_version': 1, 'kind': 'bridge-3d-to-2d-spec',
                   'source': {'kind': 'RigAsset', 'sha256': 'a' * 64, 'derived_from_3d': True},
                   'profile_sha256': hash_object(profile), 'clips': {'idle': 'rest'},
                   'camera': {'azimuth_degrees': 17, 'elevation_degrees': 4}, 'margin': 0.1,
                   'supersample': 1, 'resampling': 'nearest'}
        original = copy.deepcopy(request)
        recommendation = recommend_framing(self.extracted, [100, 100], bottom_margin_pixels=3)
        self.assertEqual(recommendation['source_bounds'], [2, 1, 5, 7])
        self.assertEqual(recommendation['canvas_size'], [100, 100])
        self.assertEqual(recommendation['bottom_margin_pixels'], 3)
        updated = apply_framing(request, recommendation)
        self.assertIn('margin', updated)
        self.assertEqual(updated['camera'], original['camera'])
        self.assertEqual(request, original)
        self.assertNotIn('physical_size', recommendation)
        self.assertEqual(validate_request(updated, profile, {'rest'}), updated)

    def test_excessive_counts_and_invalid_inputs_are_rejected(self):
        for count in (0, -1, 33, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                build_hints(self.extracted, provenance=provenance(), max_swatches=count,
                            canvas_size=[100, 100], bottom_margin_pixels=3)
        invalid = copy.deepcopy(self.extracted)
        invalid['bounds'] = [2, 1, 99, 7]
        with self.assertRaises(ValueError):
            recommend_framing(invalid, [100, 100], bottom_margin_pixels=3)
        with self.assertRaises(ValueError):
            recommend_framing(self.extracted, [0, 100], bottom_margin_pixels=3)
        with self.assertRaises(ValueError):
            apply_framing({'camera': None}, {'bad': True})


if __name__ == '__main__':
    unittest.main()
