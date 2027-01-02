"""Offline OpenCAD recipe previews round-trip through actual GLB bytes."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from rig_import import load_character_model
from rig_geometry import analyze_geometry
from studio_param_preview import build_preview


def recipe():
    return {
        'schema_version': 1,
        'kind': 'opencad-recipe',
        'id': 'preview-box',
        'parameters': {
            'width': {'default': 10, 'min': 1, 'max': 100},
            'depth': {'default': 20, 'min': 1, 'max': 100},
            'height': {'default': 30, 'min': 1, 'max': 100},
        },
        'operations': [{
            'id': 'body', 'op': 'box',
            'width': {'param': 'width'},
            'depth': {'param': 'depth'},
            'height': {'param': 'height'},
        }],
        'result': 'body',
    }


def decode(preview, directory):
    """Decode the returned bytes through the normal Model3D GLB loader."""
    payload = preview['glb']
    if not isinstance(payload, bytes):
        raise AssertionError('preview GLB must be returned as in-memory bytes')
    path = Path(directory) / 'preview.glb'
    path.write_bytes(payload)
    return load_character_model(path).geometry


class StudioParamPreviewTests(unittest.TestCase):
    def test_box_preview_decodes_and_reports_encoded_topology(self):
        source = recipe()
        original = copy.deepcopy(source)
        preview = build_preview(source, unit='mm')

        self.assertEqual(source, original)
        self.assertIn('tessellated', preview['kind'].lower())
        self.assertIsInstance(preview['glb'], bytes)
        with tempfile.TemporaryDirectory() as directory:
            geometry = decode(preview, directory)
        measured = analyze_geometry(geometry)
        np.testing.assert_allclose(measured['dimensions_m'], [0.01, 0.03, 0.02], atol=1e-7)
        self.assertEqual(preview['unit'], 'mm')
        self.assertEqual(preview['dimensions_m'], measured['dimensions_m'])
        self.assertNotIn('dimensions', preview)
        self.assertEqual(preview['triangles'], geometry.triangle_count)
        self.assertEqual(preview['triangles'], 12)
        # The box has a closed, consistently wound two-manifold surface.
        self.assertTrue(preview['manifold'])

    def test_validated_override_changes_decoded_dimensions_without_mutating_recipe(self):
        source = recipe()
        original = copy.deepcopy(source)
        before = build_preview(source, unit='mm')
        after = build_preview(source, unit='mm', overrides={'width': 40})

        self.assertEqual(source, original)
        self.assertNotEqual(before['dimensions_m'], after['dimensions_m'])
        with tempfile.TemporaryDirectory() as directory:
            geometry = decode(after, directory)
        measured = analyze_geometry(geometry)
        np.testing.assert_allclose(measured['dimensions_m'], [0.04, 0.03, 0.02], atol=1e-7)
        np.testing.assert_allclose(after['dimensions_m'], measured['dimensions_m'], atol=1e-7)
        self.assertEqual(after['triangles'], geometry.triangle_count)

    def test_rejects_missing_or_unsupported_units_and_out_of_bounds_override(self):
        source = recipe()
        for kwargs in ({}, {'unit': None}, {'unit': 'parsec'}, {'unit': 'mm', 'overrides': {'width': 101}}):
            with self.subTest(kwargs=kwargs), self.assertRaises(RigError):
                build_preview(source, **kwargs)

    def test_rejects_boolean_recipe_result_instead_of_approximating_it(self):
        source = recipe()
        source['operations'].extend([
            {'id': 'other', 'op': 'box', 'width': 2, 'depth': 2, 'height': 2},
            {'id': 'combined', 'op': 'union', 'left': 'body', 'right': 'other'},
        ])
        source['result'] = 'combined'
        with self.assertRaises(RigError):
            build_preview(source, unit='mm')

    def test_temporary_export_artifacts_are_removed_even_when_export_fails(self):
        # The builder owns any disk staging needed by the existing GLB exporter.
        # Observe temporary directories around a forced exporter failure.
        source = recipe()
        with tempfile.TemporaryDirectory() as parent:
            real_mkdtemp = tempfile.mkdtemp
            def in_parent(suffix=None, prefix=None, dir=None):
                return real_mkdtemp(suffix=suffix, prefix=prefix, dir=parent)

            with patch('tempfile.mkdtemp', side_effect=in_parent):
                with self.assertRaises((RigError, OSError, RuntimeError)):
                    with patch('model3d_interchange._export_mesh', side_effect=RuntimeError('forced export failure')):
                        build_preview(source, unit='mm')
            self.assertEqual(list(Path(parent).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
