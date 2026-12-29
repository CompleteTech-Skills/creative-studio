"""Focused offline compatibility checks for the template preset catalog."""
import ast
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from rig_errors import RigError
from scene3d_catalog import PRESETS, catalog, template_objects
from scene3d_environment import plan


def recipe(preset, *, seed=7, scale=1, detail=12, budget=128, **parameters):
    values = dict(preset=preset, scale=scale, detail=detail)
    values.update(parameters)
    return dict(id='equivalence', version=1, seed=seed, generator='template',
                parameters=values, budget=budget)


def mesh_value(mesh):
    return dict(vertices=mesh.vertices, triangles=mesh.triangles,
                texcoords=mesh.texcoords)


def object_value(item):
    return dict(id=item['id'], position=item['position'], rotation=item['rotation'],
                mesh=mesh_value(item['mesh']),
                lods=[mesh_value(lod) for lod in item.get('lods', [])])


def output_digest(objects):
    payload = json.dumps([object_value(item) for item in objects], sort_keys=True,
                         separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


class CatalogEquivalenceTests(unittest.TestCase):
    def test_dispatch_is_one_flat_match_with_nineteen_sibling_cases(self):
        source = Path(__file__).resolve().parents[1] / 'scripts' / 'scene3d_catalog.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == 'template_objects')
        self.assertEqual(sum(isinstance(node, ast.If) for node in ast.walk(function)), 0)
        matches = [node for node in ast.walk(function) if isinstance(node, ast.Match)]
        self.assertEqual(len(matches), 1)
        self.assertEqual(len(matches[0].cases), 19)

    def test_all_presets_and_seed_scale_detail_variants_are_complete_and_deterministic(self):
        self.assertEqual(len(PRESETS), 21)
        for name in PRESETS:
            for variant in ({}, {'seed': 42}, {'seed': 991, 'scale': 1.75, 'detail': 18}):
                with self.subTest(preset=name, variant=variant):
                    first = plan(recipe(name, **variant))
                    second = plan(recipe(name, **variant))
                    self.assertEqual(output_digest(first), output_digest(second))
                    self.assertGreater(len(first), 0)
                    self.assertEqual(len({item['id'] for item in first}), len(first))
                    self.assertTrue(all(item['mesh'].vertices and item['mesh'].triangles
                                        for item in first))

    def test_representative_ordered_geometry_values(self):
        village = plan(recipe('village'))
        self.assertEqual([item['id'] for item in village[:3]],
                         ['equivalence-land-ground', 'equivalence-house-0-floor-0',
                          'equivalence-house-0-ceiling-0'])
        well = next(item for item in village if item['id'] == 'equivalence-well-mesh')
        self.assertEqual(well['position'], [0.0, 0.6, 0.0])
        self.assertEqual(well['mesh'].vertices[0], [1.4, -0.6, 0.0])
        self.assertEqual(well['mesh'].triangles[0], [0, 12, 13])
        self.assertIsNone(well['mesh'].texcoords)

        station = plan(recipe('space-station'))
        ring = next(item for item in station if item['id'] == 'equivalence-technical-ring-0-mesh')
        self.assertEqual(ring['position'], [0.0, 1.5, 0.0])
        self.assertEqual(ring['rotation'], [0, 0, 0.7071067811865476, 0.7071067811865476])
        self.assertGreater(len(ring['mesh'].vertices), 90)

    def test_returned_geometry_and_catalog_schema_are_independent(self):
        original = plan(recipe('castle'))
        expected_vertex = original[0]['mesh'].vertices[0][:]
        original[0]['mesh'].vertices[0][0] += 1234
        self.assertEqual(plan(recipe('castle'))[0]['mesh'].vertices[0], expected_vertex)

        schemas = catalog()
        schemas[0]['input_schema']['properties']['scale']['maximum'] = 1234
        self.assertEqual(catalog()[0]['input_schema']['properties']['scale']['maximum'], 10)

    def test_unknown_preset_error_and_node_budget_failure(self):
        invalid = recipe('castle')
        invalid['parameters']['preset'] = 'unknown'
        with self.assertRaises(RigError) as caught:
            plan(invalid)
        self.assertEqual(caught.exception.report['code'], 'SCENE3D_EDIT')
        self.assertEqual(str(caught.exception), 'Unknown environment template.')

        with self.assertRaises(RigError) as caught:
            plan(recipe('castle', budget=3))
        self.assertEqual(caught.exception.report['code'], 'SCENE3D_LAYOUT')
        self.assertEqual(str(caught.exception), 'Template node budget exceeded.')


if __name__ == '__main__':
    unittest.main()
