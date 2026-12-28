"""Offline validation of the bounded OpenCAD recipe subset."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from jsonschema import Draft202012Validator
from rig_errors import RigError
import opencad_recipes as recipes


def drilled_block():
    return {'schema_version': 1, 'kind': 'opencad-recipe', 'id': 'drilled-block',
            'parameters': {'width': {'default': 10, 'min': 1, 'max': 20},
                           'bore': {'default': 2, 'min': 0.5, 'max': 5}},
            'operations': [
                {'id': 'block', 'op': 'box', 'width': {'param': 'width'}, 'depth': 8, 'height': 4},
                {'id': 'drill', 'op': 'cylinder', 'radius': {'param': 'bore'}, 'height': 4},
                {'id': 'drilled', 'op': 'cut', 'left': 'block', 'right': 'drill'},
                {'id': 'ball', 'op': 'sphere', 'radius': 1},
                {'id': 'combined', 'op': 'union', 'left': 'drilled', 'right': 'ball'},
                {'id': 'result', 'op': 'intersect', 'left': 'combined', 'right': 'block'}],
            'result': 'result'}


class RecipeTests(unittest.TestCase):
    def setUp(self):
        self.recipe = drilled_block()

    def rejected(self, value, overrides=None):
        with self.assertRaises(RigError):
            recipes.validate_recipe(value, overrides)

    def test_schema_and_repeat_without_mutation(self):
        schema = recipes.recipe_schema()
        Draft202012Validator.check_schema(schema)
        self.assertFalse(list(Draft202012Validator(schema).iter_errors(self.recipe)))
        original = copy.deepcopy(self.recipe)
        overrides = {'width': 12}
        first = recipes.validate_recipe(self.recipe, overrides)
        self.assertEqual(first, recipes.validate_recipe(self.recipe, overrides))
        self.assertEqual(first['parameters']['width']['default'], 12)
        self.assertEqual(self.recipe, original)
        self.assertEqual(overrides, {'width': 12})
        first['operations'][0]['width']['param'] = 'changed'
        self.assertEqual(self.recipe, original)
        self.assertEqual(recipes.validate_recipe(self.recipe), original)

    def test_bad_dimensions_and_parameters(self):
        for value in (0, -1, True, float('inf'), float('nan'), 'width', {'param': 'missing'}, {'param': 'width', 'x': 1}):
            with self.subTest(value=value):
                item = copy.deepcopy(self.recipe)
                item['operations'][0]['width'] = value
                self.rejected(item)
        for value in (0, -1, True, float('inf'), float('nan'), 21, '3'):
            with self.subTest(override=value):
                self.rejected(self.recipe, {'width': value})
        self.rejected(self.recipe, {'unknown': 1})
        for change in ({'min': 0}, {'min': 11}, {'max': 9}, {'default': True}, {'max': 1e10}):
            item = copy.deepcopy(self.recipe)
            item['parameters']['width'].update(change)
            self.rejected(item)

    def test_override_does_not_change_shared_parameter_specs(self):
        shared = {'default': 2, 'min': 1, 'max': 20}
        self.recipe['parameters'] = {'width': shared, 'bore': shared}
        original = copy.deepcopy(self.recipe)
        overrides = {'width': 12}
        result = recipes.validate_recipe(self.recipe, overrides)
        self.assertEqual(result['parameters']['width']['default'], 12)
        self.assertEqual(result['parameters']['bore']['default'], 2)
        self.assertEqual(self.recipe, original)
        self.assertEqual(overrides, {'width': 12})

    def test_closed_fields_operations_and_identifiers(self):
        for mutate in (
            lambda v: v.update(extra=1),
            lambda v: v['operations'][0].update(extra=1),
            lambda v: v['parameters']['width'].update(extra=1),
            lambda v: v['operations'][0].update(op='cone'),
            lambda v: v['operations'][0].update(id='invalid\n'),
            lambda v: v['operations'][1].update(id='block'),
            lambda v: v.update(result='missing'),
            lambda v: v.update(schema_version=True),
            lambda v: v.update(operations=[]),
            lambda v: v.update(operations=v['operations'] * (recipes.MAX_OPERATIONS + 1)),
        ):
            item = copy.deepcopy(self.recipe)
            mutate(item)
            with self.subTest(item=item):
                self.rejected(item)

    def test_operands_must_resolve_earlier_and_cannot_cycle(self):
        for left, right in (('missing', 'drill'), ('drilled', 'drill'),
                            ('combined', 'drill'), ('block', 'result')):
            item = copy.deepcopy(self.recipe)
            item['operations'][2].update(left=left, right=right)
            with self.subTest(left=left, right=right):
                self.rejected(item)


if __name__ == '__main__':
    unittest.main()
