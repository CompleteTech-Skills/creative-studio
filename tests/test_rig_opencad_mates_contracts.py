"""Standalone CAD datum and mate graph admission tests."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

from jsonschema import Draft202012Validator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import opencad_mates_contracts as contracts


def fixture():
    def datum(name, kind, point, direction=None):
        result = dict(id=name, type=kind, point_m=point)
        if direction is not None:
            result['direction'] = direction
        return result
    sets = [dict(schema_version=1, kind='cad-datum-set', part_id=part,
                 datums=[datum('axis', 'axis', [0, 0, 0], [0, 0, 1]),
                         datum('face', 'plane', [0, 0, 0], [0, 0, 1])])
            for part in ('base', 'flange', 'cap')]
    graph = dict(schema_version=1, kind='cad-mate-graph', grounded_part_id='base',
                 mates=[dict(type='coaxial', part_a='base', datum_a='axis', part_b='flange', datum_b='axis', flip_normal=False),
                        dict(type='coplanar', part_a='base', datum_a='face', part_b='flange', datum_b='face', flip_normal=True, offset_m=0.01),
                        dict(type='coaxial', part_a='flange', datum_a='axis', part_b='cap', datum_b='axis'),
                        dict(type='coaxial', part_a='cap', datum_a='axis', part_b='base', datum_b='axis')])
    return sets, graph


class MateContractsTest(unittest.TestCase):
    def test_identifiers_reject_trailing_newlines(self):
        schemas = contracts.schemas()
        for field in ('part_id', 'datum_id', 'grounded_part_id',
                      'part_a', 'part_b', 'datum_a', 'datum_b'):
            with self.subTest(field=field):
                sets, graph = fixture()
                if field == 'part_id':
                    sets[0]['part_id'] += '\n'
                    graph['grounded_part_id'] += '\n'
                    for mate in graph['mates']:
                        for key in ('part_a', 'part_b'):
                            if mate[key] == 'base':
                                mate[key] += '\n'
                    document, kind = sets[0], 'cad-datum-set'
                elif field == 'datum_id':
                    duplicate = deepcopy(sets[0]['datums'][0])
                    duplicate['id'] += '\n'
                    sets[0]['datums'].append(duplicate)
                    document, kind = sets[0], 'cad-datum-set'
                elif field == 'grounded_part_id':
                    graph[field] += '\n'
                    document, kind = graph, 'cad-mate-graph'
                else:
                    graph['mates'][0][field] += '\n'
                    document, kind = graph, 'cad-mate-graph'
                self.assertFalse(Draft202012Validator(schemas[kind]).is_valid(document))
                with self.assertRaises(ValueError):
                    contracts.validate_mate_graph(graph, sets)

    def test_schemas_and_anchored_loop(self):
        sets, graph = fixture()
        schemas = contracts.schemas()
        for schema in schemas.values():
            Draft202012Validator.check_schema(schema)
        for datum_set in sets:
            Draft202012Validator(schemas['cad-datum-set']).validate(datum_set)
        Draft202012Validator(schemas['cad-mate-graph']).validate(graph)
        contracts.validate_mate_graph(graph, sets)

    def test_refusals(self):
        def bad(mutator):
            sets, graph = fixture()
            mutator(sets, graph)
            with self.assertRaises(ValueError):
                contracts.validate_mate_graph(graph, sets)
        cases = [
            lambda s, g: g.update(grounded_part_id='missing'),
            lambda s, g: s.append(deepcopy(s[0])),
            lambda s, g: s[0]['datums'].append(deepcopy(s[0]['datums'][0])),
            lambda s, g: s[0]['datums'][0].update(direction=[0, 0, 2]),
            lambda s, g: s[0]['datums'][0].update(direction=[0, 0, float('nan')]),
            lambda s, g: s[0]['datums'][0].update(point_m=[0, float('inf'), 0]),
            lambda s, g: g['mates'][0].update(offset_m=float('inf')),
            lambda s, g: g['mates'][0].update(part_b='base'),
            lambda s, g: g['mates'][0].update(part_b='missing'),
            lambda s, g: g['mates'][0].update(datum_b='missing'),
            lambda s, g: g['mates'][0].update(datum_b='face'),
            lambda s, g: g['mates'][0].update(angle_rad=0.2),
            lambda s, g: g.pop('grounded_part_id'),
        ]
        for mutate in cases:
            with self.subTest(mutate=mutate):
                bad(mutate)

    def test_other_mate_types(self):
        sets, graph = fixture()
        sets[0]['datums'].extend([dict(id='p', type='point', point_m=[0, 0, 0]),
                                  dict(id='bolt', type='bolt_circle', point_m=[0, 0, 0], direction=[0, 0, 1])])
        sets[1]['datums'].extend(deepcopy(sets[0]['datums'][2:]))
        graph['mates'] = [dict(type='distance_offset', part_a='base', datum_a='p', part_b='flange', datum_b='p', offset_m=0.1),
                          dict(type='angle_offset', part_a='base', datum_a='face', part_b='flange', datum_b='face', angle_rad=0.5),
                          dict(type='gear_mesh', part_a='base', datum_a='bolt', part_b='flange', datum_b='bolt')]
        contracts.validate_mate_graph(graph, sets)


if __name__ == '__main__':
    unittest.main()
