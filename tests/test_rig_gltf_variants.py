import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_gltf_variants import attach_variants, read_variants


class VariantsTests(unittest.TestCase):
    def setUp(self):
        self.document = {
            'asset': {'version': '2.0'},
            'materials': [{}, {}, {}],
            'extensionsUsed': ['EXT_other', 'KHR_materials_variants'],
            'extensions': {'EXT_other': {'root': True}},
            'meshes': [
                {'primitives': [{'material': 0, 'extensions': {'EXT_other': {'a': 1}}}, {}]},
                {'primitives': [{'material': 1}]},
            ],
        }
        self.variants = ['red', 'blue', 'steel']
        self.assignments = [
            {'mesh': 0, 'primitive': 0, 'mappings': [
                {'material': 1, 'variants': ['red', 'blue']},
                {'material': 2, 'variants': ['steel']}]},
            {'mesh': 1, 'primitive': 0, 'mappings': [
                {'material': 2, 'variants': ['red']},
                {'material': 0, 'variants': ['blue']}]},
        ]

    def test_roundtrip_preserves_other_content_and_input(self):
        original = copy.deepcopy(self.document)
        result = attach_variants(self.document, self.variants, self.assignments)
        self.assertEqual(self.document, original)
        self.assertEqual(read_variants(result), (self.variants, self.assignments))
        self.assertEqual(result['extensionsUsed'], ['EXT_other', 'KHR_materials_variants'])
        self.assertEqual(result['extensions']['EXT_other'], {'root': True})
        self.assertEqual(result['meshes'][0]['primitives'][0]['extensions']['EXT_other'], {'a': 1})
        self.assertEqual(result['meshes'][0]['primitives'][1], {})
        self.assertEqual(result['meshes'][1]['primitives'][0]['material'], 1)
        self.assertEqual(result['extensions']['KHR_materials_variants']['variants'],
                         [{'name': name} for name in self.variants])

    def test_empty_variant_name_roundtrip_and_replacement(self):
        ext = 'KHR_materials_variants'
        doc = self.document
        doc['extensions'][ext] = {'variants': [{'name': ''}]}
        doc['meshes'][0]['primitives'][0]['extensions'][ext] = {
            'mappings': [{'material': 1, 'variants': [0]}]}

        names, assignments = read_variants(doc)
        self.assertEqual(names, [''])
        self.assertEqual(assignments, [{'mesh': 0, 'primitive': 0, 'mappings': [
            {'material': 1, 'variants': ['']}]}])
        self.assertEqual(attach_variants(doc, names, assignments), doc)

        assignments[0]['mappings'][0]['variants'] = ['red']
        replaced = attach_variants(doc, ['red'], assignments)
        self.assertEqual(read_variants(replaced), (['red'], assignments))

    def test_invalid_input_rejected_without_mutation(self):
        cases = [
            (['red', 'red'], self.assignments),
            (['', ''], []),
            ([None], []),
            (self.variants, [{'mesh': 2, 'primitive': 0, 'mappings': []}]),
            (self.variants, [{'mesh': 0, 'primitive': -1, 'mappings': []}]),
            (self.variants, [{'mesh': 0, 'primitive': 0, 'mappings': [{'material': 3, 'variants': ['red']}]}]),
            (self.variants, [{'mesh': 0, 'primitive': 0, 'mappings': [{'material': 0, 'variants': ['missing']}]}]),
            (self.variants, [{'mesh': 0, 'primitive': 0, 'mappings': [{'material': 0, 'variants': ['red']}, {'material': 1, 'variants': ['red']}]}]),
            (self.variants, self.assignments + [self.assignments[0]]),
        ]
        for names, assignments in cases:
            with self.subTest(names=names, assignments=assignments):
                before = copy.deepcopy(self.document)
                with self.assertRaises(ValueError):
                    attach_variants(self.document, names, assignments)
                self.assertEqual(self.document, before)

    def test_invalid_serialized_references_and_duplicate_names(self):
        doc = attach_variants(self.document, self.variants, self.assignments)
        def root(d): return d['extensions']['KHR_materials_variants']['variants']
        def mappings(d): return d['meshes'][0]['primitives'][0]['extensions']['KHR_materials_variants']['mappings']
        mutations = [
            lambda d: root(d).append({'name': 'red'}),
            lambda d: mappings(d)[0].update(material=True),
            lambda d: mappings(d)[0].update(material=3),
            lambda d: mappings(d)[0].update(variants=[3]),
            lambda d: mappings(d)[0].update(variants=[-1]),
            lambda d: mappings(d)[1].update(variants=[0]),
            lambda d: d['meshes'][0]['primitives'][0].update(material=4),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                bad = copy.deepcopy(doc)
                mutate(bad)
                with self.assertRaises(ValueError):
                    read_variants(bad)

    def test_serialized_integral_float_indices_roundtrip_with_metadata(self):
        ext = 'KHR_materials_variants'
        doc = json.loads('''{
            "materials": [{}],
            "extensions": {"KHR_materials_variants": {
                "variants": [{"name": "red", "extras": {"root": 1}}]}},
            "meshes": [{"primitives": [{"material": 0.0, "extensions": {
                "KHR_materials_variants": {"extras": {"payload": 2},
                    "mappings": [{"material": 0e0, "variants": [0e0],
                                  "extras": {"mapping": 3}}]}}}]}]
        }''')
        original = copy.deepcopy(doc)
        names, assignments = read_variants(doc)
        self.assertEqual(assignments, [{'mesh': 0, 'primitive': 0, 'mappings': [
            {'material': 0, 'variants': ['red']}]}])
        self.assertIs(type(assignments[0]['mappings'][0]['material']), int)
        assignments[0]['mesh'] = 0.0
        assignments[0]['primitive'] = 0.0
        assignments[0]['mappings'][0]['material'] = 0.0
        result = attach_variants(doc, names, assignments)
        self.assertEqual(doc, original)
        self.assertEqual(result['extensions'][ext]['variants'][0]['extras'], {'root': 1})
        payload = result['meshes'][0]['primitives'][0]['extensions'][ext]
        self.assertEqual(payload['extras'], {'payload': 2})
        self.assertEqual(payload['mappings'][0]['extras'], {'mapping': 3})
        self.assertIs(type(payload['mappings'][0]['material']), int)
        self.assertEqual(read_variants(result)[0], names)

    def test_invalid_numeric_indices_rejected(self):
        doc = attach_variants(self.document, self.variants, self.assignments)
        ext = 'KHR_materials_variants'
        for value in (True, False, 0.5, -0.5, float('inf'), float('nan'), 3.0):
            for field in ('default', 'material', 'variant'):
                with self.subTest(value=value, field=field):
                    bad = copy.deepcopy(doc)
                    primitive = bad['meshes'][0]['primitives'][0]
                    mapping = primitive['extensions'][ext]['mappings'][0]
                    if field == 'default':
                        primitive['material'] = value
                    elif field == 'material':
                        mapping['material'] = value
                    else:
                        mapping['variants'] = [value]
                    with self.assertRaises(ValueError):
                        read_variants(bad)
                    with self.assertRaises(ValueError):
                        attach_variants(bad, self.variants, self.assignments)
        for value in (True, 0.5, float('inf'), float('nan')):
            for field in ('mesh', 'primitive', 'material'):
                with self.subTest(value=value, assignment_field=field):
                    assignments = copy.deepcopy(self.assignments)
                    if field == 'material':
                        assignments[0]['mappings'][0][field] = value
                    else:
                        assignments[0][field] = value
                    with self.assertRaises(ValueError):
                        attach_variants(self.document, self.variants, assignments)

    def test_registration_is_unique_and_empty_data_removes_extension(self):
        self.document['extensionsUsed'].append('KHR_materials_variants')
        doc = attach_variants(self.document, self.variants, self.assignments)
        self.assertEqual(doc['extensionsUsed'], ['EXT_other', 'KHR_materials_variants'])
        empty = attach_variants(doc, [], [])
        self.assertEqual(read_variants(empty), ([], []))
        self.assertEqual(empty['extensionsUsed'], ['EXT_other'])

    def test_removal_cleans_used_and_required_registrations(self):
        for other in (False, True):
            with self.subTest(other=other):
                doc = attach_variants({'materials': [], 'meshes': []}, ['red'], [])
                doc['extensionsRequired'] = ['KHR_materials_variants']
                if other:
                    doc['extensionsUsed'].insert(0, 'EXT_other')
                    doc['extensionsRequired'].insert(0, 'EXT_other')
                removed = attach_variants(doc, [], [])
                for field in ('extensionsUsed', 'extensionsRequired'):
                    if other:
                        self.assertEqual(removed[field], ['EXT_other'])
                    else:
                        self.assertNotIn(field, removed)

    def test_metadata_follows_semantic_identity(self):
        ext = 'KHR_materials_variants'
        doc = attach_variants(self.document, self.variants, self.assignments)
        root = doc['extensions'][ext]
        root['extras'] = {'root': True}
        root['variants'][0].update(extras={'variant': 'red'}, extensions={'EXT_other': {'v': 1}})
        payload = doc['meshes'][0]['primitives'][0]['extensions'][ext]
        payload.update(extras={'primitive': True}, extensions={'EXT_other': {'p': 1}})
        payload['mappings'][0].update(extras={'mapping': True}, extensions={'EXT_other': {'m': 1}})
        original = copy.deepcopy(doc)
        names, assignments = read_variants(doc)
        names.reverse()
        assignments[0]['mappings'].reverse()
        assignments[0]['mappings'][1]['variants'].reverse()
        result = attach_variants(doc, names, assignments)
        self.assertEqual(doc, original)
        new_root = result['extensions'][ext]
        self.assertEqual(new_root['extras'], {'root': True})
        self.assertEqual(new_root['variants'][2], root['variants'][0])
        new_payload = result['meshes'][0]['primitives'][0]['extensions'][ext]
        self.assertEqual(new_payload['extras'], payload['extras'])
        self.assertEqual(new_payload['extensions'], payload['extensions'])
        self.assertEqual(new_payload['mappings'][1]['extras'], {'mapping': True})
        self.assertEqual(new_payload['mappings'][1]['extensions'], {'EXT_other': {'m': 1}})
        self.assertEqual(read_variants(result), (names, assignments))
        assignments[0]['mappings'][1]['material'] = 0
        changed = attach_variants(doc, names, assignments)
        mapping = changed['meshes'][0]['primitives'][0]['extensions'][ext]['mappings'][1]
        self.assertNotIn('extras', mapping)
        self.assertNotIn('extensions', mapping)

    def test_no_extension_and_replacement(self):
        self.assertEqual(read_variants(self.document), ([], []))
        doc = attach_variants(self.document, self.variants, self.assignments)
        replaced = attach_variants(doc, ['new'], [{'mesh': 0, 'primitive': 1, 'mappings': [{'material': 0, 'variants': ['new']}]}])
        self.assertEqual(read_variants(replaced), (['new'], [{'mesh': 0, 'primitive': 1, 'mappings': [{'material': 0, 'variants': ['new']}]}]))
        self.assertEqual(replaced['meshes'][0]['primitives'][0]['extensions'], {'EXT_other': {'a': 1}})


if __name__ == '__main__':
    unittest.main()
