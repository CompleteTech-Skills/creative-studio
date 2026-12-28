import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_gltf_variants import attach_variants, read_variants


class VariantsTests(unittest.TestCase):
    def test_duplicate_names_roundtrip_and_reorder(self):
        ext = 'KHR_materials_variants'
        doc = {
            'materials': [{}, {}], 'extensionsUsed': [ext],
            'extensions': {ext: {'variants': [
                {'name': 'red', 'extras': {'id': 1}},
                {'name': 'red', 'extras': {'id': 2}}]}},
            'meshes': [{'primitives': [{'extensions': {ext: {'mappings': [
                {'material': 0, 'variants': [0], 'extras': {'id': 1}},
                {'material': 1, 'variants': [1], 'extras': {'id': 2}}]}}}]}],
        }
        original = copy.deepcopy(doc)
        entries, assignments = read_variants(doc)
        self.assertEqual(entries, doc['extensions'][ext]['variants'])
        self.assertEqual([m['variants'] for m in assignments[0]['mappings']], [[0], [1]])
        self.assertEqual(attach_variants(doc, entries, assignments), doc)
        entries.reverse()
        for mapping in assignments[0]['mappings']:
            mapping['variants'] = [1 - mapping['variants'][0]]
        result = attach_variants(doc, entries, assignments)
        mappings = result['meshes'][0]['primitives'][0]['extensions'][ext]['mappings']
        self.assertEqual([m['extras']['id'] for m in mappings], [1, 2])
        self.assertEqual(read_variants(result), (entries, assignments))
        self.assertEqual(doc, original)

        # Equal names, including empty names, can refer to distinct variants
        # even when the material is the same.
        entries[0]['name'] = entries[1]['name'] = ''
        assignments[0]['mappings'][1]['material'] = 0
        replaced = attach_variants(doc, entries, assignments)
        self.assertEqual(read_variants(replaced), (entries, assignments))
        entries[0]['extras']['id'] = 99
        self.assertEqual(replaced['extensions'][ext]['variants'][0]['extras']['id'], 2)

    def test_reorder_distinguishes_nested_booleans_from_numbers(self):
        ext = 'KHR_materials_variants'
        doc = self.document
        primitive = doc['meshes'][0]['primitives'][0]
        for flag, number in ((True, 1), (False, 0)):
            for material in (0, 1):
                with self.subTest(flag=flag, material=material):
                    doc['extensions'][ext] = {'variants': [
                        {'name': 'red', 'extras': {'ids': [flag]}},
                        {'name': 'red', 'extras': {'ids': [number]}}]}
                    primitive['extensions'][ext] = {'mappings': [
                        {'material': 0, 'variants': [0], 'extras': 'boolean'},
                        {'material': material, 'variants': [1], 'extras': 'number'}]}
                    entries, assignments = read_variants(doc)
                    entries.reverse()
                    entries[0]['extras']['ids'] = [float(number)]
                    assignments[0]['mappings'][0]['variants'] = [1]
                    assignments[0]['mappings'][1]['variants'] = [0]
                    result = attach_variants(doc, entries, assignments)
                    payload = result['meshes'][0]['primitives'][0]['extensions'][ext]
                    self.assertEqual([m.get('extras') for m in payload['mappings']],
                                     ['boolean', 'number'])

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
        self.variants = [{'name': 'red'}, {'name': 'blue'}, {'name': 'steel'}]
        self.assignments = [
            {'mesh': 0, 'primitive': 0, 'mappings': [
                {'material': 1, 'variants': [0, 1]},
                {'material': 2, 'variants': [2]}]},
            {'mesh': 1, 'primitive': 0, 'mappings': [
                {'material': 2, 'variants': [0]},
                {'material': 0, 'variants': [1]}]},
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
                         self.variants)

    def test_empty_variant_name_roundtrip_and_replacement(self):
        ext = 'KHR_materials_variants'
        doc = self.document
        doc['extensions'][ext] = {'variants': [{'name': ''}]}
        doc['meshes'][0]['primitives'][0]['extensions'][ext] = {
            'mappings': [{'material': 1, 'variants': [0]}]}

        names, assignments = read_variants(doc)
        self.assertEqual(names, [{'name': ''}])
        self.assertEqual(assignments, [{'mesh': 0, 'primitive': 0, 'mappings': [
            {'material': 1, 'variants': [0]}]}])
        self.assertEqual(attach_variants(doc, names, assignments), doc)

        assignments[0]['mappings'][0]['variants'] = [0]
        replaced = attach_variants(doc, [{'name': 'red'}], assignments)
        self.assertEqual(read_variants(replaced), ([{'name': 'red'}], assignments))

    def test_invalid_input_rejected_without_mutation(self):
        cases = [
            ([{'name': None}], []),
            (self.variants, [{'mesh': 2, 'primitive': 0, 'mappings': []}]),
            (self.variants, [{'mesh': 0, 'primitive': -1, 'mappings': []}]),
            (self.variants, [{'mesh': 0, 'primitive': 0, 'mappings': [{'material': 3, 'variants': [0]}]}]),
            (self.variants, [{'mesh': 0, 'primitive': 0, 'mappings': [{'material': 0, 'variants': [3]}]}]),
            (self.variants, [{'mesh': 0, 'primitive': 0, 'mappings': [{'material': 0, 'variants': [0]}, {'material': 1, 'variants': [0]}]}]),
            (self.variants, self.assignments + [self.assignments[0]]),
        ]
        for names, assignments in cases:
            with self.subTest(names=names, assignments=assignments):
                before = copy.deepcopy(self.document)
                with self.assertRaises(ValueError):
                    attach_variants(self.document, names, assignments)
                self.assertEqual(self.document, before)

    def test_invalid_serialized_references(self):
        doc = attach_variants(self.document, self.variants, self.assignments)
        def root(d): return d['extensions']['KHR_materials_variants']['variants']
        def mappings(d): return d['meshes'][0]['primitives'][0]['extensions']['KHR_materials_variants']['mappings']
        mutations = [
            lambda d: root(d).append({'name': None}),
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
            {'material': 0, 'variants': [0]}]}])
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
                doc = attach_variants({'materials': [], 'meshes': []}, [{'name': 'red'}], [])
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

    def test_rename_preserves_mapping_extensions(self):
        ext = 'KHR_materials_variants'
        doc = self.document
        doc['extensions'][ext] = {'variants': [{'name': 'red'}]}
        mapping = {'material': 1, 'variants': [0], 'extras': {'id': 7},
                   'extensions': {'EXT_other': {'values': [1]}}}
        doc['meshes'][0]['primitives'][0]['extensions'][ext] = {'mappings': [mapping]}
        original = copy.deepcopy(doc)
        entries, assignments = read_variants(doc)
        entries[0]['name'] = 'green'
        result = attach_variants(doc, entries, assignments, original_indices=[0])
        self.assertEqual(read_variants(result), (entries, assignments))
        payload = result['meshes'][0]['primitives'][0]['extensions'][ext]
        self.assertEqual(payload['mappings'], [mapping])
        payload['mappings'][0]['extensions']['EXT_other']['values'].append(2)
        self.assertEqual(doc, original)

    def test_original_indices_distinguish_edits_from_replacements(self):
        ext = 'KHR_materials_variants'
        doc = attach_variants(self.document, self.variants, self.assignments)
        for mesh in doc['meshes']:
            payload = mesh['primitives'][0]['extensions'][ext]
            for mapping in payload['mappings']:
                mapping['extras'] = list(mapping['variants'])
        entries, assignments = read_variants(doc)
        entries[1]['extras'] = {'updated': True}
        entries[0]['name'] = entries[1]['name']
        entries[0], entries[1] = entries[1], entries[0]
        for mapping in assignments[1]['mappings']:
            mapping['variants'] = [1 - mapping['variants'][0]]
        # The third entry is new even though it equals the old one.
        result = attach_variants(doc, entries, assignments, original_indices=[1.0, 0, None])
        self.assertEqual(read_variants(result), (entries, assignments))
        for mesh, expected in zip(result['meshes'], ([[0, 1], None], [[0], [1]])):
            payload = mesh['primitives'][0]['extensions'][ext]
            self.assertEqual([m.get('extras') for m in payload['mappings']], expected)

    def test_invalid_original_indices(self):
        doc = attach_variants(self.document, self.variants, self.assignments)
        original = copy.deepcopy(doc)
        for indices in ({}, [0], [0, 1, 2, None], [0, 0.0, 2], [True, 1, 2],
                        [-1, 1, 2], [0, 1.5, 2], [0, 1, 3]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                attach_variants(doc, self.variants, self.assignments, original_indices=indices)
        self.assertEqual(doc, original)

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
        for assignment in assignments:
            for mapping in assignment['mappings']:
                mapping['variants'] = [2 - index for index in mapping['variants']]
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
        replaced = attach_variants(doc, [{'name': 'new'}], [{'mesh': 0, 'primitive': 1, 'mappings': [{'material': 0, 'variants': [0]}]}])
        self.assertEqual(read_variants(replaced), ([{'name': 'new'}], [{'mesh': 0, 'primitive': 1, 'mappings': [{'material': 0, 'variants': [0]}]}]))
        self.assertEqual(replaced['meshes'][0]['primitives'][0]['extensions'], {'EXT_other': {'a': 1}})


if __name__ == '__main__':
    unittest.main()
