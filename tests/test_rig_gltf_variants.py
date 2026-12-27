import copy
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

    def test_invalid_input_rejected_without_mutation(self):
        cases = [
            (['red', 'red'], self.assignments),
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

    def test_registration_is_unique_and_empty_data_removes_extension(self):
        self.document['extensionsUsed'].append('KHR_materials_variants')
        doc = attach_variants(self.document, self.variants, self.assignments)
        self.assertEqual(doc['extensionsUsed'], ['EXT_other', 'KHR_materials_variants'])
        empty = attach_variants(doc, [], [])
        self.assertEqual(read_variants(empty), ([], []))
        self.assertEqual(empty['extensionsUsed'], ['EXT_other'])

    def test_no_extension_and_replacement(self):
        self.assertEqual(read_variants(self.document), ([], []))
        doc = attach_variants(self.document, self.variants, self.assignments)
        replaced = attach_variants(doc, ['new'], [{'mesh': 0, 'primitive': 1, 'mappings': [{'material': 0, 'variants': ['new']}]}])
        self.assertEqual(read_variants(replaced), (['new'], [{'mesh': 0, 'primitive': 1, 'mappings': [{'material': 0, 'variants': ['new']}]}]))
        self.assertEqual(replaced['meshes'][0]['primitives'][0]['extensions'], {'EXT_other': {'a': 1}})


if __name__ == '__main__':
    unittest.main()
