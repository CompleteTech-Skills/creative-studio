"""Offline OpenCAD build receipt contract and graph integration tests."""
import copy
import json
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from jsonschema import Draft202012Validator
from rig_errors import RigError
import opencad_contracts as contracts
import test_studio_graph_viz as graph_tests


class OpenCADBuildTests(unittest.TestCase):
    def setUp(self):
        self.graph_case = graph_tests.StudioGraphTests('test_opencad_build_with_optional_contracts')
        self.graph_case.setUp()
        self.addCleanup(self.graph_case.doCleanups)
        self.build = self.graph_case.opencad_build()

    def rejected(self, value, code=None):
        with self.assertRaises(RigError) as caught:
            contracts.validate_contract(value)
        if code:
            self.assertEqual(caught.exception.report['code'], code)

    def test_schema_and_bracket(self):
        schemas = contracts.schemas()
        self.assertTrue(schemas)
        schema = next(iter(schemas.values()))
        Draft202012Validator.check_schema(schema)
        self.assertFalse(list(Draft202012Validator(schema).iter_errors(self.build)))
        self.assertEqual(contracts.validate_contract(self.build), self.build)
        schemas.clear()
        self.assertTrue(contracts.schemas())

    def test_graph_with_real_validator(self):
        self.graph_case.test_opencad_build_with_optional_contracts()

    def test_graph_ignores_file_shaped_parameters(self):
        for parameters in (dict(path=1, sha256=2, bytes=3),
                           dict(path='extra.scad', sha256='a' * 64, bytes=3)):
            with self.subTest(parameters=parameters):
                self.build['parameters'] = parameters
                contracts.validate_contract(self.build)
                self.graph_case.write('build.json', self.build)
                self.graph_case.check_opencad()

    def test_graph_includes_optional_spec(self):
        payload = json.dumps({'kind': 'opencad-spec'}).encode()
        digest = self.graph_case.write('spec.json', payload)
        self.build['spec'] = dict(path='spec.json', sha256=digest, bytes=len(payload))
        self.graph_case.write('build.json', self.build)
        statuses, edges = self.graph_case.summary(self.graph_case.graph('build.json'))
        self.assertEqual(set(statuses.values()), {'verified'})
        self.assertEqual(set(edges), {('spec.json', 'build.json'), ('bracket.scad', 'build.json'),
                                     ('lib/screws.scad', 'build.json'), ('build.json', 'bracket.glb')})
        self.assertEqual(self.graph_case.code('spec.json'), 'OPENCAD_KIND')
        self.graph_case.write('spec.json', b'{"kind":"opencad-spec", "changed":true}')
        statuses, _ = self.graph_case.summary(self.graph_case.graph('build.json'))
        self.assertEqual(statuses['spec.json'], 'stale')
        self.assertEqual(statuses['build.json'], 'affected')
        self.assertEqual(statuses['bracket.glb'], 'affected')

    def test_file_paths_cannot_be_directory_ancestors(self):
        for parent, child in (('source', 'output'), ('output', 'source'),
                              ('dependency', 'output'), ('output', 'dependency')):
            with self.subTest(parent=parent, child=child):
                value = copy.deepcopy(self.build)
                records = dict(source=value['source']['file'], dependency=value['dependencies'][0],
                               output=value['artifacts'][0]['file'])
                records[parent]['path'] = 'Folder/Part'
                records[child]['path'] = 'folder/part/nested/file'
                self.rejected(value, 'OPENCAD_PATH')
        value = copy.deepcopy(self.build)
        value['source']['file']['path'] = 'part'
        value['artifacts'][0]['file']['path'] = 'part-two/mesh.glb'
        contracts.validate_contract(value)

    def test_space_padded_device_stems(self):
        for field, path in (('output', 'NUL .glb'), ('source', 'aux .scad'),
                            ('dependency', 'lib/CoNoUt$   .dir.v1/part.scad')):
            with self.subTest(path=path):
                value = copy.deepcopy(self.build)
                records = dict(source=value['source']['file'], dependency=value['dependencies'][0],
                               output=value['artifacts'][0]['file'])
                records[field]['path'] = path
                self.rejected(value)

    def test_component_utf8_byte_limit(self):
        for stem in ('a' * 251, 'é' * 125 + 'a'):
            for pattern in ('out/{}.glb', 'out/{}.dir/mesh.glb'):
                with self.subTest(pattern=pattern, stem=stem):
                    output = self.build['artifacts'][0]['file']
                    output['path'] = pattern.format(stem)
                    contracts.validate_contract(self.build)
                    output['path'] = pattern.format(stem + 'a')
                    self.rejected(self.build, 'OPENCAD_PATH')

    def test_malformed_records(self):
        cases = []
        def case(mutate):
            value = copy.deepcopy(self.build)
            mutate(value)
            cases.append(value)
        case(lambda v: v.pop('source'))
        case(lambda v: v.update(schema_version=2))
        case(lambda v: v.update(kind='opencad-spec'))
        case(lambda v: v['source'].update(format='unknown'))
        case(lambda v: v['source']['file'].update(sha256='a' * 63))
        case(lambda v: v['artifacts'][0]['file'].update(sha256='A' * 64))
        case(lambda v: v['dependencies'][0].update(path='../escape'))
        case(lambda v: v['artifacts'][0]['file'].update(path='CON.glb'))
        case(lambda v: v['artifacts'][0]['file'].update(path='COM¹.glb'))
        case(lambda v: v['dependencies'][0].update(path='LPT²/part.glb'))
        case(lambda v: v['source']['file'].update(path='dir/com³ .scad'))
        case(lambda v: v['coordinates'].update(unit='feet'))
        case(lambda v: v.update(tessellation=dict(deflection=float('nan'), angular=0.2)))
        case(lambda v: v.update(tessellation=dict(deflection=0, angular=0.2)))
        case(lambda v: v.update(artifacts=[]))
        case(lambda v: v['artifacts'].append(copy.deepcopy(v['artifacts'][0])))
        case(lambda v: v['artifacts'][0]['file'].update(path=v['source']['file']['path']))
        case(lambda v: v['parts'].append(copy.deepcopy(v['parts'][0])))
        case(lambda v: v['source']['file'].update(bytes=0))
        case(lambda v: v['coordinates'].update(target={}))
        case(lambda v: v['artifacts'][0].update(format='obj'))
        case(lambda v: v.update(tessellation=dict(deflection=0.1, angular=float('inf'))))
        case(lambda v: v['parts'][0]['bounds_m'].update(minimum=[2, 0, 0]))
        case(lambda v: v['limits'].update(files=1))
        case(lambda v: v.update(extra='unexpected'))
        case(lambda v: v['artifacts'].append(dict(format='glb', file=dict(path='other.glb', sha256='a' * 64, bytes=4))))
        for value in cases:
            with self.subTest(value=value):
                self.rejected(value)
        value = copy.deepcopy(self.build)
        value['parts'] = []
        self.rejected(value, 'OPENCAD_PARTS')

    def test_tessellation_and_case_collisions(self):
        self.build['tessellation'] = dict(deflection=0.1, angular=0.2)
        contracts.validate_contract(self.build)
        self.build['dependencies'][0]['path'] = 'BRACKET.scad'
        self.rejected(self.build)


if __name__ == '__main__':
    unittest.main()
