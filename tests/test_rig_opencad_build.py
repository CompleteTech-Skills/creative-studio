"""Offline OpenCAD build receipt contract and graph integration tests."""
import copy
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
