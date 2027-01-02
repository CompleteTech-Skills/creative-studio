"""PCB assembly and wire harness v1 document contracts."""
from copy import deepcopy
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from harness_contracts import schemas, validate_contract, validate_pair
from rig_errors import RigError


def board_spec():
    return dict(schema_version=1, kind='pcb-assembly-spec', coordinate_system='canonical_world_m:+Y_up,+Z_forward',
        boards=[dict(id='main', outline_local_m=[[0, 0], [0.1, 0], [0.1, 0.08], [0, 0.08]], thickness_m=0.0016,
                     mounting_holes=[dict(id='h1', position_local_m=[0.005, 0.005], diameter_m=0.003)],
                     components=[dict(id='u1', footprint_local_m=[0.01, 0.01], height_min_m=0.001, height_max_m=0.008)])],
        connectors=[dict(id='j1', board_id='main', pose=dict(translation_world_m=[0.02, 0.02, 0], rotation_xyzw=[0, 0, 0, 1]),
                         pins=[dict(id='1'), dict(id='2')]),
                    dict(id='j2', board_id='main', pose=dict(translation_world_m=[0.08, 0.02, 0], rotation_xyzw=[0, 0, 0, 1]),
                         pins=[dict(id='1'), dict(id='2')])],
        heat_sinks=[dict(id='hs1', board_id='main', width_m=0.02, length_m=0.015, base_thickness_m=0.002,
                         fin_height_m=0.01, fin_thickness_m=0.001, fin_count=8)])


def harness_spec():
    return dict(schema_version=1, kind='wire-harness-spec', wires=[
        dict(id='w1', **{'from': dict(connector_id='j1', pin_id='1'), 'to': dict(connector_id='j2', pin_id='1')}, awg=22,
             outer_diameter_m=0.001, bend_radius_m=0.004, slack_factor=1.1, color='red', guides=[]),
        dict(id='w2', **{'from': dict(connector_id='j1', pin_id='2'), 'to': dict(connector_id='j2', pin_id='2')}, awg=30,
             outer_diameter_m=0.0005, bend_radius_m=0.002, slack_factor=1.0, color='black', guides=[])])


class HarnessContracts(unittest.TestCase):
    def rejects(self, value):
        with self.assertRaises(RigError):
            validate_contract(value)

    def test_schemas_are_independent_draft_2020_12_documents(self):
        result = schemas()
        self.assertEqual(set(result), {'pcb-assembly-spec.schema.json', 'wire-harness-spec.schema.json'})
        for schema in result.values():
            self.assertEqual(schema['$schema'], 'https://json-schema.org/draft/2020-12/schema')
        result['pcb-assembly-spec.schema.json'].clear()
        self.assertIn('$schema', schemas()['pcb-assembly-spec.schema.json'])

    def test_valid_paired_documents(self):
        board, harness = board_spec(), harness_spec()
        self.assertIs(validate_contract(board), board)
        self.assertIs(validate_contract(harness), harness)
        self.assertIs(validate_pair(board, harness), harness)

    def test_duplicate_pin_assignments_absent_boards_and_unknown_pins_fail(self):
        board = board_spec()
        missing_board = board_spec()
        missing_board['connectors'][0]['board_id'] = 'missing'
        self.rejects(missing_board)
        duplicate = harness_spec()
        duplicate['wires'][1]['from']['pin_id'] = '1'
        with self.assertRaises(RigError):
            validate_pair(board, duplicate)
        absent = harness_spec()
        absent['wires'][0]['from']['connector_id'] = 'missing'
        with self.assertRaises(RigError):
            validate_pair(board, absent)
        unknown = harness_spec()
        unknown['wires'][0]['from']['pin_id'] = '9'
        with self.assertRaises(RigError):
            validate_pair(board, unknown)

    def test_schema_objects_are_valid_draft_2020_12(self):
        from jsonschema import Draft202012Validator
        for schema in schemas().values():
            Draft202012Validator.check_schema(schema)

    def test_degenerate_outline_and_invalid_ranges_fail(self):
        bad_board = board_spec()
        bad_board['boards'][0]['outline_local_m'] = [[0, 0], [1, 1], [2, 2]]
        self.rejects(bad_board)
        for field, value in (('awg', 13), ('awg', 31), ('slack_factor', 0.99),
                             ('outer_diameter_m', 0), ('bend_radius_m', 0.003)):
            bad = harness_spec()
            bad['wires'][0][field] = value
            self.rejects(bad)
        bad_board = board_spec()
        bad_board['boards'][0]['components'][0]['height_min_m'] = 0.009
        self.rejects(bad_board)

    def test_nonfinite_inputs_fail(self):
        bad_board = deepcopy(board_spec())
        bad_board['boards'][0]['thickness_m'] = float('nan')
        self.rejects(bad_board)
        bad_harness = harness_spec()
        bad_harness['wires'][0]['slack_factor'] = float('inf')
        self.rejects(bad_harness)


if __name__ == '__main__':
    unittest.main()
