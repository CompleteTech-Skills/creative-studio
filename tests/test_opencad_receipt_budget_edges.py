"""Aggregate resource boundaries for OpenCAD build receipt validation."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

from rig_errors import RigError
import opencad_contracts
from test_studio_graph_viz import StudioGraphTests as _StudioGraphTests


def synthetic_receipt(owner, fixture_type=_StudioGraphTests):
    fixture = fixture_type()
    fixture.setUp()
    owner.addCleanup(fixture.doCleanups)
    return fixture.opencad_build()


del _StudioGraphTests


class OpenCADReceiptBudgetEdgesTests(unittest.TestCase):
    def receipt(self):
        return synthetic_receipt(self)

    def assert_limit(self, receipt):
        with self.assertRaises(RigError) as caught:
            opencad_contracts.validate_contract(receipt)
        self.assertEqual(caught.exception.report['code'], 'OPENCAD_LIMIT')

    def test_aggregate_part_resource_limits(self):
        for field in ('vertices', 'triangles'):
            with self.subTest(resource=field, boundary='equal'):
                receipt = self.receipt()
                receipt['parts'].append(dict(id='cap', name='Cap', vertices=5, triangles=7,
                                             bounds_m=dict(minimum=[0, 0, 0], maximum=[1, 1, 1])))
                receipt['limits'][field] = receipt['parts'][0][field] + receipt['parts'][1][field]
                before = deepcopy(receipt)
                self.assertIs(opencad_contracts.validate_contract(receipt), receipt)
                self.assertEqual(receipt, before)
            with self.subTest(resource=field, boundary='one below'):
                receipt = self.receipt()
                receipt['parts'].append(dict(id='cap', name='Cap', vertices=5, triangles=7,
                                             bounds_m=dict(minimum=[0, 0, 0], maximum=[1, 1, 1])))
                receipt['limits'][field] = receipt['parts'][0][field] + receipt['parts'][1][field] - 1
                before = deepcopy(receipt)
                self.assert_limit(receipt)
                self.assertEqual(receipt, before)

    def test_unique_input_and_output_byte_budget(self):
        receipt = self.receipt()
        receipt['source']['file'].update(path='source.scad', bytes=4)
        receipt['dependencies'] = [dict(path='library.scad', sha256='1' * 64, bytes=5)]
        receipt['artifacts'][0]['file'].update(path='result.glb', sha256='2' * 64, bytes=6)
        receipt['limits']['total_bytes'] = 15
        before = deepcopy(receipt)
        self.assertIs(opencad_contracts.validate_contract(receipt), receipt)
        self.assertEqual(receipt, before)

        for amount in (14,):
            with self.subTest(total_bytes=amount):
                receipt['limits']['total_bytes'] = amount
                before = deepcopy(receipt)
                self.assert_limit(receipt)
                self.assertEqual(receipt, before)
