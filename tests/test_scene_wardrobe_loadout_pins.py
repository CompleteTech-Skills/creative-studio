"""Multi-item wardrobe loadout identity pins."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError, object_hash
from wardrobe_contracts import check_loadout_items, validate_loadout
from test_rig_wardrobe_contracts import ITEM, LOADOUT, edit, standalone_item, standalone_loadout


class LoadoutPinTests(unittest.TestCase):
    def setUp(self):
        self.pauldron = standalone_item('shoulder', 'pauldron_left')
        self.cape = standalone_item('cape', 'cape', 'skinned_transfer')
        self.pinned = standalone_loadout(self.pauldron, self.cape)

    def test_two_pins_are_order_independent_and_inputs_unchanged(self):
        before = deepcopy((self.pinned, self.pauldron, self.cape))
        self.assertIs(validate_loadout(self.pinned, [self.pauldron, self.cape]), self.pinned)
        self.assertIs(validate_loadout(self.pinned, [self.cape, self.pauldron]), self.pinned)
        self.assertEqual((self.pinned, self.pauldron, self.cape), before)

    def test_changed_item_hits_hash_pin(self):
        changed = deepcopy(self.pauldron)
        changed['fit_padding_m'] += .01
        with self.assertRaises(RigError) as error:
            validate_loadout(self.pinned, [changed, self.cape])
        self.assertEqual(error.exception.report['code'], 'WARDROBE_ITEM_HASH')
        self.assertEqual(error.exception.report.get('asset'), '/equipped/0')

    def test_semantic_cross_record_failures(self):
        cases = []
        missing = deepcopy(self.pinned)
        missing['equipped'][1]['item_id'] = 'missing'
        cases.append((missing, [self.pauldron, self.cape], 'WARDROBE_ITEM', '/equipped/1'))
        duplicate = deepcopy(self.cape)
        cases.append((self.pinned, [self.pauldron, self.cape, duplicate], 'WARDROBE_DUPLICATE_ITEM', None))
        mismatch_item = deepcopy(self.cape)
        mismatch_item['slot_id'] = 'backpack'
        mismatch = deepcopy(self.pinned)
        mismatch['equipped'][1]['item_sha256'] = object_hash(mismatch_item)
        cases.append((mismatch, [self.pauldron, mismatch_item], 'WARDROBE_SLOT', '/equipped/1'))
        for document, supplied, code, asset in cases:
            with self.subTest(code=code), self.assertRaises(RigError) as error:
                validate_loadout(document, supplied)
            self.assertEqual(error.exception.report['code'], code)
            if asset is not None:
                self.assertEqual(error.exception.report.get('asset'), asset)


class ProjectLoadoutTests(unittest.TestCase):
    def setUp(self):
        self.pauldron = edit(ITEM, 'id', 'shoulder')
        self.pauldron = edit(self.pauldron, 'slot_id', 'pauldron_left')
        self.cape = edit(ITEM, 'id', 'cape')
        self.cape = edit(self.cape, 'slot_id', 'cape')
        self.loadout = deepcopy(LOADOUT)
        self.loadout['slots'] = {
            'pauldron_left': deepcopy(LOADOUT['slots']['helmet']),
            'cape': dict(LOADOUT['slots']['helmet'], item=dict(LOADOUT['slots']['helmet']['item'])),
        }
        self.loadout['slots']['pauldron_left']['item'].update(id='shoulder', manifest=dict(LOADOUT['slots']['helmet']['item']['manifest']))
        self.loadout['slots']['cape']['item'].update(id='cape', manifest=dict(LOADOUT['slots']['helmet']['item']['manifest']))
        self.loadout['slots']['pauldron_left']['item']['manifest']['path'] = 'items/shoulder.json'
        self.loadout['slots']['cape']['item']['manifest']['path'] = 'items/cape.json'

    def test_two_pins_are_order_independent_and_inputs_unchanged(self):
        before = deepcopy((self.loadout, self.pauldron, self.cape))
        self.assertIs(check_loadout_items(self.loadout, {'pauldron_left': self.pauldron, 'cape': self.cape}), self.loadout)
        self.assertIs(check_loadout_items(self.loadout, {'cape': self.cape, 'pauldron_left': self.pauldron}), self.loadout)
        self.assertEqual((self.loadout, self.pauldron, self.cape), before)

    def test_changed_item_identity_hits_loadout_pin(self):
        changed = deepcopy(self.pauldron)
        changed['id'] = 'different-shoulder'
        with self.assertRaises(RigError) as error:
            check_loadout_items(self.loadout, {'pauldron_left': changed, 'cape': self.cape})
        self.assertEqual(error.exception.report['code'], 'WARDROBE_MISMATCH')
        self.assertEqual(error.exception.report.get('asset'), 'pauldron_left')

    def test_semantic_cross_record_failures(self):
        changed = deepcopy(self.cape)
        changed['slot_id'] = 'backpack'
        with self.subTest(case='slot'), self.assertRaises(RigError) as error:
            check_loadout_items(self.loadout, {'pauldron_left': self.pauldron, 'cape': changed})
        self.assertEqual(error.exception.report['code'], 'WARDROBE_MISMATCH')
        with self.subTest(case='missing'), self.assertRaises(RigError):
            check_loadout_items(self.loadout, {'pauldron_left': self.pauldron})


if __name__ == '__main__':
    unittest.main()
