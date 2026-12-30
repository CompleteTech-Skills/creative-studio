"""Multi-item wardrobe loadout identity pins."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from wardrobe_contracts import check_loadout_items
from test_rig_wardrobe_contracts import ITEM, LOADOUT, edit


class LoadoutPinTests(unittest.TestCase):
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
