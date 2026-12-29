"""Offline wardrobe schema and cross-record validation."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_contracts import COORDINATES
from rig_errors import RigError, object_hash
from wardrobe_contracts import schemas, validate_contract, validate_loadout


def item(name='shoulder', slot='pauldron_left', mode='rigid_socket'):
    return dict(schema_version=1, kind='wardrobe-item', id=name, version='1.0.0',
                coordinate_system=deepcopy(COORDINATES), mesh=dict(id='mesh', version='1.0.0', path='meshes/a.glb', sha256='a'*64),
                slot_id=slot, archetype='humanoid', reference_bone=dict(role='upper-arm.left', span_m=.3, girth_m=.4),
                binding_mode=mode, fit_padding_m=.01, occluded_body_tags=['arm'])


def loadout(*items):
    return dict(schema_version=1, kind='wardrobe-loadout', id='outfit', version='1.0.0',
                coordinate_system=deepcopy(COORDINATES), rig=dict(id='rig', version='1.0.0', path='rig/rig.json', sha256='b'*64),
                equipped=[dict(slot_id=x['slot_id'], item_id=x['id'], item_version=x['version'], item_sha256=object_hash(x),
                               socket_offset=dict(translation_m=[0, 0, 0], rotation_xyzw=[0, 0, 0, 1])) for x in items])


class WardrobeTests(unittest.TestCase):
    def test_windows_device_names_in_reference_paths(self):
        for factory, ref in ((item, 'mesh'), (loadout, 'rig')):
            for path in ('meshes/COM¹.glb', 'rig/LPT².json', 'com³/file.glb', 'dir/lpt¹.extra.json'):
                with self.subTest(ref=ref, path=path):
                    record = factory()
                    record[ref]['path'] = path
                    with self.assertRaises(RigError) as error:
                        validate_contract(record)
                    self.assertEqual(error.exception.report['code'], 'WARDROBE_PATH')
            record = factory()
            record[ref]['path'] = 'meshes/COM⁴.glb'
            self.assertIs(validate_contract(record), record)

    def test_valid_examples_and_schema_copies(self):
        a, b = item(), item('cape', 'cape', 'skinned_transfer')
        for x in (a, b, loadout(a, b)):
            self.assertIs(validate_contract(x), x)
        self.assertIsNotNone(validate_loadout(loadout(a, b), [a, b]))
        s = schemas()
        self.assertEqual(s['wardrobe-item.schema.json']['$schema'], 'https://json-schema.org/draft/2020-12/schema')
        s['wardrobe-item.schema.json']['properties'].clear()
        self.assertTrue(schemas()['wardrobe-item.schema.json']['properties'])

    def test_bad_items(self):
        for field, value in [('fit_padding_m', -.1), ('fit_padding_m', float('nan')), ('slot_id', 'shoes'),
                             ('binding_mode', 'other'), ('archetype', 'unknown')]:
            x = item(); x[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(RigError): validate_contract(x)
        for field, value in [('span_m', 0), ('girth_m', -1), ('span_m', float('inf'))]:
            x = item(); x['reference_bone'][field] = value
            with self.subTest(field=field), self.assertRaises(RigError): validate_contract(x)
        x = item(); x['coordinate_system']['up'] = '+Z'
        with self.assertRaises(RigError): validate_contract(x)
        x = item(); x['mesh']['path'] = '../mesh.glb'
        with self.assertRaises(RigError): validate_contract(x)

    def test_loadout_semantics(self):
        a = item(); l = loadout(a)
        cases = []
        x = deepcopy(l); x['equipped'].append(deepcopy(x['equipped'][0])); cases.append(x)
        x = deepcopy(l); x['equipped'][0]['slot_id'] = 'cape'; cases.append(x)
        x = deepcopy(l); x['equipped'][0]['item_id'] = 'absent'; cases.append(x)
        x = deepcopy(l); x['equipped'][0]['item_sha256'] = 'c'*64; cases.append(x)
        x = deepcopy(l); x['equipped'][0]['socket_offset']['translation_m'][0] = float('inf'); cases.append(x)
        x = deepcopy(l); x['equipped'][0]['socket_offset']['rotation_xyzw'] = [0, 0, 0, 0]; cases.append(x)
        x = deepcopy(l); x['coordinate_system']['unit'] = 'inch'; cases.append(x)
        for x in cases:
            with self.subTest(value=x), self.assertRaises(RigError): validate_loadout(x, [a])
        with self.assertRaises(RigError): validate_loadout(l, [a, deepcopy(a)])

    def test_boundaries_and_reference_pins(self):
        x = item(); x['fit_padding_m'] = 0
        validate_contract(x)
        for field, value in [('schema_version', True), ('schema_version', 1.0), ('fit_padding_m', 101)]:
            y = deepcopy(x); y[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(RigError): validate_contract(y)
        for path in ('/absolute/file.glb', 'CON', 'a\\b.glb'):
            y = deepcopy(x); y['mesh']['path'] = path
            with self.subTest(path=path), self.assertRaises(RigError): validate_contract(y)
        l = loadout(x)
        for field, value in [('item_version', '2.0.0'), ('item_sha256', '0'*64)]:
            y = deepcopy(l); y['equipped'][0][field] = value
            with self.subTest(field=field), self.assertRaises(RigError): validate_loadout(y, [x])
        y = deepcopy(l); y['equipped'][0]['socket_offset']['translation_m'][0] = 101
        with self.assertRaises(RigError): validate_contract(y)
