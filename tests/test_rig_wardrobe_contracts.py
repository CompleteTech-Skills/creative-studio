"""Wardrobe item and loadout validation, including hostile documents."""
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from generate_schemas import build as generated_schemas
import rig_errors
from rig_contracts import COORDINATES
from rig_errors import RigError, object_hash
from wardrobe_contracts import (BINDING_MODES, KINDS, LIMITS, PUSH_DIRECTIONS, SIDED_SLOTS, SLOTS, check_loadout_items,
                                file_references, read_contract, schemas, validate_contract, validate_loadout)

# The guide's examples are the fixtures, so they cannot drift from the contract.
GUIDE = (ROOT / 'references/wardrobe-contracts.md').read_text(encoding='utf-8')
ITEM, LOADOUT = map(json.loads, re.findall(r'```json\n(.*?)```', GUIDE, re.S))


def guide_example(name):
    example = next(block for block in re.findall(r'```python\n(.*?)```', GUIDE, re.S)
                   if f'def {name}(' in block)
    namespace = {}
    exec(compile(example, 'references/wardrobe-contracts.md', 'exec'), namespace)
    return namespace[name]


def edit(value, path, new):
    """Copy value and set (or, for new=KeyError, delete) the item at a slash-separated path."""
    value = deepcopy(value)
    *parents, last = [int(key) if key.isdigit() else key for key in path.split('/')]
    target = value
    for key in parents:
        target = target[key]
    if new is KeyError:
        del target[last]
    else:
        target[last] = new
    return value


def record(path, size=1):
    return dict(path=path, sha256='a' * 64, bytes=size)


def raw_number(value, path, token):
    return json.dumps(edit(value, path, 'RAW_NUMBER')).replace('"RAW_NUMBER"', token).encode('utf-8')


def entry(name, slot):
    return dict(item=dict(id=name, version='1.0.0', manifest=record(f'items/{slot}.json')), offset=None)


def leaves(value, path=''):
    """Yield the path of every field, however deeply nested."""
    for key, child in value.items():
        yield path + key
        if isinstance(child, dict):
            yield from leaves(child, path + key + '/')


class WardrobeContractTests(unittest.TestCase):
    def rejects(self, value, code, check=validate_contract):
        with self.assertRaises(RigError) as caught:
            check(value)
        self.assertEqual(caught.exception.report['code'], code, caught.exception.report)
        json.dumps(caught.exception.report)

    def test_schema_math_includes_each_contract_suite_once(self):
        from test_rig_gate import GROUPS

        for filename in (
            Path(__file__).name,
            "test_rig_wardrobe_loadout.py",
            "test_rig_cinematics3d_masked_grade_composite.py",
            "test_rig_terrain_drainage_confluence_regression.py",
            "test_rig_editor3d_commands.py",
            "test_rig_vfx_volume_fields.py",
            "test_rig_vfx_volumetrics_acceptance.py",
            "test_rig_vrm_humanoid.py",
            "test_rig_audio_spatial_3d.py",
            "test_rig_scene3d_track_conversion.py",
            "test_animation3d_poses.py",
            "test_rig_pbr_library_contracts.py",
            "test_rig_robotics_mjcf_sdf.py",
            "test_rig_camera3d_vr360_acceptance.py",
            "test_rig_camera3d_shifted_orthographic_rays.py",
            "test_rig_camera3d_lens_forward_oracle.py",
        ):
            with self.subTest(filename=filename):
                gates = [gate for gate, files in GROUPS.items() for name in files if name == filename]
                self.assertEqual(gates, ["schema-math"])

    def test_valid_records(self):
        for value in (ITEM, LOADOUT):
            before = deepcopy(value)
            self.assertIs(validate_contract(value), value)
            self.assertEqual(value, before)
        for slot in SLOTS:
            for mode in BINDING_MODES:
                validate_contract(dict(ITEM, slot_id=slot, binding_mode=mode))
        for path, value in (('reference_bone/girth_m', None), ('fit_padding_m', 0),
                            ('max_overlap_volume_cm3', 0), ('occluded_body_tags', []),
                            ('archetype', 'my-custom-rig'), ('mesh/path', 'items/HELMET.GLB'),
                            ('extensions', [dict(namespace='studio.notes', payload=record('notes.json'))])):
            with self.subTest(path=path):
                validate_contract(edit(ITEM, path, value))
        validate_contract(edit(LOADOUT, 'slots', {}))
        validate_contract(edit(LOADOUT, 'slots', {slot: entry('item-' + slot, slot) for slot in SLOTS}))

    def test_every_field_is_required_and_unknown_fields_are_rejected(self):
        for value in (ITEM, LOADOUT):
            for path in leaves(value):
                with self.subTest(kind=value['kind'], path=path):
                    parent = path.rpartition('/')[0]
                    self.rejects(edit(value, (parent + '/' if parent else '') + 'extra', 1), 'WARDROBE_SCHEMA')
                    if path != 'slots/helmet':
                        self.rejects(edit(value, path, KeyError),
                                     'WARDROBE_KIND' if path == 'kind' else 'WARDROBE_SCHEMA')
            for version in (0, 2, '1', True, None):
                self.rejects(dict(value, schema_version=version), 'WARDROBE_SCHEMA')
        for value in (None, [], 'wardrobe-item', {}, dict(ITEM, kind='hatch-3d-rig'), dict(ITEM, kind=['wardrobe-item'])):
            self.rejects(value, 'WARDROBE_KIND')

    def test_measurements_and_names_are_bounded(self):
        for path, values in (
                ('fit_padding_m', (-1e-9, -1, None, '0', True)), ('max_overlap_volume_cm3', (-1e-9, None, '0', True)),
                ('reference_bone/span_m', (0, -1, None, 1e10)),
                ('reference_bone/girth_m', (0, -1, False)), ('slot_id', ('hat', 'Helmet', None, ['helmet'])),
                ('binding_mode', ('rigid', '')),
                ('push_direction', ('+X', 'left', '', None, 1, [1, 0, 0])),
                ('archetype', ('', 'two words', 'x' * 129, 'humanoid\n', None)),
                ('reference_bone/role', ('', 'head\n')), ('version', ('1.0', '01.0.0', '1.0.0\n')),
                ('occluded_body_tags', (['hair_top', 'hair_top'], [''], 'hair_top', [f't{i}' for i in range(129)])),
                ('coordinate_system/up', ('+Z',)), ('coordinate_system/unit', ('centimeter',))):
            for value in values:
                with self.subTest(path=path, value=value):
                    self.rejects(edit(ITEM, path, value), 'WARDROBE_SCHEMA')

    def test_invalid_coordinates_are_rejected(self):
        for value, parent, limit in ((ITEM, 'mesh_to_bone', 1e9), (LOADOUT, 'slots/helmet/offset', 1)):
            for bad in ([0, 0], [0, 0, 0, 0], [0, 0, '0'], [0, 0, True], [0, 0, None], {}, [0, 0, limit * 1.01],
                        [-limit * 1.01, 0, 0], [10 ** 400, 0, 0]):
                with self.subTest(parent=parent, translation=bad):
                    self.rejects(edit(value, parent + '/translation_m', bad), 'WARDROBE_SCHEMA')
            for bad in ([0, 0, 0, 0], [0, 0, 0, 1.001], [1, 0, 0, 1], [1e9, 0, 0, 0]):
                with self.subTest(parent=parent, rotation=bad):
                    self.rejects(edit(value, parent + '/rotation', bad), 'WARDROBE_ROTATION')
            self.rejects(edit(value, parent + '/rotation', [0, 0, 1]), 'WARDROBE_SCHEMA')
            for field in ('translation_m/0', 'rotation/3'):
                for bad in (math.nan, math.inf, -math.inf):
                    with self.subTest(parent=parent, field=field, bad=bad):
                        self.rejects(edit(value, parent + '/' + field, bad), 'RIG_NONFINITE')
            # Rounding in a computed unit quaternion can put a component just above one.
            validate_contract(edit(value, parent + '/rotation', [0, 0, 0, 1 + 2**-52]))
            validate_contract(edit(value, parent + '/rotation', [0, math.sin(.3), 0, math.cos(.3)]))
            validate_contract(edit(value, parent + '/translation_m', [limit, -limit, 0]))

    def test_reference_bone_direction_is_a_finite_unit_vector(self):
        path = 'reference_bone/direction'
        for bad in (None, [0, 1], [0, 1, 0, 0], [0, '1', 0], [0, True, 0], [10 ** 400, 0, 0]):
            self.rejects(edit(ITEM, path, bad), 'WARDROBE_SCHEMA')
        for bad in ([0, 0, 0], [0, .999, 0], [.8, -.8, 0]):
            self.rejects(edit(ITEM, path, bad), 'WARDROBE_DIRECTION')
        for bad in (math.nan, math.inf, -math.inf):
            self.rejects(edit(ITEM, path, [bad, 1, 0]), 'RIG_NONFINITE')
        for direction in ([.6, -.8, 0], [0, -1 - 2**-52, 0]):
            validate_contract(edit(ITEM, path, direction))

    def test_unit_length_tolerance_includes_both_endpoints(self):
        for document, path, size, code in (
                (ITEM, 'reference_bone/direction', 3, 'WARDROBE_DIRECTION'),
                (ITEM, 'mesh_to_bone/rotation', 4, 'WARDROBE_ROTATION'),
                (LOADOUT, 'slots/helmet/offset/rotation', 4, 'WARDROBE_ROTATION'),
                (standalone_loadout(standalone_item()), 'equipped/0/socket_offset/rotation_xyzw', 4,
                 'WARDROBE_ROTATION')):
            # Split the length across two components to stay within the schema's component bounds.
            for length in (.999999, 1.000001, math.nextafter(.999999, 0), math.nextafter(1.000001, 2)):
                with self.subTest(path=path, length=length):
                    vector = [.6 * length, .8 * length] + [0] * (size - 2)
                    value = edit(document, path, vector)
                    if length in (.999999, 1.000001):
                        validate_contract(value)
                    else:
                        self.rejects(value, code)

    def test_only_a_sided_slot_can_be_pushed_sideways(self):
        self.assertEqual(SIDED_SLOTS, ('pauldron_left', 'pauldron_right', 'hand_left', 'hand_right'))
        for slot in SLOTS:
            for direction in PUSH_DIRECTIONS:
                with self.subTest(slot=slot, direction=direction):
                    value = dict(ITEM, slot_id=slot, push_direction=direction)
                    if direction == 'lateral' and slot not in SIDED_SLOTS:
                        self.rejects(value, 'WARDROBE_PUSH_DIRECTION')
                    else:
                        validate_contract(value)

    def test_only_project_manifests_use_the_json_byte_limit(self):
        from jsonschema import Draft202012Validator

        validator = Draft202012Validator(schemas()['wardrobe-loadout.schema.json'])
        limit = rig_errors.MAX_JSON_BYTES
        for field in ('rig/manifest/bytes', 'slots/helmet/item/manifest/bytes'):
            valid = edit(LOADOUT, field, limit)
            oversized = edit(LOADOUT, field, limit + 1)
            with self.subTest(field=field, check='schema'):
                validator.validate(valid)
                self.assertFalse(validator.is_valid(oversized))
            with self.subTest(field=field, check='validate_contract'):
                validate_contract(valid)
                self.rejects(oversized, 'WARDROBE_SCHEMA')
            with self.subTest(field=field, check='check_loadout_items'):
                check_loadout_items(valid, {'helmet': ITEM})
                self.rejects(oversized, 'WARDROBE_SCHEMA', lambda value: check_loadout_items(value, {'helmet': ITEM}))

        file_limit = 256 * 1024**2
        item = edit(ITEM, 'mesh/bytes', file_limit)
        for value in (item, LOADOUT):
            extension = dict(namespace='notes', payload=record('notes.bin', file_limit))
            value = dict(value, extensions=[extension])
            Draft202012Validator(schemas()[value['kind'] + '.schema.json']).validate(value)
            validate_contract(value)
            self.rejects(edit(value, 'extensions/0/payload/bytes', file_limit + 1), 'WARDROBE_SCHEMA')

    def test_unsafe_and_colliding_paths_are_rejected(self):
        for value, field, suffix in ((ITEM, 'mesh', '.glb'), (LOADOUT, 'slots/helmet/item/manifest', '.json')):
            for path in ('../a', '/a', 'a/../b', './a', 'a//b', 'a\\b', 'C:/a', 'a:b', 'nul', 'a\x00', 'a\ud800'):
                with self.subTest(field=field, path=path):
                    self.rejects(edit(value, field + '/path', path + suffix), 'WARDROBE_SCHEMA')
            for path in ('', 'a' + suffix + '\n', 'a' + suffix + ' '):
                self.rejects(edit(value, field + '/path', path), 'WARDROBE_SCHEMA')
            self.rejects(edit(value, field + '/path', 'cafe\u0301' + suffix), 'WARDROBE_PATH')
            for digest in ('0' * 63, 'G' * 64, '0' * 64 + '\n'):
                self.rejects(edit(value, field + '/sha256', digest), 'WARDROBE_SCHEMA')
            for size in (0, -1, 1.5, 256 * 1024**2 + 1):
                self.rejects(edit(value, field + '/bytes', size), 'WARDROBE_SCHEMA')
        for name in ('helmet.obj', 'helmet.gltf', 'helmet.glb.zip', 'helmet'):
            self.rejects(edit(ITEM, 'mesh/path', name), 'WARDROBE_FORMAT')
        self.rejects(edit(LOADOUT, 'rig/manifest/path', 'milo/character.json'), 'WARDROBE_RIG')
        collision = edit(LOADOUT, 'slots/belt', entry('rope-belt', 'belt'))
        self.rejects(edit(collision, 'slots/belt/item/manifest/path', 'items/Helmet.json'), 'WARDROBE_PATH')
        extension = dict(namespace='studio.notes', payload=record('ITEMS/helmet.glb'))
        self.rejects(dict(ITEM, extensions=[extension]), 'WARDROBE_PATH')
        payloads = [dict(namespace='big', payload=record(f'{i}.bin', 256 * 1024**2)) for i in range(4)]
        self.assertGreater(sum(item['bytes'] for item in file_references(dict(ITEM, extensions=payloads))),
                           LIMITS['total_bytes'])
        self.rejects(dict(ITEM, extensions=payloads), 'WARDROBE_LIMIT')

    def test_casefolded_paths_are_normalized_before_comparison(self):
        # Both spellings are NFC, but folding leaves the diaeresis decomposed in only one.
        item = edit(ITEM, 'mesh/path', 'items/\u0390.glb')
        for suffix in ('', '/notes.json'):
            with self.subTest(suffix=suffix):
                payload = record('items/\u03aa\u0301.glb' + suffix)
                extension = dict(namespace='studio.notes', payload=payload)
                self.rejects(dict(item, extensions=[extension]), 'WARDROBE_PATH')

    def test_paths_are_decomposed_before_casefolding(self):
        # Both spellings are NFC. Folding first puts the iota before the accent.
        self.check_path_aliases('items/\u1fbc\u0342', 'items/\u1fb7')

    def test_paths_are_also_casefolded_without_decomposition(self):
        # These NFC names fold alike only when the iota stays before the accent.
        self.check_path_aliases('items/\u1fbc\u0342', 'items/\u03b1\u1fd6')

    def check_path_aliases(self, upper, lower):
        for mesh, payload in ((upper + '.glb', lower + '.glb'),
                              (upper + '.glb', lower + '.glb/notes.json'),
                              (upper + '/helmet.glb', lower + '/notes.json')):
            item = edit(ITEM, 'mesh/path', mesh)
            extension = dict(namespace='studio.notes', payload=record(payload))
            with self.subTest(mesh=mesh, payload=payload, scope='item'):
                self.rejects(dict(item, extensions=[extension]), 'WARDROBE_PATH')
            with self.subTest(mesh=mesh, payload=payload, scope='loadout'):
                loadout = dict(LOADOUT, extensions=[extension])
                validate_contract(loadout)
                validate_contract(item)
                self.rejects(loadout, 'WARDROBE_PATH', lambda value: check_loadout_items(value, {'helmet': item}))

    def test_portable_directories_have_one_spelling_and_bounded_components(self):
        item = edit(ITEM, 'mesh/path', 'items/\u0390/helmet.glb')
        for folder in ('ITEMS/\u0390', 'items/\u03aa\u0301'):
            with self.subTest(folder=folder):
                extension = dict(namespace='notes', payload=record(folder + '/notes.json'))
                self.rejects(dict(item, extensions=[extension]), 'WARDROBE_PATH')
        validate_contract(edit(ITEM, 'mesh/path', 'items/' + 'é' * 125 + 'a.glb'))
        for path in ('items/' + 'é' * 126 + '.glb', 'x' * 256 + '/helmet.glb'):
            with self.subTest(path=path):
                self.rejects(edit(ITEM, 'mesh/path', path), 'WARDROBE_PATH')

    def test_windows_devices_are_rejected_in_every_reference(self):
        validate_contract(edit(ITEM, 'mesh/path', 'items/NULL .glb'))
        extension = dict(namespace='studio.notes', payload=record('notes.json'))
        for value, field, path in (
                (ITEM, 'mesh/path', 'items/COM¹.glb'),
                (ITEM, 'mesh/path', 'items/NUL .glb'),
                (LOADOUT, 'slots/helmet/item/manifest/path', 'items/cOm1  .json'),
                (LOADOUT, 'rig/manifest/path', 'rigs/LPT² .dir.extra/rig.json'),
                (LOADOUT, 'slots/helmet/item/manifest/path', 'items/lpt².json'),
                (LOADOUT, 'rig/manifest/path', 'rigs/Com³/rig.json'),
                (dict(ITEM, extensions=[extension]), 'extensions/0/payload/path', 'LPT¹.data/notes.json')):
            with self.subTest(path=path):
                self.rejects(edit(value, field, path), 'RIG_PATH')

    def test_loadout_path_rejects_padded_device_names_in_any_component(self):
        def check(path):
            return check_loadout_items(LOADOUT, {'helmet': ITEM}, loadout_path=path)

        for path in ('outfits/CoNOut$  .daily.json', 'outfits/COM0 .dir/daily.json',
                     'lPt³  .dir.extra/daily.json'):
            with self.subTest(path=path):
                self.rejects(path, 'RIG_PATH', check)
        self.assertIs(check('outfits/COM10 .dir/daily.json'), LOADOUT)

    def test_a_declared_file_cannot_also_be_a_directory(self):
        for path in ('items/helmet.glb/notes.json', 'ITEMS/Helmet.GLB/data/notes.json'):
            with self.subTest(path=path):
                payload = dict(namespace='studio.notes', payload=record(path))
                self.rejects(dict(ITEM, extensions=[payload]), 'WARDROBE_PATH')
        # The rig manifest comes first, before the file that blocks its directory.
        nested = edit(LOADOUT, 'rig/manifest/path', 'items/HELMET.json/milo/rig.json')
        self.rejects(nested, 'WARDROBE_PATH')
        sibling = dict(namespace='studio.notes', payload=record('items/helmet.glb.notes/notes.json'))
        validate_contract(dict(ITEM, extensions=[sibling]))

    def test_a_slot_or_item_cannot_be_occupied_twice(self):
        value = edit(LOADOUT, 'slots', {slot: entry('pauldron', slot) for slot in ('pauldron_left', 'pauldron_right')})
        self.rejects(value, 'WARDROBE_DUPLICATE')
        self.rejects(edit(LOADOUT, 'slots/hat', entry('hat', 'hat')), 'WARDROBE_SCHEMA')
        self.rejects(edit(LOADOUT, 'slots', [entry('hat', 'hat')]), 'WARDROBE_SCHEMA')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / 'loadout.json'
            path.write_text(json.dumps(LOADOUT), encoding='utf-8')
            self.assertEqual(read_contract(path), LOADOUT)
            slot = '"helmet": ' + json.dumps(LOADOUT['slots']['helmet'])
            text = json.dumps(LOADOUT)
            self.assertEqual(text.count(slot), 1)
            text = text.replace(slot, slot + ', ' + slot)
            validate_contract(json.loads(text))  # An ordinary parser hides the second helmet.
            path.write_text(text, encoding='utf-8')
            self.rejects(path, 'RIG_JSON_DUPLICATE', read_contract)
            path.write_text(json.dumps(ITEM).replace('0.005', '1e999'), encoding='utf-8')
            self.rejects(path, 'RIG_NONFINITE', read_contract)
            path.write_text('[' * 100_000, encoding='utf-8')
            self.rejects(path, 'RIG_JSON', read_contract)

    def test_read_contract_bounds_reads_even_if_the_file_grows(self):
        stream = BytesIO(b' ' * 128)
        with patch.object(rig_errors, 'MAX_JSON_BYTES', 64), patch.object(
                rig_errors, 'open_payload', return_value=nullcontext((stream, None))) as opened:
            self.rejects('outfits/daily.json', 'RIG_LIMIT_JSON', read_contract)
        opened.assert_called_once_with(Path('outfits'), 'daily.json', profile='scene3d')
        self.assertEqual(stream.tell(), 65)

    def test_read_contract_reports_missing_file_without_local_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / 'missing.json'
            with self.assertRaises(RigError) as caught:
                read_contract(path)
        report = caught.exception.report
        self.assertEqual(report['code'], 'RIG_MISSING_ASSET')
        self.assertEqual(report['asset'], path.name)
        self.assertNotIn(path.parent.name, json.dumps(report))

    def test_read_contract_validates_a_well_formed_json_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / 'loadout.json'
            path.write_text(json.dumps(dict(LOADOUT, schema_version=2)), encoding='utf-8')
            self.rejects(path, 'WARDROBE_SCHEMA', read_contract)

    def test_readers_reject_fractional_versions_and_byte_counts_that_round_to_integers(self):
        read = guide_example('read_loadout_manifests')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / 'record.json'
            for value, count in ((ITEM, 20480), (LOADOUT, 40960), (LOADOUT, 1024)):
                for field, integer in (('schema_version', 1), ('bytes', count)):
                    with self.subTest(field=field, count=count):
                        token = f'"{field}": {integer}'
                        text = json.dumps(value).replace(token, token + '.00000000000000001')
                        path.write_text(text, encoding='utf-8')
                        self.rejects(path, 'WARDROBE_SCHEMA', read_contract)
                        if value is LOADOUT:
                            self.rejects(path.name, 'WARDROBE_SCHEMA', lambda name: read(path.parent, name))

    def test_read_contract_checks_exact_decimal_bounds_in_both_formats(self):
        translation = 'slots/helmet/offset/translation_m/0'
        wearable = standalone_item()
        outfit = standalone_loadout(wearable)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / 'record.json'
            for value, field, token in (
                    (ITEM, 'fit_padding_m', '-1e-400'),
                    (ITEM, 'fit_padding_m', '-1e-999999999999999999999'),
                    (ITEM, 'max_overlap_volume_cm3', '-1e-400'),
                    (ITEM, 'reference_bone/span_m', '1e-400'),
                    (ITEM, 'reference_bone/span_m', '1000000000.00000001'),
                    (ITEM, 'reference_bone/girth_m', '1000000000.00000001'),
                    (ITEM, 'reference_bone/direction/1', '1.00000100000000001'),
                    (ITEM, 'mesh_to_bone/translation_m/0', '-1000000000.00000001'),
                    (LOADOUT, translation, '1.00000000000000001'),
                    (LOADOUT, translation, '-1.00000000000000001'),
                    (wearable, 'fit_padding_m', '-1e-400'),
                    (wearable, 'reference_bone/girth_m', '100.000000000000001'),
                    (outfit, 'equipped/0/socket_offset/translation_m/0', '-100.000000000000001'),
                    (outfit, 'equipped/0/socket_offset/rotation_xyzw/3', '1.00000000000000001')):
                with self.subTest(field=field, token=token):
                    path.write_bytes(raw_number(value, field, token))
                    self.rejects(path, 'WARDROBE_SCHEMA', read_contract)
            for value, field, token, expected in (
                    (LOADOUT, translation, '0.99999999999999999', 1.0),
                    (LOADOUT, translation, '-1.0', -1.0),
                    (ITEM, 'fit_padding_m', '-0e-400', -0.0),
                    (ITEM, 'fit_padding_m', '1e-400', 0.0),
                    (ITEM, 'schema_version', '1.0', 1.0),
                    (ITEM, 'mesh/bytes', '20480.0', 20480.0)):
                with self.subTest(field=field, token=token):
                    path.write_bytes(raw_number(value, field, token))
                    result = read_contract(path)
                    self.assertEqual(result, edit(value, field, expected))
                    json.dumps(result, allow_nan=False)

    def test_items_must_fit_the_loadout_that_names_them(self):
        items = {'helmet': ITEM}
        self.assertIs(check_loadout_items(LOADOUT, items), LOADOUT)
        for changes in (dict(slot_id='belt'), dict(archetype='quadruped'), dict(version='1.0.1'), dict(id='other')):
            with self.subTest(changes=changes):
                self.rejects({'helmet': dict(ITEM, **changes)}, 'WARDROBE_MISMATCH',
                             lambda value: check_loadout_items(LOADOUT, value))
        for bad, code in (({}, 'WARDROBE_ITEMS'), (dict(items, belt=ITEM), 'WARDROBE_ITEMS'),
                          ({'helmet': LOADOUT}, 'WARDROBE_KIND'),
                          ({'helmet': dict(ITEM, fit_padding_m=-1)}, 'WARDROBE_SCHEMA')):
            self.rejects(bad, code, lambda value: check_loadout_items(LOADOUT, value))
        self.rejects(ITEM, 'WARDROBE_KIND', lambda value: check_loadout_items(value, {}))
        self.rejects(dict(LOADOUT, schema_version=2), 'WARDROBE_SCHEMA',
                     lambda value: check_loadout_items(value, items))

    def test_loadout_and_items_must_agree_on_the_same_file_tree(self):
        loadout = edit(LOADOUT, 'slots/belt', entry('rope-belt', 'belt'))
        belt = dict(ITEM, id='rope-belt', slot_id='belt')

        def check(item):
            return check_loadout_items(loadout, {'helmet': ITEM, 'belt': item})

        # Two different items can intentionally share the same mesh.
        self.assertIs(check(belt), loadout)
        for field, value in (('bytes', 1), ('sha256', 'b' * 64), ('path', 'items/HELMET.glb'),
                             ('path', 'items/helmet.glb/inner.glb'), ('path', 'items/belt.json/belt.glb'),
                             ('path', 'milo/rig.json/belt.glb')):
            with self.subTest(field=field, value=value):
                self.rejects(edit(belt, 'mesh/' + field, value), 'WARDROBE_PATH', check)
        blocker = dict(namespace='notes', payload=record('milo'))
        self.rejects(dict(belt, extensions=[blocker]), 'WARDROBE_PATH', check)

    def test_loadout_path_is_reserved_as_an_unshareable_file_in_the_project_tree(self):
        loadout = edit(LOADOUT, 'slots/belt', entry('rope-belt', 'belt'))
        belt = dict(ITEM, id='rope-belt', slot_id='belt')
        loadout_path = 'outfits/daily.json'

        def check(value=loadout, helmet=ITEM, second=belt, path=loadout_path):
            return check_loadout_items(value, {'helmet': helmet, 'belt': second}, loadout_path=path)

        # Valid siblings and shared item meshes still pass with a reserved loadout path.
        self.assertIs(check(), loadout)
        self.assertIs(check(helmet=edit(ITEM, 'mesh/path', 'outfits/helmet.glb')), loadout)
        self.assertIs(check(helmet=edit(ITEM, 'mesh/path', 'outfits/daily.json.glb')), loadout)
        for bad_mesh in ('outfits/daily.json/helmet.glb', 'outfits/DAILY.JSON/helmet.glb', 'Outfits/helmet.glb'):
            with self.subTest(bad_mesh=bad_mesh):
                self.rejects(edit(ITEM, 'mesh/path', bad_mesh), 'WARDROBE_PATH',
                             lambda item: check(helmet=item))
        for bad_ext in (loadout_path, 'outfits/DAILY.JSON', 'outfits'):
            with self.subTest(bad_ext=bad_ext):
                payload = [dict(namespace='notes', payload=record(bad_ext))]
                self.rejects(dict(ITEM, extensions=payload), 'WARDROBE_PATH', lambda item: check(helmet=item))
                self.rejects(dict(loadout, extensions=payload), 'WARDROBE_PATH', lambda doc: check(value=doc))
        # Empty loadouts and loadout manifests must also respect the reserved loadout path.
        empty = edit(LOADOUT, 'slots', {})
        self.rejects(edit(empty, 'rig/manifest/path', 'Outfits/rig.json'), 'WARDROBE_PATH',
                     lambda doc: check_loadout_items(doc, {}, loadout_path=loadout_path))
        self.rejects(dict(empty, extensions=[dict(namespace='notes', payload=record(loadout_path))]),
                     'WARDROBE_PATH', lambda doc: check_loadout_items(doc, {}, loadout_path=loadout_path))
        self.rejects(edit(LOADOUT, 'slots/helmet/item/manifest/path', loadout_path), 'WARDROBE_PATH',
                     lambda doc: check_loadout_items(doc, {'helmet': ITEM}, loadout_path=loadout_path))
        # Unicode equivalence applies to the reserved loadout path as well.
        self.rejects(edit(ITEM, 'mesh/path', 'outfits/\u1fb7/helmet.glb'), 'WARDROBE_PATH',
                     lambda item: check_loadout_items(LOADOUT, {'helmet': item},
                                                      loadout_path='outfits/\u1fbc\u0342/daily.json'))
        # Invalid loadout_path inputs are rejected when passed directly.
        for bad_path, code in ((123, 'WARDROBE_PATH'), (Path(loadout_path), 'WARDROBE_PATH'),
                               ('cafe\u0301/daily.json', 'WARDROBE_PATH'),
                               ('outfits/a\x7fb.json', 'WARDROBE_PATH'),
                               ('outfits/' + 'é' * 126 + '.json', 'WARDROBE_PATH'),
                               ('', 'RIG_PATH'), ('../daily.json', 'RIG_PATH'),
                               ('/daily.json', 'RIG_PATH'), ('outfits/NUL .json', 'RIG_PATH')):
            with self.subTest(bad_path=bad_path):
                self.rejects(bad_path, code, lambda path: check_loadout_items(LOADOUT, {'helmet': ITEM},
                                                                              loadout_path=path))

    def test_items_must_be_a_mapping_even_for_an_empty_loadout(self):
        for items in (None, ['helmet'], [ITEM], 'helmet', []):
            with self.subTest(items=items):
                loadout = LOADOUT if items != [] else dict(LOADOUT, slots={})
                self.rejects(items, 'WARDROBE_ITEMS', lambda value: check_loadout_items(loadout, value))

    def test_invalid_schema_reports_do_not_echo_rejected_paths(self):
        path = '/private/example/invalid.glb'
        for value in (edit(ITEM, 'mesh/path', path), dict(LOADOUT, **{path: 0})):
            with self.subTest(kind=value['kind']):
                with self.assertRaises(RigError) as caught:
                    validate_contract(value)
                self.assertNotIn(path, json.dumps(caught.exception.report))

    def test_oversized_python_numbers_still_raise_a_contract_error(self):
        for value, field in ((ITEM, 'fit_padding_m'), (LOADOUT, 'slots/helmet/offset/rotation/3')):
            with self.subTest(field=field):
                self.rejects(edit(value, field, 10 ** 5000), 'WARDROBE_SCHEMA')

    def test_skill_links_rigging_wardrobe_and_lookdev_guides_once(self):
        skill = (ROOT / 'SKILL.md').read_text(encoding='utf-8')
        reference_map = skill.split('## Reference map\n', 1)[1].split('\n## ', 1)[0]
        for guide in ('3d-rigging.md', 'rig-2d-bridge.md', 'wardrobe-contracts.md', 'lookdev-cube-lut.md', 'continuity-rig-comparison.md', 'silent-video-composite.md', 'studio-bundle.md'):
            self.assertEqual(reference_map.count(f'](references/{guide})'), 1, guide)

    def test_guide_requires_self_contained_meshes(self):
        mesh_rule = ' '.join(GUIDE.split('- `mesh`', 1)[1].split('- `slot_id`', 1)[0].split())
        self.assertIn('self-contained GLB', mesh_rule)
        self.assertIn('reject external resources before loading', mesh_rule)

    def test_guide_rejects_a_loadout_parent_replaced_after_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / 'project'
            parent = root / 'outfits'
            parent.mkdir(parents=True)
            (parent / 'daily.json').write_text(json.dumps(LOADOUT), encoding='utf-8')
            outside = root.parent / 'outside'
            outside.mkdir()
            (outside / 'daily.json').write_text('{}', encoding='utf-8')
            link = root / 'redirect'
            try:
                link.symlink_to(outside, target_is_directory=True)
            except OSError as exc:
                self.skipTest(f'Directory symlinks unavailable: {exc}')
            safe_path = rig_errors.safe_path

            def replace_parent(*args, **kwargs):
                path = safe_path(*args, **kwargs)
                parent.rename(root / 'original')
                link.rename(parent)
                return path

            with patch.object(rig_errors, 'safe_path', replace_parent):
                read = guide_example('read_loadout_manifests')
                with self.assertRaises(RigError) as caught:
                    read(root, 'outfits/daily.json')
            self.assertIn(caught.exception.report['code'], ('RIG_PAYLOAD_IO', 'RIG_PAYLOAD_PATH', 'RIG_PATH'))

    def test_guide_bounds_loadout_reads_even_if_the_file_grows(self):
        stream = BytesIO(b' ' * 128)
        with patch.object(rig_errors, 'MAX_JSON_BYTES', 64), patch.object(
                rig_errors, 'open_payload', return_value=nullcontext((stream, None))):
            read = guide_example('read_loadout_manifests')
            self.rejects('daily.json', 'RIG_LIMIT_JSON', lambda path: read(ROOT, path))
        self.assertEqual(stream.tell(), 65)

    def test_guide_uses_project_root_and_checks_native_rig(self):
        read_manifests = guide_example('read_loadout_manifests')
        rig = json.loads((ROOT / 'examples/rig-3d/humanoid/rig.json').read_text(encoding='utf-8'))
        loadout = deepcopy(LOADOUT)
        for field in ('id', 'version', 'archetype'):
            loadout['rig'][field] = rig[field]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / 'project'

            def write_manifest(reference, manifest):
                payload = manifest if isinstance(manifest, bytes) else json.dumps(manifest).encode('utf-8')
                path = root / reference['path']
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
                reference.update(bytes=len(payload), sha256=sha256(payload).hexdigest())

            rig_manifest = loadout['rig']['manifest']
            item_manifest = loadout['slots']['helmet']['item']['manifest']
            write_manifest(rig_manifest, rig)
            write_manifest(item_manifest, ITEM)
            loadout_path = 'outfits/daily/loadout.json'

            def read(value):
                write_manifest({'path': loadout_path}, value)
                return read_manifests(root, loadout_path)

            self.rejects(edit(loadout, 'rig', KeyError), 'WARDROBE_SCHEMA', read)
            self.rejects(standalone_loadout(), 'WARDROBE_KIND', read)
            self.assertEqual(read(loadout), (loadout, rig, {'helmet': ITEM}))
            for field, bad in (('id', 'another-rig'), ('version', '9.0.0'), ('archetype', 'quadruped')):
                with self.subTest(field=field):
                    # The manifest still matches the pinned hash after changing its identity.
                    write_manifest(rig_manifest, dict(rig, **{field: bad}))
                    self.rejects(loadout, 'WARDROBE_MISMATCH', read)
            write_manifest(rig_manifest, rig)
            for prefix in ('rig/manifest/', 'slots/helmet/item/manifest/'):
                self.rejects(edit(loadout, prefix + 'bytes', 1), 'WARDROBE_BYTES', read)
                self.rejects(edit(loadout, prefix + 'sha256', 'f' * 64), 'WARDROBE_HASH', read)
            # Matching identity and digest alone cannot establish a native rig.
            write_manifest(rig_manifest, {field: rig[field] for field in ('id', 'version', 'archetype')})
            self.rejects(loadout, 'RIG_SCHEMA', read)
            write_manifest(rig_manifest, rig)
            for field, token in (('mesh/bytes', '20480.000000000000001'), ('fit_padding_m', '-1e-400')):
                with self.subTest(field=field, token=token):
                    write_manifest(item_manifest, raw_number(ITEM, field, token))
                    self.rejects(loadout, 'WARDROBE_SCHEMA', read)
            write_manifest(item_manifest, ITEM)
            translation = 'slots/helmet/offset/translation_m/0'
            self.rejects(raw_number(loadout, translation, '1.00000000000000001'), 'WARDROBE_SCHEMA', read)
            self.assertEqual(read(raw_number(loadout, translation, '0.99999999999999999')),
                             (edit(loadout, translation, 1.0), rig, {'helmet': ITEM}))
            for bad_item in (edit(ITEM, 'mesh/path', loadout_path + '/helmet.glb'),
                             edit(ITEM, 'mesh/path', 'Outfits/helmet.glb'),
                             edit(ITEM, 'mesh/path', 'outfits/Daily/helmet.glb'),
                             dict(ITEM, extensions=[dict(namespace='notes', payload=record(loadout_path))]),
                             dict(ITEM, extensions=[dict(namespace='notes', payload=record('outfits/daily'))])):
                with self.subTest(mesh=bad_item['mesh']['path'], extensions=bad_item.get('extensions')):
                    write_manifest(item_manifest, bad_item)
                    self.rejects(loadout, 'WARDROBE_PATH', read)
            sibling_item = edit(ITEM, 'mesh/path', 'outfits/daily/helmet.glb')
            write_manifest(item_manifest, sibling_item)
            self.assertEqual(read(loadout), (loadout, rig, {'helmet': sibling_item}))

    def test_generated_schemas_are_registered_valid_and_independent(self):
        from jsonschema import Draft202012Validator
        generated = {path.name: value for path, value in generated_schemas().items()}
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS})
        for (name, schema), value in zip(schemas().items(), (ITEM, LOADOUT)):
            with self.subTest(name=name):
                self.assertEqual(generated[name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
                Draft202012Validator.check_schema(schema)
                Draft202012Validator(schema).validate(value)
                schema['properties'].clear()
                self.assertTrue(schemas()[name]['properties'])

    def test_guide_describes_the_installed_rig_conventions(self):
        from rig_math import unit
        from rig_templates import load_rig_template
        # The guide's reason for never reading a sign from a name: left is not one side of X.
        sides = {name: next(bone['head'][0] for bone in load_rig_template(template)['bones'] if bone['role'] == name)
                 for template, name in (('humanoid', 'upper-arm.left'), ('robotic', 'jaw.left'))}
        self.assertLess(sides['upper-arm.left'], 0)
        self.assertGreater(sides['jaw.left'], 0)
        head = next(bone for bone in load_rig_template('humanoid')['bones']
                    if bone['role'] == ITEM['reference_bone']['role'])
        axis = [b - a for a, b in zip(head['head'], head['tail'])]
        self.assertEqual(unit(axis).tolist(), ITEM['reference_bone']['direction'])

    def test_guide_alignment_preserves_the_outer_side_of_a_downward_leg(self):
        import numpy as np
        from rig_math import unit
        from rig_templates import load_rig_template

        alignment = guide_example('rest_alignment')
        leg = next(bone for bone in load_rig_template('quadruped')['bones']
                   if bone['role'] == 'upper-leg.front.left')
        head = np.asarray(leg['head'])
        reference = unit(np.subtract(leg['tail'], head))
        item = dict(ITEM, archetype='quadruped', slot_id='pauldron_left', push_direction='lateral',
                    reference_bone=dict(ITEM['reference_bone'], role=leg['role'], direction=reference.tolist()))
        direction = validate_contract(item)['reference_bone']['direction']
        outward = np.array([-1, 0, 0])
        for target in (reference, np.array([0., -1., 0.]), reference * [1, 1, -1]):
            with self.subTest(target=target):
                rotation = alignment(direction, head, head + target)
                np.testing.assert_allclose(rotation @ reference, target, rtol=0, atol=1e-12)
                lean = math.acos(np.clip(reference @ target, -1, 1))
                self.assertGreaterEqual(outward @ rotation @ outward, math.cos(lean) - 1e-12)

    def test_guide_alignment_rejects_degenerate_and_nearly_opposite_targets(self):
        alignment = guide_example('rest_alignment')
        reference = [0, 1, 0]
        head = [0, 0, 0]
        target = [math.sin(math.radians(179)), math.cos(math.radians(179)), 0]
        for actual, expected in zip(alignment(reference, head, target) @ reference, target):
            self.assertAlmostEqual(actual, expected)
        for angle in (179.1, 180):
            theta = math.radians(angle)
            self.rejects([math.sin(theta), math.cos(theta), 0], 'WARDROBE_ALIGNMENT',
                         lambda tail: alignment(reference, head, tail))
        self.rejects(head, 'RIG_ZERO_VECTOR', lambda tail: alignment(reference, head, tail))

    def test_guide_lateral_push_reports_midline_with_a_tolerance(self):
        lateral_sign = guide_example('lateral_sign')
        for head_x in (0, -1e-17, 1e-17, -1e-6, 1e-6):
            self.rejects(head_x, 'WARDROBE_PUSH_DIRECTION', lateral_sign)
        self.assertEqual(lateral_sign(-1.01e-6), -1)
        self.assertEqual(lateral_sign(1.01e-6), 1)

    def test_importing_the_contracts_loads_no_optional_package(self):
        code = ('import sys; sys.path.insert(0, sys.argv[1]); import wardrobe_contracts; wardrobe_contracts.schemas();'
                'print([n for n in ("numpy", "jsonschema", "bpy") if n in sys.modules])')
        result = subprocess.run([sys.executable, '-c', code, str(ROOT / 'scripts')],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual((result.returncode, result.stdout.strip()), (0, '[]'), result.stderr)


def standalone_item(name='shoulder', slot='pauldron_left', mode='rigid_socket'):
    return dict(schema_version=1, kind='wardrobe-item', id=name, version='1.0.0',
                coordinate_system=deepcopy(COORDINATES), mesh=dict(id='mesh', version='1.0.0', path='meshes/a.glb', sha256='a'*64),
                slot_id=slot, archetype='humanoid', reference_bone=dict(role='upper-arm.left', span_m=.3, girth_m=.4),
                binding_mode=mode, fit_padding_m=.01, occluded_body_tags=['arm'])


def standalone_loadout(*items):
    return dict(schema_version=1, kind='wardrobe-loadout', id='outfit', version='1.0.0',
                coordinate_system=deepcopy(COORDINATES), rig=dict(id='rig', version='1.0.0', path='rig/rig.json', sha256='b'*64),
                equipped=[dict(slot_id=x['slot_id'], item_id=x['id'], item_version=x['version'], item_sha256=object_hash(x),
                               socket_offset=dict(translation_m=[0, 0, 0], rotation_xyzw=[0, 0, 0, 1])) for x in items])


class WardrobeTests(unittest.TestCase):
    def test_windows_device_names_in_reference_paths(self):
        for factory, ref in ((standalone_item, 'mesh'), (standalone_loadout, 'rig')):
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
        a, b = standalone_item(), standalone_item('cape', 'cape', 'skinned_transfer')
        for x in (a, b, standalone_loadout(a, b)):
            self.assertIs(validate_contract(x), x)
        self.assertIsNotNone(validate_loadout(standalone_loadout(a, b), [a, b]))
        s = schemas()
        self.assertEqual(s['wardrobe-item.schema.json']['$schema'], 'https://json-schema.org/draft/2020-12/schema')
        s['wardrobe-item.schema.json']['properties'].clear()
        self.assertTrue(schemas()['wardrobe-item.schema.json']['properties'])

    def test_bad_items(self):
        for field, value in [('fit_padding_m', -.1), ('fit_padding_m', float('nan')), ('slot_id', 'shoes'),
                             ('binding_mode', 'other'), ('archetype', 'unknown')]:
            x = standalone_item(); x[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(RigError): validate_contract(x)
        for field, value in [('span_m', 0), ('girth_m', -1), ('span_m', float('inf'))]:
            x = standalone_item(); x['reference_bone'][field] = value
            with self.subTest(field=field), self.assertRaises(RigError): validate_contract(x)
        x = standalone_item(); x['coordinate_system']['up'] = '+Z'
        with self.assertRaises(RigError): validate_contract(x)
        x = standalone_item(); x['mesh']['path'] = '../mesh.glb'
        with self.assertRaises(RigError): validate_contract(x)

    def test_loadout_semantics(self):
        a = standalone_item(); l = standalone_loadout(a)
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
        x = standalone_item(); x['fit_padding_m'] = 0
        validate_contract(x)
        for field, value in [('schema_version', True), ('schema_version', 1.0), ('fit_padding_m', 101)]:
            y = deepcopy(x); y[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(RigError): validate_contract(y)
        for path in ('/absolute/file.glb', 'CON', 'a\\b.glb'):
            y = deepcopy(x); y['mesh']['path'] = path
            with self.subTest(path=path), self.assertRaises(RigError): validate_contract(y)
        l = standalone_loadout(x)
        for field, value in [('item_version', '2.0.0'), ('item_sha256', '0'*64)]:
            y = deepcopy(l); y['equipped'][0][field] = value
            with self.subTest(field=field), self.assertRaises(RigError): validate_loadout(y, [x])
        y = deepcopy(l); y['equipped'][0]['socket_offset']['translation_m'][0] = 101
        with self.assertRaises(RigError): validate_contract(y)


class WardrobeFormatTests(unittest.TestCase):
    def test_both_v1_formats_round_trip_and_exclude_mixed_fields(self):
        from jsonschema import Draft202012Validator

        wearable = standalone_item()
        outfit = standalone_loadout(wearable)
        for project, standalone, field, other in (
                (ITEM, wearable, 'mesh_to_bone', 'mesh'),
                (LOADOUT, outfit, 'slots', 'equipped')):
            schema = schemas()[project['kind'] + '.schema.json']
            validator = Draft202012Validator(schema)
            for value in (project, standalone):
                with self.subTest(kind=value['kind']), tempfile.TemporaryDirectory() as directory:
                    validator.validate(value)
                    path = Path(directory).resolve() / 'record.json'
                    path.write_text(json.dumps(value), encoding='utf-8')
                    self.assertEqual(read_contract(path), value)
            for mixed in (dict(standalone, **{field: project[field]}),
                          dict(project, **{other: standalone[other]})):
                self.assertFalse(validator.is_valid(mixed))
                with self.assertRaises(RigError):
                    validate_contract(mixed)

    def test_standalone_references_are_direct_file_identities(self):
        wearable = standalone_item()
        outfit = standalone_loadout(wearable)
        self.assertEqual(file_references(wearable), [wearable['mesh']])
        self.assertEqual(file_references(outfit), [outfit['rig']])

    def test_version_number_rules_remain_specific_to_each_format(self):
        for value in (ITEM, LOADOUT):
            validate_contract(dict(value, schema_version=1.0))
        for value in (standalone_item(), standalone_loadout()):
            with self.assertRaises(RigError):
                validate_contract(dict(value, schema_version=1.0))

    def test_loadout_validators_require_matching_record_formats(self):
        wearable = standalone_item(ITEM['id'], 'helmet')
        outfit = standalone_loadout(wearable)
        # Even a matching identity, slot and digest cannot supply missing placement data.
        for value, items in ((outfit, {}), (LOADOUT, {'helmet': wearable})):
            with self.assertRaises(RigError):
                check_loadout_items(value, items)
        with self.assertRaises(RigError):
            validate_loadout(LOADOUT, [wearable])
        outfit['equipped'][0]['item_sha256'] = object_hash(ITEM)
        with self.assertRaises(RigError):
            validate_loadout(outfit, [ITEM])


if __name__ == '__main__':
    unittest.main()
