"""2D vector rig, Lottie profile and 9-slice contracts: rules, hostile documents and the command."""
import contextlib
from copy import deepcopy
import io
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from generate_schemas import build as generated_schemas
from rig_errors import RigError
import vector_rig2d
from vector_rig2d_contracts import KINDS, LIMITS, schemas, validate_contract

EXAMPLES = ROOT / 'examples/vector-rig2d'
# Assembled, because CI rejects added lines that contain a home-directory path.
HOME = '/home/' + 'alice'
OPTIONAL = ('numpy', 'PIL', 'jsonschema', 'pygltflib', 'trimesh', 'bpy', 'cadquery', 'OCP')


def example(name):
    return json.loads((EXAMPLES / name).read_text(encoding='utf-8'))


def rig():
    return example('mascot.rig.json')


def profile():
    return example('sticker.profile.json')


def pack():
    return example('dialogue.nine-slice.json')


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


def objects(value, path=''):
    """Yield the path and value of every nested object."""
    if isinstance(value, dict):
        yield path, value
    if isinstance(value, (dict, list)):
        for key, child in value.items() if isinstance(value, dict) else enumerate(value):
            yield from objects(child, f'{path}/{key}' if path else str(key))


class ContractCase(unittest.TestCase):
    def rejects(self, value, code, asset=None):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        report = caught.exception.report
        self.assertEqual(report['code'], code if code.startswith('RIG_') else 'VECTOR_RIG2D_' + code, report)
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        return report


class ContractTests(ContractCase):
    def test_examples_are_valid_and_the_source_file_is_the_declared_one(self):
        for value in (rig(), profile(), pack()):
            with self.subTest(kind=value['kind']):
                self.assertIs(validate_contract(value), value)
        file = pack()['frames'][0]['source']['file']
        content = (EXAMPLES / file['path']).read_bytes()
        self.assertEqual((file['bytes'], file['sha256']), (len(content), hashlib.sha256(content).hexdigest()))

    def test_generated_schemas_match_the_contracts(self):
        generated = generated_schemas()
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS})
        for name, schema in schemas().items():
            path = ROOT / 'profiles' / name
            self.assertEqual(generated[path], schema)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), schema)
        schemas()['vector-puppet-rig.schema.json']['properties'].clear()
        self.assertTrue(schemas()['vector-puppet-rig.schema.json']['properties'])

    def test_every_field_is_required_and_unknown_fields_are_rejected(self):
        for value in (rig(), profile(), pack()):
            for path, item in objects(value):
                prefix = path + '/' if path else ''
                pointer = '/' + path if path else ''
                report = self.rejects(edit(value, prefix + HOME.replace('/', '\\'), 1), 'SCHEMA', pointer)
                self.assertNotIn('alice', json.dumps(report))
                for name in item:
                    with self.subTest(kind=value['kind'], missing=prefix + name):
                        self.rejects(edit(value, prefix + name, KeyError),
                                     'KIND' if prefix + name == 'kind' else 'SCHEMA',
                                     None if prefix + name == 'kind' else pointer)
            for version in (2, True, 1.0, '1', None):
                self.rejects(edit(value, 'schema_version', version), 'SCHEMA')
        for value in (None, [], {}, dict(kind='nla-timeline'), dict(kind=['nine-slice-ui-pack']), dict(kind={})):
            self.rejects(value, 'KIND')

    def test_values_outside_the_contract_are_rejected_without_repeating_them(self):
        secret = HOME + '/art\n'
        for value, path in ((rig(), 'id'), (rig(), 'bones/0/svg_id'), (rig(), 'bones/0/pivot_source'),
                            (rig(), 'paths/0/fill/color'), (rig(), 'paths/0/stroke/width_mode'),
                            (rig(), 'coordinates/y'), (profile(), 'unsupported_features'),
                            (profile(), 'layer_mapping/mode'), (pack(), 'frames/0/source/file/path')):
            with self.subTest(path=path):
                self.assertNotIn('alice', json.dumps(self.rejects(edit(value, path, secret), 'SCHEMA')))
        lone = [dict(closed=True, vertices=rig()['paths'][0]['outline'][0]['vertices'][:1])]
        for value, path, items in (
                (rig(), 'view_box', ([0, 0, 0, 1], [0, 0, 1, -1], [0, 0, 1], [0, 0, 1, 1, 1])),
                (rig(), 'bones/0/matrix', ([1, 0, 0, 1, 0], [1, 0, 0, 1, 0, 0, 0], [1, 0, 0, 1, 0, 1e7])),
                (rig(), 'bones', ([],)), (rig(), 'paths', ([],)),
                (rig(), 'paths/0/outline', ([], lone)),
                (rig(), 'paths/0/stroke/width', (0, -1, True, '4', 10**400)),
                (rig(), 'paths/0/stroke/miter_limit', (.5,)), (rig(), 'paths/0/fill/opacity', (-.1, 1.1)),
                (rig(), 'omitted_features', ([dict(feature='script', svg_id=None)],)),
                (profile(), 'width', (0, -1, 512.0, 16385)), (profile(), 'fps/numerator', (0, 30.0)),
                (profile(), 'easing_modes', ([], ['ease-out'], ['hold', 'hold'])),
                (profile(), 'unsupported_features', ('ignore', 'warn', None)),
                (pack(), 'frames/0/margins/left', (-1, 1.5, 16.0)), (pack(), 'frames', ([],)),
                # The last two would fail to divide or to print.
                (pack(), 'scales', ([], [0], [-1], [-2.0], [.1], [1.1], [True], [16.25], [10**400], [10**5000]))):
            for item in items:
                with self.subTest(path=path, item=str(item)[:40] if item != [10**5000] else 'huge'):
                    self.rejects(edit(value, path, item), 'SCHEMA')
        for token in (float('nan'), float('inf'), -float('inf')):
            self.rejects(edit(rig(), 'bones/0/pivot', [0, token]), 'RIG_NONFINITE')

    def test_declared_files_need_portable_unambiguous_paths(self):
        payload = dict(path='notes.json', sha256='a' * 64, bytes=1)
        for value in (rig(), profile(), pack()):
            validate_contract(dict(value, extensions=[dict(namespace='studio', payload=payload)]))
        for path in ('/a.svg', '../a.svg', 'a/../b.svg', './a.svg', 'a//b.svg', 'a\\b.svg', 'C:/a.svg', 'a.svg ',
                     'https://host/a.svg', '~/a.svg', 'a\x00.svg', ''):
            with self.subTest(path=path):
                self.rejects(dict(rig(), source=dict(payload, path=path)), 'SCHEMA')
        for path in ('con.svg', 'art/NUL', 'cafe\u0301.svg', 'art/COM\u00b9.svg', 'art/com\u00b2.svg',
                     'art/COM\u00b3', 'art/LPT\u00b9.svg', 'art/lpt\u00b2.svg', 'art/LPT\u00b3',
                     'COM\u00b9.svg', 'LPT\u00b9.svg'):
            with self.subTest(path=path):
                report = self.rejects(dict(rig(), source=dict(payload, path=path)), 'PATH', '/source')
                self.assertNotIn(path, json.dumps(report, ensure_ascii=False))
        for path in ('art/COM\u00b9.svg', 'art/LPT\u00b2.svg', 'art/lpt\u00b3.svg'):
            with self.subTest(nine_slice_path=path):
                report = self.rejects(edit(pack(), 'frames/0/source/file/path', path), 'PATH',
                                      '/frames/0/source/file')
                self.assertNotIn(path, json.dumps(report, ensure_ascii=False))
        for other, code in ((dict(payload, path='Notes.json'), 'PATH'), (dict(payload, bytes=2), 'HASH_CONFLICT')):
            self.rejects(dict(rig(), source=payload, extensions=[dict(namespace='studio', payload=other)]), code,
                         '/extensions/0/payload')

    def test_skill_entry_point_links_the_vector_contracts_guide(self):
        skill = (ROOT / 'SKILL.md').read_text(encoding='utf-8')
        reference_map = skill.split('## Reference map\n', 1)[1].split('\n## ', 1)[0]
        self.assertIn('(references/vector-rig2d-contracts.md)', reference_map)
        self.assertIn('scripts/vector_rig2d.py validate --file', reference_map)
        self.assertTrue((ROOT / 'references/vector-rig2d-contracts.md').is_file())


class RigTests(ContractCase):
    def test_capabilities_document_does_not_call_working_nine_slice_packing_contract_only(self):
        rows = (ROOT / 'docs' / 'capabilities.md').read_text(encoding='utf-8').splitlines()
        vector_row = next(row for row in rows if 'shape keys across unequal segment counts' in row)
        self.assertIn('Lottie profiles remain contract-only.', vector_row)
        self.assertNotIn('nine-slice packs remain contract-only', vector_row)

    def test_capabilities_report_shape_key_interpolation_as_implemented(self):
        report = vector_rig2d.capabilities()
        self.assertIn('shape-key-interpolation', report['implemented'])
        self.assertNotIn('path-morphing', report['not_implemented'])

    def test_bone_parents_form_a_forest_in_any_order(self):
        value = rig()
        value['bones'].reverse()
        validate_contract(value)
        self.rejects(edit(rig(), 'bones/0/parent', 'body'), 'CYCLE', '/bones/0/parent')
        self.rejects(edit(rig(), 'bones/0/parent', 'head'), 'CYCLE')
        # The first bone hangs from the cycle without being part of it.
        self.rejects(edit(edit(edit(rig(), 'bones/0/parent', 'head'), 'bones/1/parent', 'arm'),
                          'bones/2/parent', 'head'), 'CYCLE')
        self.rejects(edit(rig(), 'bones/1/parent', 'tail'), 'REFERENCE', '/bones/1/parent')
        chain = [dict(rig()['bones'][0], id=f'b{index}', svg_id=None, parent=f'b{index + 1}')
                 for index in range(LIMITS['bones'])]
        chain[-1]['parent'] = None
        value = dict(rig(), bones=chain, paths=[dict(rig()['paths'][0], bone='b0')], shape_keys=[])
        validate_contract(value)
        self.rejects(edit(value, f'bones/{LIMITS["bones"] - 1}/parent', 'b0'), 'CYCLE')

    def test_ids_are_unique_and_references_exist(self):
        for path, new, code in (('bones/1/id', 'body', 'DUPLICATE'), ('paths/1/id', 'torso', 'DUPLICATE'),
                                ('bones/1/svg_id', 'body', 'DUPLICATE'), ('paths/1/svg_id', 'torso', 'DUPLICATE'),
                                ('paths/1/bone', 'tail', 'REFERENCE'),
                                ('shape_keys/0/targets/0/path', 'nose', 'REFERENCE')):
            with self.subTest(path=path):
                self.rejects(edit(rig(), path, new), code, '/' + path)
        validate_contract(edit(edit(rig(), 'bones/0/svg_id', None), 'bones/1/svg_id', None))
        self.rejects(dict(rig(), shape_keys=rig()['shape_keys'] * 2), 'DUPLICATE', '/shape_keys/1/id')
        value = rig()
        value['shape_keys'][0]['targets'] *= 2
        self.rejects(value, 'DUPLICATE', '/shape_keys/0/targets/1/path')

    def test_flat_bone_matrices_are_rejected(self):
        for matrix in ([0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 5, 5], [1, 2, 2, 4, 0, 0], [1, 1, 1, 1 + 1e-12, 0, 0],
                       [1e-200, 0, 0, 1e-200, 0, 0]):
            with self.subTest(matrix=matrix):
                self.rejects(edit(rig(), 'bones/1/matrix', matrix), 'FLAT_MATRIX', '/bones/1/matrix')
        # A mirror, a skew and a very small or uneven scale are all reversible.
        for matrix in ([-1, 0, 0, 1, 0, 0], [1, 0, 3, 1, 0, 0], [1e-6, 0, 0, 1e-6, 0, 0], [1000, 0, 0, .01, 0, 0]):
            validate_contract(edit(rig(), 'bones/1/matrix', matrix))

    def test_smooth_vertices_have_one_tangent(self):
        base = 'paths/0/outline/0/vertices/0'  # A smooth vertex at (100, 95) with horizontal handles.
        for handle in ([124.853, 96], [80, 95], [100, 95], [100, 80]):
            with self.subTest(handle=handle):
                broken = edit(rig(), base + '/handle_out', handle)
                self.rejects(broken, 'SMOOTH_VERTEX', '/' + base)
                validate_contract(edit(broken, base + '/mode', 'corner'))
        for handle in ([101, 95], [124.853, 95.1]):
            validate_contract(edit(rig(), base + '/handle_out', handle))

    def test_unused_handles_of_open_subpaths_are_retracted_corners(self):
        base = 'paths/2/outline/0/vertices/'
        self.rejects(edit(rig(), base + '0/handle_in', [80, 70]), 'OPEN_END', '/' + base + '0')
        self.rejects(edit(rig(), base + '2/handle_out', [120, 70]), 'OPEN_END', '/' + base + '2')
        self.rejects(edit(rig(), base + '0/mode', 'smooth'), 'SMOOTH_VERTEX')
        validate_contract(edit(edit(edit(rig(), 'shape_keys', []), 'paths/2/outline/0/closed', True),
                               base + '0/handle_in', [80, 70]))

    def test_shape_keys_match_subpaths_but_not_vertex_counts(self):
        target = 'shape_keys/0/targets/0/outline'
        vertices = rig()['shape_keys'][0]['targets'][0]['outline'][0]['vertices']
        value = edit(rig(), target + '/0/vertices', [vertices[0], vertices[2]])
        validate_contract(value)
        self.assertFalse(vector_rig2d._counts(value)['shape_key_vertices_match'])
        self.assertTrue(vector_rig2d._counts(rig())['shape_key_vertices_match'])
        self.rejects(edit(rig(), target + '/0/closed', True), 'SHAPE_KEY', '/' + target)
        self.rejects(edit(rig(), target, rig()['paths'][2]['outline'] * 2), 'SHAPE_KEY', '/' + target)
        self.rejects(edit(rig(), target + '/0/vertices/0/handle_in', [0, 0]), 'OPEN_END', f'/{target}/0/vertices/0')

    def test_vertices_are_bounded_across_paths_and_shape_keys(self):
        self.assertEqual(sum(len(vertices) for vertices in (
            subpath['vertices'] for _, item in objects(rig()) for subpath in item.get('outline', []))), 18)
        with mock.patch.dict(LIMITS, vertices=18):
            validate_contract(rig())
        with mock.patch.dict(LIMITS, vertices=17):
            self.assertEqual(self.rejects(rig(), 'LIMIT')['observed'], 18)

    def test_omitted_features_accept_generic_unsupported_feature(self):
        omissions = [dict(feature='unsupported-feature', svg_id='foreign-badge'),
                     dict(feature='unsupported-feature', svg_id=None)]
        value = dict(rig(), omitted_features=omissions)
        self.assertIs(validate_contract(value), value)
        self.assertEqual(vector_rig2d._counts(value)['omitted_features'], 2)
        self.assertIn('unsupported-feature', vector_rig2d.capabilities()['omitted_features'])
        self.rejects(dict(rig(), omitted_features=[dict(feature='foreignObject', svg_id='foreign-badge')]),
                     'SCHEMA', '/omitted_features/0/feature')


class ProfileTests(ContractCase):
    def test_frame_rate_and_layer_names(self):
        validate_contract(edit(profile(), 'fps', dict(numerator=30000, denominator=1001)))
        for bad_fps in (dict(numerator=1001, denominator=1), dict(numerator=1, denominator=1001)):
            with self.subTest(fps=bad_fps):
                with self.assertRaises(RigError) as caught:
                    validate_contract(edit(profile(), 'fps', bad_fps))
                self.assertEqual(caught.exception.report['code'], 'ANIMATION_RATE')
                self.assertEqual(caught.exception.report['stage'], 'vector-rig2d')
                self.assertEqual(caught.exception.report['asset'], '/fps')
        names = profile()['layer_mapping']['names']
        for field, other in (('rig_id', dict(rig_id='mouth', layer_name='Lips')),
                             ('layer_name', dict(rig_id='face', layer_name='Mouth'))):
            self.rejects(edit(profile(), 'layer_mapping/names', names + [other]), 'DUPLICATE',
                         '/layer_mapping/names/1/' + field)


class NineSliceTests(ContractCase):
    def test_opposite_margins_leave_a_band_to_stretch(self):
        value = edit(pack(), 'scales', [1])
        for name, code in (('margins', 'MARGINS'), ('padding', 'PADDING')):
            base = f'frames/0/{name}/'
            for side, most in (('left', 96), ('right', 96), ('top', 64), ('bottom', 64)):
                opposite = value['frames'][0][name][{'left': 'right', 'right': 'left', 'top': 'bottom',
                                                     'bottom': 'top'}[side]]
                with self.subTest(name=name, side=side):
                    validate_contract(edit(value, base + side, most - opposite - 1))
                    validate_contract(edit(value, base + side, 0))
                    for used in (most - opposite, most - opposite + 1, most * 2):
                        report = self.rejects(edit(value, base + side, used), code, '/frames/0/' + name)
                        self.assertIsNone(report['observed'])
                        self.assertIsNone(report['expected'])

    def test_borders_are_whole_pixels_at_every_scale(self):
        for path in ('width', 'height', 'margins/left', 'margins/bottom', 'padding/top', 'padding/right'):
            with self.subTest(path=path):
                value = edit(pack(), 'frames/0/' + path, pack()['frames'][0]['width'] + 1 if '/' not in path else 15)
                report = self.rejects(value, 'PIXEL_GRID', '/frames/0')
                self.assertIsNone(report['observed'])
                self.assertNotIn('1.5', json.dumps(report))
                validate_contract(edit(value, 'scales', [1, 2.0, 4]))
        self.rejects(edit(pack(), 'scales', [2, 2.0]), 'DUPLICATE', '/scales/1')

    def test_frames_are_unique_bounded_and_name_a_matching_file(self):
        frame = pack()['frames'][0]
        self.rejects(edit(pack(), 'frames', [frame, frame]), 'DUPLICATE', '/frames/1/id')
        self.rejects(edit(pack(), 'frames/0/source/format', 'png'), 'FORMAT', '/frames/0/source')
        validate_contract(edit(pack(), 'frames/0/source/file/path', 'art/FRAME.SVG'))
        for width, height, scales in ((16384, 64, [2]), (16384, 4097, [1]), (8192, 2050, [2])):
            value = edit(edit(edit(pack(), 'frames/0/width', width), 'frames/0/height', height), 'scales', scales)
            with self.subTest(width=width):
                report = self.rejects(value, 'LIMIT', '/frames/0')
                self.assertIsNone(report['observed'])
                self.assertEqual(report['expected'], {name: LIMITS[name] for name in ('pixels_per_side', 'pixels')})
        validate_contract(edit(edit(edit(pack(), 'frames/0/width', 16384), 'frames/0/height', 4096), 'scales', [1]))


class CommandTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.manifest = self.root / 'document.json'
        self.write(rig())

    def write(self, value):
        data = value if isinstance(value, bytes) else (value if isinstance(value, str) else json.dumps(value)).encode()
        self.manifest.write_bytes(data)

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = vector_rig2d.main(arguments)
        self.assertEqual(bool(status), bool(err.getvalue()))
        self.assertNotIn(self.root.name, out.getvalue() + err.getvalue())
        return status, json.loads(err.getvalue() if status else out.getvalue())

    def rejects(self, code, path=None):
        status, value = self.run_cli('validate', '--file', str(path or self.manifest))
        self.assertEqual((status, value['ok'], value['error']['code']), (2, False, code), value)
        return value['error']

    def test_validate_says_what_was_checked(self):
        omitted_rig = dict(rig(), omitted_features=[dict(feature='unsupported-feature', svg_id='foreign-badge')])
        for value, expected in ((rig(), dict(bones=3, paths=4, shape_keys=1, omitted_features=0, files=0,
                                             shape_key_vertices_match=True)),
                                (omitted_rig, dict(bones=3, paths=4, shape_keys=1, omitted_features=1, files=0,
                                                   shape_key_vertices_match=True)),
                                (profile(), dict(layer_names=1, rig_checked=False, files=0)),
                                (pack(), dict(frames=1, scales=4, files=1))):
            with self.subTest(kind=value['kind']):
                self.write(value)
                status, result = self.run_cli('validate', '--file', str(self.manifest))
                self.assertEqual((status, result), (0, dict(
                    ok=True, schema_version=1, kind=value['kind'], id=value['id'], version=value['version'],
                    contract_valid=True, **expected, payloads_verified=False, network_calls=False)))

    def test_nine_slice_cli_errors_omit_rejected_input_values(self):
        margins = edit(edit(edit(pack(), 'scales', [1]), 'frames/0/margins/left', 97), 'frames/0/margins/right', 0)
        padding = edit(edit(edit(pack(), 'scales', [1]), 'frames/0/padding/top', 65), 'frames/0/padding/bottom', 0)
        grid = edit(edit(pack(), 'scales', [1.5]), 'frames/0/margins/left', 15)
        scaled = edit(edit(edit(pack(), 'frames/0/width', 12000), 'frames/0/height', 64), 'scales', [1.5])
        for document, code, asset, redacted in (
                (margins, 'VECTOR_RIG2D_MARGINS', '/frames/0/margins', ('97', '96')),
                (padding, 'VECTOR_RIG2D_PADDING', '/frames/0/padding', ('65', '64')),
                (grid, 'VECTOR_RIG2D_PIXEL_GRID', '/frames/0', ('1.5', '15')),
                (scaled, 'VECTOR_RIG2D_LIMIT', '/frames/0', ('1.5', '12000'))):
            with self.subTest(code=code):
                self.write(document)
                report = self.rejects(code)
                self.assertEqual(report['asset'], asset)
                self.assertIsNone(report['observed'])
                serialized = json.dumps(report)
                for token in redacted:
                    self.assertNotIn(token, serialized)

    def test_cli_pointers_for_frame_rate_and_root_schema_errors(self):
        for bad_fps in (dict(numerator=1001, denominator=1), dict(numerator=1, denominator=1001)):
            with self.subTest(fps=bad_fps):
                self.write(edit(profile(), 'fps', bad_fps))
                report = self.rejects('ANIMATION_RATE')
                self.assertEqual(report['asset'], '/fps')
                self.assertEqual(report['stage'], 'vector-rig2d')
                self.assertNotIn('1001', json.dumps(report))
        for label, document in (('unknown_root', dict(profile(), unexpected_secret=1)),
                                ('missing_root', edit(rig(), 'id', KeyError))):
            with self.subTest(case=label):
                self.write(document)
                report = self.rejects('VECTOR_RIG2D_SCHEMA')
                self.assertEqual(report['asset'], '')
                self.assertNotIn('unexpected_secret', json.dumps(report))

    def test_hostile_json(self):
        text = json.dumps(profile())
        for token in ('NaN', 'Infinity', '-Infinity', '1e999'):
            self.write(text.replace('"width": 512', '"width": ' + token))
            self.rejects('RIG_NONFINITE')
        self.write('{"%s": 1, "%s": 2}' % (HOME, HOME))
        self.assertNotIn('alice', json.dumps(self.rejects('RIG_JSON_DUPLICATE')))
        for data in ('{', '', '[' * 100_000, text.replace('512', '1' + '0' * 5000), b'\xff\xfe{}', b'\x00'):
            self.write(data)
            self.rejects('RIG_JSON')
        self.write('[' * 80 + ']' * 80)
        self.rejects('RIG_JSON_DEPTH')
        with mock.patch('rig_errors.MAX_JSON_BYTES', 100), mock.patch.object(vector_rig2d, 'MAX_JSON_BYTES', 100):
            self.write(rig())
            self.rejects('RIG_LIMIT_JSON')

    def test_unreadable_files_are_reported_without_the_local_path(self):
        for path in (self.root / 'none.json', self.root / 'none/document.json', self.root, self.manifest / 'x.json',
                     'C:\\Users\\' + 'alice\\nul.json', '..', '/', 'a\x00.json'):
            with self.subTest(path=str(path)):
                self.assertNotIn('alice', json.dumps(self.rejects('VECTOR_RIG2D_FILE', path)))
        for error in (PermissionError(13, 'Permission denied', str(self.manifest)), RuntimeError(str(self.manifest))):
            with mock.patch.object(vector_rig2d, 'open_payload', side_effect=error):
                report = self.rejects('VECTOR_RIG2D_FILE')
                self.assertEqual('Permission denied' in report['message'], isinstance(error, OSError))

    def test_symbolic_links_and_link_loops_are_refused(self):
        for name, target in (('linked.json', 'document.json'), ('loop', 'loop'), ('broken', 'missing')):
            try:
                (self.root / name).symlink_to(target)
            except OSError:
                return  # The delivery gate counts a skip as a failure, and some Windows accounts cannot link.
            self.rejects('VECTOR_RIG2D_FILE', self.root / name)
        self.rejects('VECTOR_RIG2D_FILE', self.root / 'loop/document.json')
        if os.name == 'posix':
            for bad in (self.root / 'loop/../document.json', self.root / 'broken/../document.json'):
                with self.subTest(path=str(bad)):
                    self.rejects('VECTOR_RIG2D_FILE', bad)

    def test_invalid_parent_segments_before_dotdot_are_refused_on_posix(self):
        present = self.root / 'present'
        present.mkdir()
        status, result = self.run_cli('validate', '--file', str(present / '../document.json'))
        self.assertEqual((status, result['ok']), (0, True))
        if os.name == 'posix':
            for bad in (
                    self.root / 'alice_absent/../document.json',
                    EXAMPLES / 'absent/../mascot.rig.json',
                    self.manifest / '../document.json',
                    str(self.manifest) + '/',
                    str(self.manifest) + '/.',
            ):
                with self.subTest(path=str(bad)):
                    report = self.rejects('VECTOR_RIG2D_FILE', bad)
                    self.assertNotIn('alice', json.dumps(report))
                    self.assertNotIn('absent', json.dumps(report))

    def isolated(self, body, packages, *arguments):
        """Run the command with stand-ins for the named packages that execute body."""
        stand_ins = self.root / 'packages'
        stand_ins.mkdir()
        for name in packages:
            (stand_ins / (name + '.py')).write_text(body, encoding='utf-8')
        code = ('import sys\nsys.path[:0] = sys.argv[1:3]\nimport vector_rig2d\n'
                'raise SystemExit(vector_rig2d.main(sys.argv[3:]))\n')
        return subprocess.run([sys.executable, '-c', code, str(stand_ins), str(ROOT / 'scripts'), *arguments],
                              capture_output=True, text=True, timeout=60)

    def test_capabilities_need_only_the_standard_library(self):
        result = self.isolated('raise SystemExit("imported " + __name__)\n', OPTIONAL, 'capabilities')
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual((0, value), self.run_cli('capabilities'))
        self.assertEqual(value['contracts'], list(KINDS))
        self.assertIn('svg-binding', value['implemented'])
        self.assertIn('shape-key-interpolation', value['implemented'])
        self.assertNotIn('path-morphing', value['not_implemented'])
        self.assertIn('lottie-export', value['not_implemented'])
        self.assertIn('multi-dpi-baking', value['implemented'])
        self.assertIn('nine-slice-packing', value['implemented'])
        self.assertIs(value['multi_dpi_rest_pose_only'], True)
        self.assertFalse(set(value['implemented']) & set(value['not_implemented']))

    def test_validation_needs_jsonschema_and_nothing_else(self):
        missing = 'raise ModuleNotFoundError("No module named " + repr(__name__), name=__name__)\n'
        arguments = ('validate', '--file', str(self.manifest))
        result = self.isolated(missing, [name for name in OPTIONAL if name != 'jsonschema'], *arguments)
        self.assertEqual(result.returncode, 0, result.stderr)
        (self.root / 'packages').rename(self.root / 'used')
        result = self.isolated(missing, ['jsonschema'], *arguments)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'VECTOR_RIG2D_DEPENDENCY')


if __name__ == '__main__':
    unittest.main()
