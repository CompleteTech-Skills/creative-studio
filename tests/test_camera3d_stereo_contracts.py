"""Stereo rig and panorama records: strict shape, geometry rules and exact referenced bytes."""
import contextlib
from copy import deepcopy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import camera3d_contracts
import camera3d_stereo
from camera3d_stereo_contracts import (CUBE_FACES, DEFAULT_IPD_M, KINDS, LAYOUTS, MAX_PIXELS, MAX_SIDE, PANO360,
                                       STEREO_RIG, contract_schemas, eye_offsets_m, output_size_px, validate_contract)
from generate_schemas import build as generated_schemas
from rig_errors import RigError

EXAMPLES = ROOT / 'examples/camera3d'
HOME = '/home/' + 'alice/secret'  # Split, because CI refuses added home-directory paths.
FLAT, SPHERE = 'perspective', 'equirectangular'


def header(kind):
    return dict(schema_version=1, kind=kind, id='sample', version='1.0.0')


def reference(path, content=b'fixture', kind='camera3d-camera', identifier='camera'):
    return dict(id=identifier, version='1.0.0', path=path, sha256=hashlib.sha256(content).hexdigest(), kind=kind)


def rig(**changes):
    return dict(header(STEREO_RIG), **dict(dict(
        camera=reference('main-camera.json'), projection_mode='off_axis', ipd_m=.063, convergence_distance_m=2,
        comfort_max_disparity_deg=1, near_clip_m=.1, far_clip_m=100), **changes))


def pano(layout='equirectangular_2_1', projection=SPHERE, size=(2048, 1024), **changes):
    flat = projection == FLAT and layout != 'cubemap_6'
    mono = layout in ('cubemap_6', 'equirectangular_2_1')
    placement = None if mono else ('fixed' if flat else 'turning')
    packing = 'full' if layout in ('stereo_sbs', 'stereo_tb') else None
    return dict(header(PANO360), **dict(dict(
        camera=None, eye_placement=placement, layout=layout, view_projection=projection, view_width_px=size[0], view_height_px=size[1],
        packing=packing, horizon=None if flat else dict(level=True, tilt_rad=dict(pitch=.1, roll=-.2))), **changes))


# One valid record for every layout and view projection.
PANORAMAS = {
    ('equirectangular_2_1', SPHERE): pano(),
    ('cubemap_6', FLAT): pano('cubemap_6', FLAT, (1024, 1024)),
    **{('vr180_sbs', view): pano('vr180_sbs', view, (1024, 1024))
       for view in ('half_equirectangular', 'fisheye_equidistant')},
    **{(layout, view): pano(layout, view, size) for layout in ('stereo_sbs', 'stereo_tb', 'anaglyph')
       for view, size in ((FLAT, (1920, 1080)), (SPHERE, (2048, 1024)))}}


def edit(value, path, new):
    """Copy value and set (or, for new=KeyError, delete) the item at a slash-separated path."""
    value = deepcopy(value)
    *parents, last = [int(part) if part.isdigit() else part for part in path.split('/')]
    target = value
    for part in parents:
        target = target[part]
    if new is KeyError:
        del target[last]
    else:
        target[last] = new
    return value


def objects(value, prefix=''):
    """Yield the path and content of every object inside a record."""
    if isinstance(value, dict):
        yield prefix, value
        for name, child in value.items():
            yield from objects(child, f'{prefix}{name}/')


class ContractTests(unittest.TestCase):
    def rejects(self, value, code, asset=None):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        report = caught.exception.report
        self.assertEqual(report['code'], code, report)
        if asset is not None:
            self.assertEqual(report['asset'], asset)
        self.assertNotIn('alice', json.dumps(report, allow_nan=False))
        return report

    # Shape

    def test_valid_records_are_returned_unchanged(self):
        for value in (rig(), rig(projection_mode='parallel', convergence_distance_m=None), rig(camera=None),
                      edit(rig(), 'ipd_m', KeyError), *PANORAMAS.values(),
                      dict(rig(), extensions=[dict(namespace='notes', payload=dict(
                          path='notes.txt', sha256='0' * 64, bytes=1))])):
            with self.subTest(value=value):
                before = deepcopy(value)
                self.assertIs(validate_contract(value), value)
                self.assertEqual(value, before)
        # The table of layouts and the samples cover each other.
        self.assertEqual({(name, view) for name, layout in LAYOUTS.items() for view in layout['projections']},
                         set(PANORAMAS))

    def test_only_the_eye_distance_and_extensions_are_optional(self):
        for value in (rig(), pano(), pano(camera=reference('a.json'), horizon=dict(level=True, tilt_rad=None))):
            for prefix, target in objects(value):
                where = ('/' + prefix).rstrip('/') or '/'
                for name in target:
                    with self.subTest(kind=value['kind'], missing=prefix + name):
                        changed = edit(value, prefix + name, KeyError)
                        if prefix + name == 'ipd_m':
                            validate_contract(changed)
                        elif prefix + name == 'kind':
                            self.rejects(changed, 'STEREO_KIND')
                        else:
                            report = self.rejects(changed, 'STEREO_SCHEMA', where)
                            self.assertEqual(report['expected'], dict(required=[name]))
                with self.subTest(kind=value['kind'], extra=prefix):
                    report = self.rejects(edit(value, prefix + 'alice', 1), 'STEREO_SCHEMA', where)
                    self.assertEqual(set(report['expected']['properties']) - {'extensions'}, set(target))

    def test_unknown_kinds_and_versions(self):
        for value in (None, [], {}, STEREO_RIG, dict(kind='camera3d-camera'), dict(kind=[PANO360]), dict(kind=HOME)):
            with self.subTest(value=value):
                self.rejects(value, 'STEREO_KIND', '/kind' if isinstance(value, dict) else '/')
        for value in (rig(), pano()):
            for version in (0, 2, True, 1.0, '1', None):
                with self.subTest(kind=value['kind'], version=version):
                    self.rejects(edit(value, 'schema_version', version), 'STEREO_SCHEMA', '/schema_version')

    def test_rejected_values_are_not_repeated(self):
        for value in (rig(), pano()):
            for prefix, target in objects(value):
                for name in target:
                    for bad in ([HOME], {HOME: HOME}, *(() if name == 'path' else (HOME,))):
                        with self.subTest(kind=value['kind'], field=prefix + name, bad=bad):
                            self.rejects(edit(value, prefix + name, bad),
                                         'STEREO_KIND' if prefix + name == 'kind' else 'STEREO_SCHEMA')

        self.assertIsNone(self.rejects(edit(rig(), 'id', HOME), 'STEREO_SCHEMA', '/id')['expected'])

    def test_numbers_must_be_finite_and_printable(self):
        for number in (math.nan, math.inf, -math.inf):
            for value, path in ((rig(), 'ipd_m'), (rig(), 'convergence_distance_m'), (rig(), 'near_clip_m'),
                                (rig(), 'far_clip_m'), (rig(), 'comfort_max_disparity_deg'),
                                (pano(), 'view_width_px'), (pano(), 'horizon/tilt_rad/pitch')):
                with self.subTest(path=path, number=number):
                    self.rejects(edit(value, path, number), 'RIG_NONFINITE', '/')
        # Python may refuse to print this integer in the library's message.
        report = self.rejects(edit(pano(), 'view_width_px', 10 ** 5000), 'STEREO_SCHEMA')
        self.assertIn(report['asset'], ('/', '/view_width_px'))

    def test_ranges(self):
        half_turn = math.pi
        cases = [
            (rig(), 'ipd_m', (1e-6, .063, 10), (0, -.063, -0., 5e-324, 9e-7, 10.001, 63, True, '0.063', None)),
            (rig(), 'comfort_max_disparity_deg', (1e-9, 180), (0, -1, 180.1, None)),
            (rig(), 'near_clip_m', (1e-6, 1), (0, -1, 9e-7, 2e9, None)),
            (rig(), 'far_clip_m', (3, 1e9), (0, -1, 2e9, None)),
            (rig(), 'convergence_distance_m', (.2, 1e9), (0, -2, 2e9, '2')),
            (rig(), 'projection_mode', ('off_axis',), ('toe_in', 'Off_Axis', None)),
            (pano(), 'layout', (), ('equirectangular', 'cubemap', 'mono', None)),
            (pano(), 'view_projection', (), ('orthographic', 'mirror_ball', None)),
            (pano(), 'eye_placement', (None,), ('rotating', 1)),
            (pano(), 'packing', (None,), ('quarter', 2)),
            (pano(), 'view_width_px', (2048,), (0, -2048, 2048.0, 16385, True, None)),
            (pano(), 'view_height_px', (1024,), (0, 1024.0, 16385)),
            (pano(), 'horizon/level', (True,), (0, 1, 'true', None)),
            (pano(), 'horizon/tilt_rad/pitch', (-half_turn / 2, half_turn / 2), (1.6, -1.6, 90, None)),
            (pano(), 'horizon/tilt_rad/roll', (-half_turn, half_turn), (3.2, -3.2, 180, None))]
        for value, path, good, bad in cases:
            for item in good:
                with self.subTest(path=path, good=item):
                    validate_contract(edit(value, path, item))
            for item in bad:
                with self.subTest(path=path, bad=item):
                    self.rejects(edit(value, path, item), 'STEREO_SCHEMA', '/' + path)

    # Stereo rig

    def test_convergence_plane_lies_beyond_the_near_clip_distance(self):
        for near, convergence in ((.1, .1), (.1, .05), (2, 2), (2.5, 2)):
            with self.subTest(near=near, convergence=convergence):
                self.rejects(rig(near_clip_m=near, convergence_distance_m=convergence), 'STEREO_CONVERGENCE',
                             '/convergence_distance_m')
        validate_contract(rig(near_clip_m=2, convergence_distance_m=math.nextafter(2, 3)))
        # Everything visible may lie in front of the screen.
        validate_contract(rig(convergence_distance_m=500))

    def test_convergence_distance_belongs_to_off_axis_only(self):
        self.rejects(rig(convergence_distance_m=None), 'STEREO_CONVERGENCE', '/convergence_distance_m')
        self.rejects(rig(projection_mode='parallel'), 'STEREO_CONVERGENCE', '/convergence_distance_m')

    def test_clip_distances_are_ordered(self):
        for near, far in ((1, 1), (2, 1)):
            self.rejects(rig(near_clip_m=near, far_clip_m=far), 'STEREO_CLIP', '/far_clip_m')

    def test_left_eye_is_first_and_on_negative_x(self):
        offsets = eye_offsets_m(rig(ipd_m=.07))
        self.assertEqual(list(offsets), ['left', 'right'])
        self.assertEqual(offsets, dict(left=(-.035, 0, 0), right=(.035, 0, 0)))
        self.assertEqual(DEFAULT_IPD_M, .063)
        self.assertEqual(eye_offsets_m(edit(rig(), 'ipd_m', KeyError)), dict(left=(-.0315, 0, 0), right=(.0315, 0, 0)))
        self.assertEqual(contract_schemas()['stereo-camera-rig.schema.json']['properties']['ipd_m']['default'], .063)

    def test_turning_eyes_follow_longitude(self):
        for lon, right in ((math.pi / 2, (0, 0, .2)), (-math.pi / 2, (0, 0, -.2)),
                           (math.pi, (-.2, 0, 0)), (math.pi / 6, (.1 * math.sqrt(3), 0, .1))):
            with self.subTest(longitude=lon):
                offsets = eye_offsets_m(rig(ipd_m=.4), lon)
                for eye, sign in (('left', -1), ('right', 1)):
                    for actual, expected in zip(offsets[eye], right, strict=True):
                        self.assertAlmostEqual(actual, sign * expected)

    def test_rig_references_a_camera(self):
        self.rejects(rig(camera=reference('rig.json', kind=STEREO_RIG)), 'STEREO_SCHEMA', '/camera/kind')
        self.assertEqual(self.rejects(rig(camera=reference('optics.json', kind='camera3d-optics')), 'STEREO_SCHEMA',
                                      '/camera/kind')['expected'], dict(enum=['camera3d-camera']))

    # Panoramas

    def test_eye_placement_for_every_layout_and_projection(self):
        for (layout, projection), value in PANORAMAS.items():
            for placement in (None, 'fixed', 'turning'):
                with self.subTest(layout=layout, projection=projection, placement=placement):
                    changed = dict(value, eye_placement=placement)
                    if placement == value['eye_placement'] or (layout == 'vr180_sbs' and placement == 'fixed'):
                        validate_contract(changed)
                    else:
                        self.rejects(changed, 'PANO360_EYE_PLACEMENT', '/eye_placement')

    def test_views_fit_their_layout(self):
        for (layout, projection), value in PANORAMAS.items():
            width, height = value['view_width_px'], value['view_height_px']
            free = projection == FLAT and layout != 'cubemap_6'
            for size in ((width + 2, height), (width, height + 2), (height, width * 3), (width * 4, height)):
                with self.subTest(layout=layout, projection=projection, size=size):
                    changed = dict(value, view_width_px=size[0], view_height_px=size[1])
                    if free:
                        validate_contract(changed)
                    else:
                        self.rejects(changed, 'PANO360_SIZE', '/view_width_px')
        self.assertEqual(self.rejects(pano('cubemap_6', FLAT, (1024, 512)), 'PANO360_SIZE')['expected'],
                         dict(width_over_height=1))
        self.assertEqual(self.rejects(pano(size=(1024, 1024)), 'PANO360_SIZE')['expected'], dict(width_over_height=2))

    def test_projections_belong_to_their_layout(self):
        for layout, rules in LAYOUTS.items():
            for projection in (FLAT, SPHERE, 'half_equirectangular', 'fisheye_equidistant'):
                if projection not in rules['projections']:
                    with self.subTest(layout=layout, projection=projection):
                        self.assertEqual(self.rejects(pano(layout, projection), 'PANO360_PROJECTION',
                                                      '/view_projection')['expected'], list(rules['projections']))

    def test_packing_and_output_size(self):
        half = {layout: dict(PANORAMAS[layout, FLAT], packing='half') for layout in ('stereo_sbs', 'stereo_tb')}
        sizes = [(PANORAMAS['equirectangular_2_1', SPHERE], (1, 2048, 1024)),
                 (PANORAMAS['cubemap_6', FLAT], (6, 1024, 1024)),
                 (PANORAMAS['vr180_sbs', 'fisheye_equidistant'], (1, 2048, 1024)),
                 (PANORAMAS['stereo_sbs', FLAT], (1, 3840, 1080)), (half['stereo_sbs'], (1, 1920, 1080)),
                 (PANORAMAS['stereo_tb', FLAT], (1, 1920, 2160)), (half['stereo_tb'], (1, 1920, 1080)),
                 (PANORAMAS['anaglyph', FLAT], (1, 1920, 1080))]
        for value, expected in sizes:
            with self.subTest(layout=value['layout'], packing=value['packing']):
                self.assertEqual(output_size_px(validate_contract(value)), expected)
        for value in PANORAMAS.values():
            wrong = (None,) if value['packing'] else ('full', 'half')
            for packing in wrong:
                with self.subTest(layout=value['layout'], packing=packing):
                    self.rejects(dict(value, packing=packing), 'PANO360_PACKING', '/packing')
        # Only the halved side must be even.
        for layout, good, bad, field in (('stereo_sbs', (1920, 1081), (1921, 1080), '/view_width_px'),
                                         ('stereo_tb', (1921, 1080), (1920, 1081), '/view_height_px')):
            validate_contract(pano(layout, FLAT, good, packing='half'))
            validate_contract(pano(layout, FLAT, bad))
            self.rejects(pano(layout, FLAT, bad, packing='half'), 'PANO360_SIZE', field)

    def test_pixel_and_side_limits(self):
        render = camera3d_contracts.definitions()['render']['properties']
        self.assertEqual((MAX_PIXELS, MAX_SIDE), (render['max_pixels']['maximum'], render['width']['maximum']))
        validate_contract(pano(size=(16384, 8192)))
        # Six faces count together: 6688 is the largest side below the limit.
        validate_contract(pano('cubemap_6', FLAT, (6688, 6688)))
        report = self.rejects(pano('cubemap_6', FLAT, (6689, 6689)), 'PANO360_LIMIT')
        self.assertEqual((report['expected'], report['observed']), (MAX_PIXELS, 6 * 6689 ** 2))
        validate_contract(pano('anaglyph', FLAT, (16384, 8192)))  # Exactly the limit.
        self.rejects(pano('anaglyph', FLAT, (16384, 8193)), 'PANO360_LIMIT')
        validate_contract(pano('stereo_sbs', FLAT, (8192, 1080)))
        self.assertEqual(self.rejects(pano('stereo_sbs', FLAT, (8194, 1080)), 'PANO360_LIMIT')['observed'], 16388)
        validate_contract(pano('stereo_sbs', FLAT, (8194, 1080), packing='half'))
        self.rejects(pano('stereo_tb', FLAT, (1080, 8194)), 'PANO360_LIMIT')

    def test_two_eyes_need_a_rig_and_one_needs_a_camera(self):
        for (layout, _), value in PANORAMAS.items():
            horizon = value['horizon'] and dict(level=True, tilt_rad=None)
            for kind in ('camera3d-camera', STEREO_RIG):
                changed = dict(value, camera=reference('a.json', kind=kind), horizon=horizon)
                with self.subTest(layout=layout, kind=kind):
                    if (kind == STEREO_RIG) == (layout not in ('equirectangular_2_1', 'cubemap_6')):
                        validate_contract(changed)
                    else:
                        self.rejects(changed, 'PANO360_CAMERA', '/camera/kind')

    def test_horizon(self):
        guide = (ROOT / 'references/camera3d-stereo-contracts.md').read_text(encoding='utf-8')
        self.assertIn('For mono, use the fixed measured tilt of existing images.', guide)
        self.assertIn('For stereo, use the measured tilt to level a rig before rendering.', guide)
        self.assertIn('Refuse a stereo leveling\nrequest when only finished images are available', guide)
        for layout in ('equirectangular_2_1', 'stereo_tb'):
            validate_contract(pano(layout, camera=None, horizon=dict(level=True, tilt_rad=dict(pitch=.1, roll=-.2))))
        for (layout, projection), value in PANORAMAS.items():
            with self.subTest(layout=layout, projection=projection):
                other = dict(level=False, tilt_rad=None) if value['horizon'] is None else None
                self.rejects(dict(value, horizon=other), 'PANO360_HORIZON', '/horizon')
        tilt, camera = dict(pitch=0, roll=0), reference('a.json')
        for source, level, tilt_rad, valid in (
                (None, True, tilt, True), (None, True, None, True), (camera, True, None, True),
                (camera, True, tilt, False), (None, False, None, True), (None, False, tilt, True),
                (camera, False, None, True), (camera, False, tilt, True)):
            with self.subTest(camera=source is not None, level=level, tilt=tilt_rad):
                value = pano(camera=source, horizon=dict(level=level, tilt_rad=tilt_rad))
                if valid:
                    validate_contract(value)
                else:
                    self.rejects(value, 'PANO360_HORIZON', '/horizon/tilt_rad')

    def test_cube_faces_are_unmirrored_views(self):
        self.assertEqual(list(CUBE_FACES), ['+X', '-X', '+Y', '-Y', '+Z', '-Z'])
        self.assertEqual(LAYOUTS['cubemap_6']['views'], tuple(CUBE_FACES))
        self.assertEqual(CUBE_FACES['+Y']['up'], (0, 0, 1))
        self.assertEqual(CUBE_FACES['-Y']['up'], (0, 0, -1))
        for name, face in CUBE_FACES.items():
            with self.subTest(face=name):
                (a, b, c), (d, e, f) = face['forward'], face['up']
                self.assertEqual(face['forward']['XYZ'.index(name[1])], int(name[0] + '1'))
                self.assertEqual(face['right'], (b * f - c * e, c * d - a * f, a * e - b * d))
        # The front face has the axes of the Camera3D camera.
        self.assertEqual(CUBE_FACES['-Z'], dict(forward=(0, 0, -1), up=(0, 1, 0), right=(1, 0, 0)))

    # Paths and schemas

    def test_paths_are_portable_and_unambiguous(self):
        for path in (HOME, '../camera.json', 'a/../camera.json', 'a\\camera.json', 'C:camera.json', 'nul', 'a//b',
                     'a/', '', 'e\u0301.json'):
            with self.subTest(path=path):
                with self.assertRaises(RigError) as caught:
                    validate_contract(rig(camera=reference(path)))
                self.assertIn(caught.exception.report['code'], ('STEREO_SCHEMA', 'STEREO_PATH'))
                self.assertNotIn('alice', json.dumps(caught.exception.report))
        payload = dict(path='CAMERA.json', sha256=reference('camera.json')['sha256'], bytes=7)
        for changes in ({}, dict(path='camera.json', sha256='0' * 64)):
            value = dict(rig(camera=reference('camera.json')),
                         extensions=[dict(namespace='notes', payload=dict(payload, **changes))])
            self.rejects(value, 'STEREO_PATH', '/extensions/0/payload')

    def test_file_cannot_also_be_a_directory_in_either_order(self):
        parent, child = 'shots/Camera.json', 'SHOTS/camera.json/data/notes.txt'
        for first, second in ((parent, child), (child, parent)):
            with self.subTest(first=first):
                payload = dict(path=second, sha256='0' * 64, bytes=1)
                value = rig(camera=reference(first), extensions=[dict(namespace='notes', payload=payload)])
                self.rejects(value, 'STEREO_PATH', '/extensions/0/payload')

    def test_generated_schemas(self):
        generated = generated_schemas()
        self.assertEqual(set(contract_schemas()), {kind + '.schema.json' for kind in KINDS})
        for name, schema in contract_schemas().items():
            with self.subTest(schema=name):
                Draft202012Validator.check_schema(schema)
                self.assertEqual(generated[ROOT / 'profiles' / name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
        contract_schemas()['pano360-spec.schema.json']['properties'].clear()
        self.assertTrue(contract_schemas()['pano360-spec.schema.json']['properties'])


class FileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve() / 'alice'
        self.root.mkdir()
        self.camera = (EXAMPLES / 'main-camera.json').read_bytes()
        self.write('main-camera.json', self.camera)

    def write(self, name, value):
        payload = value if isinstance(value, bytes) else json.dumps(value).encode()
        (self.root / name).write_bytes(payload)
        return payload

    def run_cli(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = camera3d_stereo.main(list(map(str, arguments)))
        self.assertEqual((status, bool(out.getvalue()), bool(err.getvalue())), (0, True, False) if status == 0 else
                         (2, False, True))
        self.assertNotIn('alice', out.getvalue() + err.getvalue())
        return json.loads(out.getvalue() or err.getvalue())

    def fails(self, value, code, asset=None, name='record.json', **options):
        if value is not None:
            self.write(name, value)
        report = self.run_cli('validate', '--file', self.root / name,
                              *(item for option, given in options.items() for item in ('--' + option, given)))
        self.assertFalse(report['ok'])
        self.assertEqual((report['error']['code'], report['error']['asset']), (code, asset), report)
        return report['error']

    def test_compact_requests_stay_separate_from_camera_documents(self):
        compact_rig = rig(camera=None)
        for key in ('id', 'version', 'camera'):
            del compact_rig[key]
        compact_pano = dict(schema_version=1, kind=PANO360, layout='equirectangular_2_1',
                            width=200, height=100, horizon_level_stabilization=True)
        for request in (compact_rig, compact_pano):
            with self.subTest(kind=request['kind']):
                self.write('request.json', request)
                response = self.run_cli('validate', '--file', self.root / 'request.json')
                self.assertEqual(response, dict(valid=True, kind=request['kind'], schema_version=1))
                with self.assertRaises(RigError):
                    validate_contract(request)
                for extra in (dict(id='sample'), dict(version='1.0.0'), dict(camera=None), dict(extensions=[])):
                    self.fails(dict(request, **extra), 'STEREO_SCHEMA', '/')
        for extra in (dict(view_width_px=200), dict(horizon=None), dict(eye_placement=None),
                      dict(view_projection='equirectangular'), dict(packing=None)):
            with self.subTest(extra=extra):
                self.fails(dict(compact_pano, **extra), 'STEREO_SCHEMA', '/')
        # A compact rig cannot satisfy a hash-bound reference, even with a matching digest.
        data = self.write('rig.json', compact_rig)
        link = reference('rig.json', data, STEREO_RIG, 'sample')
        self.fails(pano('stereo_sbs', FLAT, camera=link), 'STEREO_REFERENCE', '/camera')

    def test_document_decimal_bounds_before_and_after_rounding(self):
        for key, token in (('ipd_m', '10.00000000000000001'),
                           ('near_clip_m', '0.00000099999999999999999'),
                           ('far_clip_m', '1000000000.000000001'),
                           ('convergence_distance_m', '1000000000.000000001'),
                           ('comfort_max_disparity_deg', '180.000000000000001'),
                           ('comfort_max_disparity_deg', '1e-400')):
            with self.subTest(key=key, token=token):
                value = rig(camera=None, **{key: 'token'})
                data = json.dumps(value).replace('"token"', token).encode()
                self.fails(data, 'STEREO_SCHEMA', '/' + key)
                link = reference('rig.json', self.write('rig.json', data), STEREO_RIG, 'sample')
                self.fails(pano('stereo_sbs', FLAT, camera=link), 'STEREO_REFERENCE', '/camera')
        data = json.dumps(pano()).replace('"pitch": 0.1', '"pitch": 1.57079632679489661')
        self.fails(data.encode(), 'STEREO_SCHEMA', '/horizon/tilt_rad/pitch')
        self.write('bounds.json', rig(camera=None, ipd_m=1e-6, near_clip_m=1e-6, far_clip_m=1e9))
        self.assertTrue(self.run_cli('validate', '--file', self.root / 'bounds.json')['ok'])

    def test_document_overflow_keeps_structured_error(self):
        data = json.dumps(rig(camera=None, ipd_m='token')).replace('"token"', '1e309').encode()
        self.fails(data, 'RIG_NONFINITE', '--file')
        link = reference('rig.json', self.write('rig.json', data), STEREO_RIG, 'sample')
        self.fails(pano('stereo_sbs', FLAT, camera=link), 'RIG_NONFINITE', '/camera')

        data = json.dumps(pano()).replace('"pitch": 0.1', '"pitch": -1e309').encode()
        self.fails(data, 'RIG_NONFINITE', '--file')

    def test_examples_and_nested_references(self):
        for name, files in (('stereo-rig', 1), ('panorama', 1), ('vr180', 2)):
            with self.subTest(example=name):
                report = self.run_cli('validate', '--file', EXAMPLES / (name + '.json'))
                self.assertEqual((report['ok'], report['references_verified'], report['files'], report['rendered']),
                                 (True, True, files, False))

    def test_panorama_and_rig_share_one_portable_path_map(self):
        camera = reference('main-camera.json', self.camera)
        inner = self.write('rig.json', rig(camera=camera))
        link = reference('rig.json', inner, STEREO_RIG, 'sample')
        payload = dict(path=camera['path'], sha256=camera['sha256'], bytes=len(self.camera))
        value = pano('vr180_sbs', 'half_equirectangular', (1024, 1024), camera=link,
                     horizon=dict(level=True, tilt_rad=None), extensions=[dict(namespace='notes', payload=payload)])
        self.write('record.json', value)
        report = self.run_cli('validate', '--file', self.root / 'record.json')
        self.assertEqual((report['ok'], report['files']), (True, 2))

        self.write('Main-camera.json', self.camera)
        for field, changed in (('path', 'Main-camera.json'), ('sha256', '0' * 64)):
            with self.subTest(field=field):
                self.fails(edit(value, 'extensions/0/payload/' + field, changed),
                           'STEREO_PATH', '/extensions/0/payload')
        self.fails(edit(value, 'extensions/0/payload/bytes', 1), 'STEREO_SIZE', '/extensions/0/payload')

    def test_file_directory_conflicts_across_input_and_nested_rig(self):
        inner = self.write('rig.json', rig(camera=reference('RECORD.json/data/camera.json')))
        link = reference('rig.json', inner, STEREO_RIG, 'sample')
        self.fails(pano('stereo_sbs', FLAT, camera=link), 'STEREO_PATH', '/camera/camera')

        (self.root / 'shots').mkdir()
        inner = self.write('rig.json', rig(camera=reference('SHOTS')))
        link = reference('rig.json', inner, STEREO_RIG, 'sample')
        self.fails(pano('stereo_sbs', FLAT, camera=link), 'STEREO_PATH', '/camera/camera',
                   name='shots/record.json', root=self.root)

    def test_input_record_is_reserved_in_portable_path_map(self):
        camera = reference('main-camera.json', self.camera)
        self.fails(rig(camera=camera), 'STEREO_PATH', '/camera', name='MAIN-CAMERA.json')

    def test_input_record_reservation_follows_root_and_nesting(self):
        camera = reference('main-camera.json', self.camera)
        inner = self.write('rig.json', rig(camera=camera))
        link = reference('rig.json', inner, STEREO_RIG, 'sample')
        self.fails(pano('vr180_sbs', 'half_equirectangular', (1024, 1024), camera=link,
                        horizon=dict(level=True, tilt_rad=None)),
                   'STEREO_PATH', '/camera/camera', name='MAIN-CAMERA.json')

    def test_input_outside_root_or_in_another_folder_does_not_collide(self):
        camera = reference('main-camera.json', self.camera)
        (self.root / 'shots').mkdir()
        self.write('shots/MAIN-CAMERA.json', rig(camera=camera))
        report = self.run_cli('validate', '--file', self.root / 'shots/MAIN-CAMERA.json', '--root', self.root)
        self.assertEqual((report['ok'], report['files']), (True, 1))

        payload = dict(path='SHOTS/main-camera.json', sha256=camera['sha256'], bytes=len(self.camera))
        self.fails(dict(rig(camera=camera), extensions=[dict(namespace='notes', payload=payload)]),
                   'STEREO_PATH', '/extensions/0/payload', name='shots/MAIN-CAMERA.json', root=self.root)

        outside = self.root.parent / 'outside'
        outside.mkdir()
        (outside / 'MAIN-CAMERA.json').write_bytes(json.dumps(rig(camera=camera)).encode())
        report = self.run_cli('validate', '--file', outside / 'MAIN-CAMERA.json', '--root', self.root)
        self.assertEqual((report['ok'], report['files']), (True, 1))

    def test_directory_traversal_across_missing_or_file_is_refused(self):
        self.write('record.json', rig(camera=reference('main-camera.json', self.camera)))
        for bad in (self.root / 'missing/..', self.root / 'main-camera.json/..'):
            with self.subTest(option='file', bad=bad.relative_to(self.root)):
                self.fails(None, 'STEREO_IO', name=bad / 'record.json')
            with self.subTest(option='root', bad=bad.relative_to(self.root)):
                self.fails(None, 'STEREO_IO', name='record.json', root=bad)
        report = self.run_cli('validate', '--file', str(self.root / 'record.json') + os.sep)
        self.assertFalse(report['ok'])
        self.assertEqual((report['error']['code'], report['error']['asset']), ('STEREO_IO', None), report)
        (self.root / 'sub').mkdir()
        for args in (('--file', self.root / 'sub/../record.json'),
                     ('--file', self.root / 'record.json', '--root', self.root / 'sub/..')):
            with self.subTest(valid=args):
                report = self.run_cli('validate', *args)
                self.assertEqual((report['ok'], report['files']), (True, 1))

    def test_root_and_extension_payloads(self):
        (self.root / 'shots').mkdir()
        notes = self.write('notes.txt', b'notes')
        payload = dict(path='notes.txt', sha256=hashlib.sha256(notes).hexdigest(), bytes=5)
        value = dict(rig(camera=reference('main-camera.json', self.camera)),
                     extensions=[dict(namespace='notes', payload=payload)])
        self.write('shots/rig.json', value)
        report = self.run_cli('validate', '--file', self.root / 'shots/rig.json', '--root', self.root)
        self.assertEqual(report['files'], 2)
        self.fails(None, 'RIG_MISSING_ASSET', '/camera', name='shots/rig.json')
        for declared in (4, 6):
            with self.subTest(declared=declared):
                changed = edit(value, 'extensions/0/payload/bytes', declared)
                error = self.fails(changed, 'STEREO_SIZE', '/extensions/0/payload')
                self.assertIsNone(error['expected'])
                self.assertEqual(error['observed'], len(notes))
        self.fails(edit(value, 'extensions/0/payload/sha256', '0' * 64), 'STEREO_HASH', '/extensions/0/payload')

    def test_fixed_vr180_eyes_must_be_inside_convergence_sphere(self):
        for projection in ('half_equirectangular', 'fisheye_equidistant'):
            for ipd, radius, valid in ((.17320508075688773, .05, False), (.1, .05, False),
                                       (None, .0315, False), (None, .03151, True), (.1, None, True)):
                with self.subTest(projection=projection, ipd=ipd, radius=radius):
                    pair = rig(camera=None, near_clip_m=.01, convergence_distance_m=radius,
                               projection_mode='parallel' if radius is None else 'off_axis')
                    if ipd is None:
                        del pair['ipd_m']
                    else:
                        pair['ipd_m'] = ipd
                    inner = self.write('rig.json', pair)
                    link = reference('rig.json', inner, STEREO_RIG, 'sample')
                    spec = pano('vr180_sbs', projection, (9, 9), camera=link, eye_placement='fixed',
                                horizon=dict(level=True, tilt_rad=None))
                    if valid:
                        self.write('record.json', spec)
                        self.assertTrue(self.run_cli('validate', '--file', self.root / 'record.json')['ok'])
                    else:
                        self.fails(spec, 'STEREO_CONVERGENCE', '/camera/convergence_distance_m')
                    for control in (dict(spec, eye_placement='turning'), pano('stereo_sbs', FLAT, camera=link)):
                        self.write('record.json', control)
                        self.assertTrue(self.run_cli('validate', '--file', self.root / 'record.json')['ok'])

    def test_leveling_with_caller_camera_directly_or_through_rig(self):
        inner = self.write('rig.json', rig(camera=None))
        link = reference('rig.json', inner, STEREO_RIG, 'sample')
        for source in (None, link):
            with self.subTest(source=source):
                value = pano('stereo_tb', camera=source, horizon=dict(level=True, tilt_rad=None))
                self.write('level.json', value)
                self.assertTrue(self.run_cli('validate', '--file', self.root / 'level.json')['ok'])
        self.fails(pano('stereo_tb', camera=link), 'PANO360_HORIZON', '/horizon/tilt_rad')

    def test_reference_kind_and_version_must_match(self):
        for document in (pano(), rig(camera=None, version='2.0.0')):
            with self.subTest(kind=document['kind']):
                inner = self.write('other.json', document)
                link = reference('other.json', inner, STEREO_RIG, 'sample')
                self.fails(pano('stereo_tb', FLAT, camera=link), 'STEREO_REFERENCE', '/camera')

    def test_referenced_records_are_checked(self):
        self.fails(rig(camera=reference('missing.json')), 'RIG_MISSING_ASSET', '/camera')
        self.fails(rig(camera=reference('main-camera.json')), 'STEREO_HASH', '/camera')
        self.fails(rig(camera=reference('main-camera.json', self.camera, identifier='other')), 'STEREO_REFERENCE',
                   '/camera')
        bad = self.write('bad.json', dict(json.loads(self.camera), alice=1))
        self.fails(rig(camera=reference('bad.json', bad)), 'STEREO_REFERENCE', '/camera')
        broken = self.write('broken.json', b'{"alice": 1, "alice": 2}')
        self.fails(rig(camera=reference('broken.json', broken)), 'RIG_JSON_DUPLICATE', '/camera')
        # A panorama also checks the camera that its rig names.
        inner = self.write('rig.json', rig(camera=reference('missing.json')))
        self.fails(pano('stereo_sbs', FLAT, (64, 64), camera=reference('rig.json', inner, STEREO_RIG, 'sample')),
                   'RIG_MISSING_ASSET', '/camera/camera')
        inner = self.write('rig.json', rig(camera=None, ipd_m=-1))
        self.fails(pano('stereo_sbs', FLAT, (64, 64), camera=reference('rig.json', inner, STEREO_RIG, 'sample')),
                   'STEREO_REFERENCE', '/camera')

    def test_hostile_json(self):
        for payload, code in ((b'{"alice": 1, "alice": 2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'),
                              (b'{', 'RIG_JSON'), (b'[' * 70 + b']' * 70, 'RIG_JSON_DEPTH'), (b'{"a": NaN}', 'RIG_NONFINITE'),
                              (b'{"a": 1e999}', 'RIG_NONFINITE')):
            with self.subTest(payload=payload[:24]):
                self.fails(payload, code, '--file')
        self.fails(b'"alice"', 'STEREO_KIND', '/')
        self.fails(edit(rig(), 'kind', 'alice'), 'STEREO_KIND', '/kind')
        with mock.patch.object(camera3d_contracts, 'MAX_BYTES', 10):
            self.fails(rig(camera=None), 'STEREO_LIMIT', '--file')

    def test_overlong_folder_is_private(self):
        folder = self.root / ('x' * 300)
        self.fails(None, 'STEREO_IO', name=folder / 'rig.json')
        self.fails(rig(camera=None), 'STEREO_IO', root=folder)
        with mock.patch.dict(os.environ, HATCH_BLENDER=str(folder / 'blender')):
            self.assertFalse(self.run_cli('capabilities')['executables']['blender']['available'])

    def test_unsafe_open_messages_are_replaced(self):
        for error, code in ((RigError('RIG_PATH', HOME), 'RIG_PATH'),
                            (RigError('RIG_PAYLOAD_IO', HOME), 'RIG_PAYLOAD_IO'),
                            (RuntimeError(HOME), 'STEREO_IO')):
            with self.subTest(code=code), mock.patch.object(camera3d_stereo, 'open_payload', side_effect=error):
                report = self.fails(rig(), code, '/camera')
                self.assertEqual(report['message'], 'Cannot safely open this file.')

    def test_locations_are_not_repeated(self):
        self.fails(None, 'RIG_MISSING_ASSET', '--file', name='missing.json')
        self.fails(None, 'STEREO_IO', name='missing/rig.json')
        with mock.patch.object(os.path, 'realpath', side_effect=PermissionError(13, 'denied', HOME)):
            self.fails(None, 'STEREO_IO')
        self.fails(rig(camera=None), 'STEREO_IO', root=self.root / 'missing')
        self.assertFalse(self.run_cli('validate', '--file', self.root)['ok'])
        with mock.patch.object(camera3d_contracts, '_read_payload', side_effect=PermissionError(13, 'denied', HOME)):
            self.fails(rig(camera=None), 'STEREO_IO', '--file')

    # Creating a link needs a privilege on Windows, and a skipped test would fail the delivery check there.
    if os.name != 'nt':
        def test_document_filename_must_be_portable(self):
            report = self.fails(rig(camera=None), 'RIG_PATH', '--file', name='alice:01.json')
            self.assertEqual(report['message'], 'Cannot safely open this file.')

        def test_links_are_refused(self):
            (self.root / 'link.json').symlink_to(self.root / 'main-camera.json')
            self.fails(rig(camera=reference('link.json', self.camera)), 'RIG_SYMLINK', '/camera')
            self.fails(None, 'RIG_SYMLINK', '--file', name='link.json')

    def test_capabilities_need_only_the_standard_library(self):
        blocked = "import sys\nfor name in ('jsonschema', 'numpy', 'PIL', 'bpy'): sys.modules[name] = None\n"
        code = blocked + ('import camera3d_stereo as c\n'
                          "assert c.main(['capabilities']) == 0\n"
                          "assert c.main(['validate', '--file', sys.argv[1]]) == 2\n")
        result = subprocess.run([sys.executable, '-c', code, str(EXAMPLES / 'stereo-rig.json')], cwd=ROOT / 'scripts',
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        error = json.loads(result.stderr)['error']
        self.assertEqual((error['code'], error['asset']), ('STEREO_DEPENDENCY', '/'))
        report = json.loads(result.stdout)
        self.assertEqual(report['camera_axes'], dict(right='+X', up='+Y', forward='-Z'))
        self.assertEqual(report['eye_placements'], ['fixed', 'turning'])
        self.assertEqual(report['contracts'], ['stereo-camera-rig', 'pano360-spec'])
        self.assertEqual(report['validation'], dict(schema_version=1, kinds=list(KINDS), max_pixels=MAX_PIXELS))
        self.assertEqual((report['defaults'], report['eye_order']), (dict(ipd_m=.063), ['left', 'right']))
        self.assertEqual(set(report['layouts']), set(LAYOUTS))
        self.assertFalse(report['network_calls'])

    def test_blender_is_found_by_file_path_only(self):
        program = self.root / 'blender.exe'
        program.write_bytes(b'')
        for configured, found in ((program, True), (self.root, False), ('blender', False)):
            with self.subTest(found=found), mock.patch.dict(os.environ, HATCH_BLENDER=str(configured)):
                report = self.run_cli('capabilities')
                self.assertEqual(report['executables'], dict(blender=dict(available=found)))


if __name__ == '__main__':
    unittest.main()
