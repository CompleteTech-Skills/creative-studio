"""Check the Spine-compatible export against the decomposition and the production renderer."""
import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import struct
import sys
import tempfile
import unittest
from unittest import mock
import warnings
import zlib

from jsonschema import Draft202012Validator
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from asset_contracts import MAX_SOURCE_PIXELS
from character_decomposition import create_decomposition, load_decomposition
from decomposition_assisted import ingest_reconstruction, request_reconstruction
from decomposition_fixtures import FIXTURE_ORIGIN, make_fixture
import decomposition_package
from decomposition_package import export_decomposition
import export_spine_json
import production_contracts
from production_contracts import file_sha, load_project
from production_fixture import fixture_provenance, track, write_json
from production_render import _character_layers, transform_point
from rig_errors import RigError, directory_capability
import spine_contracts

IDENTITY = (1, 0, 0, 1, 0, 0)
CHARACTER = 'robot@1.0.0'


def tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in Path(root).rglob('*') if p.is_file()}


def encoded(image, form='PNG', **options):
    stream = io.BytesIO()
    image.save(stream, format=form, **options)
    return stream.getvalue()


def chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))


def second_header(payload, width, height):
    return payload[:33] + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 6, 0, 0, 0)) + payload[33:]


def keys(interpolation, *pairs):
    return {'interpolation': interpolation, 'keys': [{'frame': frame, 'value': value} for frame, value in pairs]}


def clip(name, frames, mode, completion, tracks, root=None, version='1.0.0', **extra):
    root = root or track([0, 0])
    end = root['keys'][-1]['value']
    pose = [{'frame': 0, 'pose': 'standing'}]
    return {'schema_version': 1, 'kind': 'clip', 'id': name, 'version': version, 'character': CHARACTER,
            'viewpoint': 'front', 'facing': 'front', 'start_pose': 'standing', 'end_pose': 'standing',
            'duration_frames': frames, 'mode': mode, 'completion': completion, 'root': {'offset': root}, 'tracks': tracks,
            'contacts': [], 'events': [], 'entry_points': pose,
            'exit_points': [{'frame': frames - 1, 'pose': 'standing'}],
            'interpolation': {'max_frames': 6, 'max_offset_per_frame': 256, 'max_rotation_per_frame': 180},
            'interruptions': {'policy': 'any', 'frames': [], 'cancel_pose': 'standing', 'max_transition_frames': 6},
            'displacement': end, 'requirements': {}, 'full_frames': [], **extra}


def clips():
    """One clip per playback rule, with keys on, before and after the last evaluated frame."""
    return [
        clip('idle', 12, 'loop', 'loop', {
            'body': {'head': {'rotation': keys('linear', (0, 0), (5, 14.5), (12, 0)),
                              'offset': keys('linear', (0, [0, 0]), (3, [1.5, -2]), (9, [0, 0]))},
                     'torso': {'rotation': keys('linear', (0, -3), (12, 4))}},
            'face': {'eyes': {'visible': keys('step', (0, True), (8, False), (9, True))}},
            'mouth': {'mouth': {'drawing': keys('step', (0, 'default'), (4, 'open'), (8, 'default'))}}},
            events=[{'frame': 6, 'id': 'step', 'type': 'marker'},
                    {'frame': 2, 'id': 'grab', 'type': 'attach', 'component': 'head', 'anchor': 'top', 'target': 'cup'}],
            contacts=[{'start_frame': 0, 'end_frame': 4, 'component': 'head', 'anchor': 'top', 'kind': 'hand', 'target': 'cup'}]),
        clip('walk', 8, 'loop', 'loop', {'body': {
            'anatomical-left-leg': {'rotation': keys('step', (0, 25), (4, -25))},
            'anatomical-right-leg': {'rotation': keys('linear', (0, 0), (4, 0))}}},
            root=keys('linear', (0, [0, 0]), (4, [6, -3]), (8, [16, 0]))),
        clip('leave', 10, 'once', 'exit', {'body': {
            'head': {'rotation': keys('linear', (0, 0), (10, 30)), 'visible': keys('step', (0, True), (3, False), (6, True))}}},
            root=keys('linear', (0, [0, 0]), (10, [-20, 5]))),
        clip('nod', 6, 'once', 'return-to-start', {
            'body': {'head': {'rotation': keys('linear', (0, 2), (6, 20)), 'offset': keys('step', (0, [0, 0]), (2, [0, 3]))}},
            'mouth': {'mouth': {'drawing': keys('step', (0, 'default'), (3, 'open'))}}}),
        clip('freeze', 5, 'hold', 'hold', {'body': {'torso': {'offset': track([2, 1]), 'rotation': track(9)}}}),
        clip('vanish', 3, 'hold', 'exit', {}),
        clip('stay', 7, 'once', 'hold', {'body': {'head': {'rotation': keys('linear', (0, 0), (2, -8), (7, 40))}}}),
    ]


def build_project(root, run, records=None, change=None, scale=1.5, *, fixture=True, resampling='nearest'):
    """A production character cut from the decomposition: same parts, parents, pivots and order."""
    manifest = load_decomposition(run)
    parts = {item['id']: item for item in manifest['components']}
    (root / 'art').mkdir(parents=True)
    provenance = fixture_provenance() if fixture else {'kind': 'import', 'origin': 'Exporter test input', 'fixture': False}

    def picture(name, image):
        path = root / 'art' / (name + '.png')
        image.save(path)
        return {'path': 'art/' + path.name, 'sha256': file_sha(path), 'size': list(image.size),
                'provenance': provenance}

    def local(name, point):
        margin = 3 if name == 'eyes' else 0
        return [point[i] - parts[name]['bbox'][i] + margin for i in (0, 1)]

    components = []
    for name, item in parts.items():
        with Image.open(run / item['asset']['path']) as opened:
            image = opened.convert('RGBA')
        if name == 'eyes':
            # A drawing may have empty margins that the decomposition's tight crop lacks.
            padded = Image.new('RGBA', (image.width + 6, image.height + 6))
            padded.paste(image, (3, 3))
            image = padded
        drawings = {'default': picture(name, image)}
        if drawings['default']['size'] == [item['bbox'][2] - item['bbox'][0], item['bbox'][3] - item['bbox'][1]]:
            # Reuse the exact extracted file where the picture is the same.
            (root / drawings['default']['path']).write_bytes((run / item['asset']['path']).read_bytes())
            drawings['default']['sha256'] = item['asset']['sha256']
        if name == 'mouth':
            drawings['open'] = picture('mouth-open', Image.new('RGBA', image.size, '#902030'))
        components.append({
            'id': name, 'role': 'other', 'parent': item['parent_id'], 'parent_anchor': None, 'pivot': local(name, item['pivot']),
            'offset': [4, -7] if item['parent_id'] is None else [0, 0], 'anchors': {'top': [1, 0]}, 'z': item['z_index'],
            'drawings': {key: {'viewpoint': 'front', 'costume': 'default', 'image': value, 'alpha': 'straight'}
                         for key, value in drawings.items()},
            'default_drawing': 'default', 'mask': None, 'visible': True})
    by_id = {part['id']: part for part in components}
    # The same picture one pixel further left: only the pivot tells it apart from the setup pose.
    by_id['badge']['pivot'][0] += 1
    for part in components:
        if part['parent'] is not None:
            parent = by_id[part['parent']]
            point = local(part['parent'], parts[part['id']]['pivot'])
            size = parent['drawings']['default']['image']['size']
            # Anchors must lie inside the parent's picture; the offset carries the rest.
            anchor = [min(max(point[i], 0), size[i]) for i in (0, 1)]
            parent['anchors']['to-' + part['id']] = anchor
            part.update(parent_anchor='to-' + part['id'], offset=[point[i] - anchor[i] for i in (0, 1)])
    cast = {'schema_version': 1, 'kind': 'cast', 'id': 'cast', 'version': '1.0.0', 'fixture': fixture, 'props': [],
            'characters': [{
                'id': 'robot', 'version': '1.0.0', 'name': 'Robot', 'dimensions': {'width': 32, 'height': 40},
                'relative_scale': scale, 'views': ['front'], 'components': components, 'capabilities': {},
                'identity': {'proportions': {}, 'palette': {}, 'materials': [], 'markings': [], 'asymmetries': [],
                             'allowed_facings': ['front'], 'forbid_mirror': True},
                'costumes': [{'id': 'default', 'differences': [], 'drawings': {}}], 'provenance': provenance}]}
    records = clips() if records is None else records
    project = {'schema_version': 1, 'kind': 'project', 'id': 'robot-project', 'version': '1.0.0', 'fixture': fixture,
               'render': {'width': 64, 'height': 64, 'fps': {'numerator': 24000, 'denominator': 1001}, 'color_space': 'srgb',
                          'alpha': 'straight', 'resampling': resampling, 'background': '#00000000'},
               'limits': {'max_frames': 100, 'max_assets': 64, 'max_source_pixels': 100000,
                          'max_work_bytes': 256 * 1024 * 1024, 'max_generation_calls': 0}}
    if change is not None:
        change(root, cast['characters'][0], records)
    scene = {'schema_version': 1, 'kind': 'scene', 'id': 'scene', 'version': '1.0.0', 'continuity': [], 'shots': [{
        'id': 'shot', 'duration_frames': 1, 'cast_scale': 1, 'instances': [], 'props': [], 'interactions': [], 'layers': [],
        'camera': {'position': track([0, 0]), 'zoom': track(1), 'bounds': {'max_pan_per_frame': 1, 'min_zoom': 1, 'max_zoom': 1}},
        'audio': [], 'lighting': {'direction': 'ambient', 'color_treatment': 'none'}, 'explicit_requirements': [],
        'inferred_choices': []}]}
    project.update(cast=write_json(root / 'cast.json', cast), scenes=[write_json(root / 'scene.json', scene)],
                   clips=[write_json(root / f'clip-{index}.json', record) for index, record in enumerate(records)])
    write_json(root / 'project.json', project)
    return root


def single(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def just_before(value):
    bits, = struct.unpack('<I', struct.pack('<f', value))
    return struct.unpack('<f', struct.pack('<I', bits - 1))[0]


def sample(timeline, time, rest):
    """Evaluate one Spine timeline: setup value without keys, stepped or linear between keys."""
    names = [name for name in timeline[0] if name not in ('time', 'curve')] if timeline else list(rest)
    if not timeline or time < single(timeline[0]['time']):
        return rest
    index = max(i for i, key in enumerate(timeline) if single(key['time']) <= time)
    key = timeline[index]
    if index + 1 == len(timeline) or key.get('curve') == 'stepped':
        return {name: key[name] for name in names}
    following = timeline[index + 1]
    fraction = (time - single(key['time'])) / (single(following['time']) - single(key['time']))
    return {name: key[name] + (following[name] - key[name]) * fraction for name in names}


def spine_pose(document, animation, time):
    """Return [(attachment, four Y-up corners)] in draw order, written from Spine's documented rules."""
    animation = document['animations'][animation] if animation else {'bones': {}}
    time = single(time)
    world = {}
    for bone in document['bones']:
        timelines = animation['bones'].get(bone['name'], {})
        move = sample(timelines.get('translate'), time, {'x': 0, 'y': 0})
        angle = math.radians(sample(timelines.get('rotate'), time, {'value': 0})['value'])
        x, y = bone.get('x', 0) + move['x'], bone.get('y', 0) + move['y']
        px, py, turn = world.get(bone.get('parent'), (0, 0, 0))
        world[bone['name']] = (px + x * math.cos(turn) - y * math.sin(turn),
                               py + x * math.sin(turn) + y * math.cos(turn), turn + angle)
    result = []
    for slot in document['slots']:
        shown = slot['attachment']
        for key in animation.get('slots', {}).get(slot['name'], {}).get('attachment', []):
            if single(key['time']) <= time:
                shown = key['name']
        if shown is None:
            continue
        region = document['skins'][0]['attachments'][slot['name']][shown]
        bx, by, turn = world[slot['bone']]
        corners = []
        for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1)):  # Top left first, then clockwise on screen.
            x, y = region['x'] + sx * region['width'] / 2, region['y'] + sy * region['height'] / 2
            corners.append((bx + x * math.cos(turn) - y * math.sin(turn), by + x * math.sin(turn) + y * math.cos(turn)))
        result.append((shown, corners))
    return result


class SpineCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix='hatch-spine-shared-')
        cls.addClassCleanup(temporary.cleanup)
        cls.shared = Path(temporary.name).resolve()
        fixture = make_fixture(cls.shared / 'art', 'pixel')
        annotation = json.loads(fixture.annotation.read_text(encoding='utf-8'))
        for item in annotation['components']:
            # The fixture puts every pivot in the middle of its part; real joints are at an edge.
            item['pivot'] = {'head': [16, 18.5], 'anatomical-left-leg': [20, 31], 'antenna': [15, 6]}.get(
                item['id'], item['pivot'])
        fixture.annotation.write_text(json.dumps(annotation), encoding='utf-8')
        cls.run_dir = cls.shared / 'run'
        cls.manifest = create_decomposition(fixture.source, cls.run_dir, annotations=fixture.annotation,
                                            origin=FIXTURE_ORIGIN, fixture=True, pixel_art=True)
        cls.project = build_project(cls.shared / 'project', cls.run_dir)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='hatch-spine-')
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve()
        self.out = self.home / 'out'

    def read(self, out=None):
        return [json.loads(((out or self.out) / name).read_bytes()) for name in ('skeleton.json', 'loss_report.json')]

    def command(self, *options, source=None, destination=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = export_spine_json.main(['--source', str(source or self.run_dir),
                                           '--destination', str(destination or self.out), *map(str, options)])
        return code, stdout.getvalue(), stderr.getvalue()

    def rejects(self, expected, *options, **paths):
        code, stdout, stderr = self.command(*options, **paths)
        self.assertEqual((code, stdout), (2, ''), stderr)
        report = json.loads(stderr)
        self.assertFalse(report['ok'])
        self.assertEqual(report['error']['code'], expected, stderr)
        for private in (self.home.name, self.shared.name, 'secret'):
            self.assertNotIn(private, stderr)
        self.assertFalse(os.path.lexists(self.out))
        self.assertEqual(list(self.home.glob('.spine-*')), [])
        return report['error']

    def rejects_project(self, expected, change, *options):
        project = build_project(self.home / 'project', self.run_dir, change=change)
        return self.rejects(expected, '--project', project, '--character', CHARACTER, *options)

    def features(self, report):
        return {(item['feature'], item['disposition']): item['count'] for item in report['features']}

    def decompose(self, *, fixture=True, pixel_art=False, parents=None):
        art = self.shared / 'art'
        annotation = json.loads((art / 'annotation.json').read_bytes())
        annotation['extensions']['fixture'] = fixture
        for item in annotation['components']:
            item['parent_id'] = (parents or {}).get(item['id'], item['parent_id'])
        run = self.home / 'run'
        create_decomposition(art / 'source.png', run, annotations=annotation, origin='Exporter test input',
                             fixture=fixture, pixel_art=pixel_art)
        return run


class SetupPoseTests(SpineCase):
    def test_command_selects_setup_format_by_argument_style(self):
        setup = self.home / 'setup'
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = export_spine_json.main([str(self.run_dir), str(setup)])
        self.assertEqual((code, stdout.getvalue(), stderr.getvalue()), (0, '', ''))
        old, losses = self.read(setup)
        self.assertEqual(old['skeleton']['spine'], '4.1')
        self.assertIn('losses', losses)
        self.assertEqual(self.command()[0], 0)
        new, report = self.read()
        self.assertEqual(new['skeleton']['spine'], '4.2.0')
        self.assertIsNone(report['production'])
        self.assertEqual(old['slots'], new['slots'])
        self.assertEqual(tree(setup / 'images'), tree(self.out / 'images'))

    def test_setup_pose_rebuilds_the_character_pixel_for_pixel(self):
        before = tree(self.run_dir)
        code, stdout, stderr = self.command()
        self.assertEqual((code, stderr), (0, ''))
        self.assertIs(json.loads(stdout)['integration_verified'], False)
        self.assertEqual(list(self.home.glob('.spine-*')), [])
        document, _ = self.read()
        canvas = Image.new('RGBA', (32, 40))
        for name, corners in spine_pose(document, None, 0):
            with Image.open(self.out / 'images' / (name + '.png')) as image:
                x, y = corners[0][0] + 16, 40 - corners[0][1]
                self.assertEqual((x, y), (round(x), round(y)))
                canvas.alpha_composite(image.convert('RGBA'), (round(x), round(y)))
        with Image.open(self.run_dir / 'foreground.png') as expected:
            self.assertEqual(canvas.tobytes(), expected.convert('RGBA').tobytes())
        self.assertEqual([slot['name'] for slot in document['slots']],
                         [item['id'] for item in sorted(self.manifest['components'], key=lambda c: (c['z_index'], c['id']))])
        box = document['skeleton']
        self.assertEqual([box['x'] + 16, 40 - box['y'] - box['height'], box['x'] + 16 + box['width'], 40 - box['y']],
                         list(canvas.getbbox()))
        self.assertEqual(tree(self.run_dir), before)

    def test_svg_layers_export_in_order_with_the_original_manifest_digest(self):
        from vector_svg_decomp import convert_svg

        source = self.home / 'layers.svg'
        source.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16">'
                          '<rect id="torso" width="16" height="16"/>'
                          '<rect id="badge" width="4" height="4" fill="red"/></svg>', encoding='utf-8')
        run = self.home / 'layers'
        convert_svg(source, run)
        digest = file_sha(run / 'decomposition.json')
        code, _, stderr = self.command(source=run)
        self.assertEqual(code, 0, stderr)
        document, report = self.read()
        self.assertEqual([slot['name'] for slot in document['slots']], ['torso', 'badge'])
        self.assertEqual(report['source']['decomposition_sha256'], digest)

    def test_bones_convert_pixel_pivots_to_y_up(self):
        self.command()
        document, report = self.read()
        world, parents = {}, {}
        for bone in document['bones']:
            base = world.get(bone.get('parent'), (0, 0))
            world[bone['name']] = (base[0] + bone.get('x', 0), base[1] + bone.get('y', 0))
            parents[bone['name']] = bone.get('parent')
        self.assertEqual(world.pop('root'), (0, 0))
        for item in self.manifest['components']:
            self.assertEqual(world[item['id']], (item['pivot'][0] - 16, 40 - item['pivot'][1]))
            self.assertEqual(parents[item['id']], item['parent_id'] or 'root')
        self.assertIsNone(report['production'])
        self.assertNotIn('fps', document['skeleton'])
        self.assertEqual(self.features(report), {('component', 'preserved'): 11, ('nearest-filter', 'unsupported'): 1,
                                                 ('decomposition-extension', 'unsupported'): 4})

    def test_outputs_match_the_checked_in_schemas_and_their_own_hashes(self):
        for name, schema in spine_contracts.schemas().items():
            self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
            Draft202012Validator.check_schema(schema)
        self.command('--project', self.project, '--character', CHARACTER)
        document, report = self.read()
        for value, name in ((document, 'spine-skeleton'), (report, 'spine-loss-report')):
            Draft202012Validator(spine_contracts.schemas()[name + '.schema.json']).validate(value)
        files = tree(self.out)
        self.assertEqual({item['path']: item['sha256'] for item in [report['target'], *report['images']]},
                         {name: hashlib.sha256(payload).hexdigest() for name, payload in files.items()
                          if name != 'loss_report.json'})
        for item in self.manifest['components']:
            self.assertEqual(files[f'images/{item["id"]}.png'], (self.run_dir / item['asset']['path']).read_bytes())

    def test_run_package_and_zip_give_identical_bytes(self):
        outputs = []
        expected = file_sha(self.run_dir / 'decomposition.json')
        for name in (None, 'package', 'package.zip'):
            source = self.run_dir
            if name:
                source = self.home / name
                export_decomposition(self.run_dir, source)
            out = self.home / f'out-{name}'
            self.assertEqual(self.command(source=source, destination=out)[0], 0)
            self.assertEqual(self.read(out)[1]['source']['decomposition_sha256'], expected)
            outputs.append(tree(out))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0], outputs[2])

    def test_setup_crop_can_span_the_source_pixel_budget(self):
        # A single-row crop can use the entire pixel budget along one axis.
        path = self.home / 'strip.png'
        size = (MAX_SOURCE_PIXELS, 1)
        Image.new('RGBA', size, '#285078').save(path)
        part = {'id': 'strip', 'parent_id': None, 'pivot': None, 'attachments': [], 'provenance': {},
                'z_index': 0, 'bbox': [0, 0, *size], 'asset': {'path': path.name, 'sha256': file_sha(path)}}
        manifest = {'canvas': {'width': size[0], 'height': size[1]}, 'components': [part]}
        skeleton = export_spine_json.Skeleton(self.home, manifest, export_spine_json.Losses())
        document = spine_contracts.validate_skeleton(skeleton.document({}, {}, None))
        region = document['skins'][0]['attachments']['strip']['strip']
        self.assertEqual((region['width'], region['height']), size)
        Draft202012Validator(spine_contracts.schemas()['spine-skeleton.schema.json']).validate(document)

    def test_archive_uses_the_manifest_verified_during_import(self):
        archive = self.home / 'package.zip'
        export_decomposition(self.run_dir, archive)
        expected = file_sha(self.run_dir / 'decomposition.json')
        with mock.patch('character_decomposition.load_decomposition', wraps=load_decomposition) as load:
            code, _, stderr = self.command(source=archive)
        self.assertEqual(code, 0, stderr)
        load.assert_called_once()
        self.assertEqual(self.read()[1]['source']['decomposition_sha256'], expected)

    def test_missing_pivot_points_and_a_part_named_root(self):
        source = self.home / 'art.png'
        image = Image.new('RGBA', (20, 10), '#ff0000')
        image.save(source)

        def part(name, x0, x1, **extra):
            return {'id': name, 'name': name, 'category': 'part', 'mask': {'runs': [[y, x0, x1] for y in range(10)]}, **extra}
        annotation = {'schema_version': 1, 'source_sha256': file_sha(source), 'author': 'a', 'note': 'n', 'components': [
            part('root', 0, 8, z_index=5, pivot=[2, 9]),
            part('arm', 8, 20, z_index=1, parent_id='root',
                 attachments=[{'id': 'grip', 'point': [15, 5], 'target_id': None, 'confidence': 1}])]}
        create_decomposition(source, self.home / 'run', annotations=annotation, background='keep')
        self.assertEqual(self.command(source=self.home / 'run')[0], 0)
        document, report = self.read()
        self.assertEqual(document['bones'], [{'name': '_root'}, {'name': 'root', 'parent': '_root', 'x': -8, 'y': 1},
                                             {'name': 'arm', 'parent': 'root', 'x': 12, 'y': 4}])
        self.assertEqual([slot['name'] for slot in document['slots']], ['arm', 'root'])
        self.assertEqual(self.features(report), {('component', 'preserved'): 2, ('pivot', 'approximated'): 1,
                                                 ('attachment-point', 'unsupported'): 1,
                                                 ('decomposition-extension', 'unsupported'): 2})
        self.assertTrue(all('reason' in item for item in report['features'] if item['disposition'] != 'preserved'))
        self.assertIs(report['source']['fixture'], False)

    def test_inferred_artwork_is_reported_but_only_observed_artwork_is_exported(self):
        fixture = make_fixture(self.home / 'art', 'overlap')
        run = self.home / 'run'
        create_decomposition(fixture.source, run, annotations=fixture.annotation, fixture=True,
                             origin=FIXTURE_ORIGIN, mode='assisted')
        arm = next(part for part in fixture.components if part['id'] == 'anatomical-left-arm')
        job = request_reconstruction(run, 'torso', 'Test fully occluded pixels behind the arm.',
                                     hidden_mask=fixture.root / arm['mask'], allow_reconstruction=True)
        receipt = job['receipt_template']
        receipt.update(author='Exporter test', note='Deterministic fixture artwork.',
                       model_call={'id': None, 'model': None, 'parameters': None, 'unavailable_reason': 'Fixture only'})
        generated = self.home / 'inferred.png'
        Image.new('RGBA', fixture.size, '#8C54A0').save(generated)
        path = self.home / 'receipt.json'
        write_json(path, receipt)
        ingest_reconstruction(run, 'torso', generated, path, allow_reconstruction=True)
        torso = next(part for part in load_decomposition(run)['components'] if part['id'] == 'torso')
        code, _, stderr = self.command(source=run)
        self.assertEqual(code, 0, stderr)
        self.assertEqual(self.features(self.read()[1])[('inferred-artwork', 'unsupported')], 1)
        self.assertEqual((self.out / 'images/torso.png').read_bytes(), (run / torso['asset']['path']).read_bytes())


class AnimationTests(SpineCase):
    def test_every_clip_frame_matches_the_production_renderer(self):
        def move(root, actor, records):
            next(part for part in actor['components'] if part['parent'] is None)['offset'] = [14, -7]

        shifted = build_project(self.home / 'shifted', self.run_dir, change=move)
        for project in (self.project, shifted):
            with self.subTest(project=project.name):
                self.check_clip_frames(project, self.home / (project.name + '-out'))

    def check_clip_frames(self, project, out):
        code, _, stderr = self.command('--project', project, '--character', CHARACTER, destination=out)
        self.assertEqual(code, 0, stderr)
        document, report = self.read(out)
        bundle = load_project(project)
        actor = bundle['characters'][CHARACTER]
        scale = actor['relative_scale']
        self.assertEqual(scale, 1.5)
        self.assertEqual(document['skeleton']['fps'], 24000 / 1001)
        self.assertEqual(report['production']['project_sha256'], file_sha(project / 'project.json'))
        images = tree(out / 'images')

        self.assertEqual(set(document['animations']), {'idle', 'walk', 'leave', 'nod', 'freeze', 'vanish', 'stay'})
        for record in bundle['clips'].values():
            length = record['duration_frames']
            animation = document['animations'][record['id']]
            times = [key['time'] for bone in animation['bones'].values() for timeline in bone.values() for key in timeline]
            self.assertEqual(max(times), length * 1001 / 24000)
            instance = {'id': 'one', 'character': CHARACTER, 'viewpoint': 'front', 'facing': 'front', 'costume': 'default',
                        'position': [0, 0], 'z': 0, 'tracks': {}, 'requirements': {}, 'bindings': {},
                        'clips': [{'clip': record['id'] + '@1.0.0', 'start_frame': 0, 'end_frame': length + 3,
                                   'transition': {'kind': 'cut', 'frames': 0}}]}
            shot = {'id': 'shot', 'cast_scale': 1, 'duration_frames': length + 3, 'instances': [instance]}
            # A loop starts over at its end; every other clip must also match after completion.
            for frame in range(length if record['mode'] == 'loop' else length + 2):
                with self.subTest(clip=record['id'], frame=frame):
                    layers, _ = _character_layers(bundle, shot, instance, frame, IDENTITY)
                    expected = [layer for layer in sorted(layers, key=lambda layer: layer['z']) if layer['visible']]
                    actual = spine_pose(document, record['id'], frame * 1001 / 24000)
                    self.assertEqual(len(actual), len(expected))
                    for (name, corners), layer in zip(actual, expected):
                        self.assertEqual(images[name + '.png'], (project / layer['image']['path']).read_bytes())
                        width, height = layer['image']['size']
                        for corner, local in zip(corners, ((0, 0), (width, 0), (width, height), (0, height))):
                            x, y = transform_point(layer['world_matrix'], local)
                            self.assertAlmostEqual(corner[0] * scale, x, places=3)
                            self.assertAlmostEqual(-corner[1] * scale, y, places=3)

        self.assertNotIn('anatomical-right-leg', document['animations']['walk']['bones'])
        # Returning to the start is a cut after the last frame, not a movement during it.
        last, between = (spine_pose(document, 'nod', frame * 1001 / 24000) for frame in (5, 5.9))
        self.assertEqual(between, last)

    def test_discrete_keys_use_authored_frame_boundaries(self):
        code, _, stderr = self.command('--project', self.project, '--character', CHARACTER)
        self.assertEqual(code, 0, stderr)
        document, _ = self.read()

        def attachments(animation, time):
            return {name for name, _ in spine_pose(document, animation, time)}

        for animation, frame, before, after in (
                ('idle', 4, {'mouth', 'eyes/default'}, {'mouth/open', 'eyes/default'}),
                ('idle', 8, {'mouth/open', 'eyes/default'}, {'mouth'}),
                ('idle', 9, {'mouth'}, {'mouth', 'eyes/default'}),
                ('nod', 6, {'mouth/open'}, {'mouth'}),
                ('leave', 10, {'mouth'}, set())):
            with self.subTest(animation=animation, frame=frame):
                time = frame * 1001 / 24000
                names = {'mouth', 'mouth/open', 'eyes/default'} if animation == 'idle' else {'mouth', 'mouth/open'}
                self.assertEqual(attachments(animation, just_before(time)) & names, before)
                seen = attachments(animation, time)
                self.assertEqual(seen & names, after)
                if animation == 'leave':
                    self.assertFalse(seen)

        events = document['animations']['idle']['events']
        for frame, name in ((2, 'grab'), (6, 'step')):
            start, end = just_before(frame * 1001 / 24000), single(frame * 1001 / 24000)
            self.assertEqual([key['name'] for key in events if start < single(key['time']) <= end], [name])

    def test_static_parts_follow_ancestor_visibility_motion_and_exit(self):
        parents = {'status-lights': 'badge', 'anatomical-right-arm': None, 'anatomical-left-arm': 'anatomical-right-arm'}
        run = self.decompose(parents=parents)
        attached = {'badge', 'status-lights'}
        detached = {'anatomical-right-arm', 'anatomical-left-arm'}
        static = attached | detached
        leave = clips()[2]
        leave['tracks']['body']['torso'] = {'visible': keys('step', (0, True), (3, False), (6, True))}

        def change(root, actor, records):
            actor['components'] = [part for part in actor['components'] if part['id'] not in static]

        project = build_project(self.home / 'project', run, [leave, clips()[4]], change)
        code, _, stderr = self.command('--project', project, '--character', CHARACTER, source=run)
        self.assertEqual(code, 0, stderr)
        document, _ = self.read()
        for frame, expected in ((0, static), (3, detached), (6, static), (10, set())):
            with self.subTest(frame=frame):
                seen = {name for name, _ in spine_pose(document, 'leave', frame * 1001 / 24000)}
                self.assertEqual(seen & static, expected)
        self.assertTrue(static.isdisjoint(document['animations']['leave']['bones']))
        self.assertTrue(static.isdisjoint(document['animations']['freeze']['slots']))
        initial = dict(spine_pose(document, 'leave', 0))
        moved = dict(spine_pose(document, 'leave', 6 * 1001 / 24000))
        for name in static:
            self.assertAlmostEqual(moved[name][0][0] - initial[name][0][0], -12 / 1.5, places=5)
            self.assertAlmostEqual(moved[name][0][1] - initial[name][0][1], -3 / 1.5, places=5)

    def test_losses_and_events_are_listed(self):
        def change(root, actor, records):
            by_id = {part['id']: part for part in actor['components']}
            mask = root / 'art' / 'mask.png'
            Image.new('RGBA', tuple(by_id['head']['drawings']['default']['image']['size'])).save(mask)
            by_id['head']['mask'] = {**by_id['head']['drawings']['default']['image'], 'path': 'art/mask.png', 'sha256': file_sha(mask)}
            full = root / 'art' / 'full.png'
            Image.new('RGBA', (32, 40)).save(full)
            records[0]['full_frames'] = [{'start_frame': 1, 'end_frame': 2, 'pivot': [0, 0], 'viewpoint': 'front',
                'image': {'path': 'art/full.png', 'sha256': file_sha(full), 'size': [32, 40], 'provenance': fixture_provenance()}}]
            by_id['head']['anchors']['prop-mount'] = [0, 0]
            actor['components'] = [part for part in actor['components'] if part['id'] != 'badge']
        project = build_project(self.home / 'project', self.run_dir, change=change)
        self.assertEqual(self.command('--project', project, '--character', CHARACTER)[0], 0)
        document, report = self.read()
        self.assertEqual(self.features(report), {
            ('component', 'preserved'): 11, ('nearest-filter', 'unsupported'): 1, ('clip', 'preserved'): 7,
            ('decomposition-extension', 'unsupported'): 4,
            ('static-component', 'approximated'): 1, ('component-mask', 'unsupported'): 1,
            ('full-frame-drawing', 'unsupported'): 1, ('actor-scale', 'approximated'): 1,
            ('loop-root-motion', 'approximated'): 1, ('playback-rules', 'unsupported'): 7, ('event', 'preserved'): 2,
            ('event-binding', 'unsupported'): 1, ('contact', 'unsupported'): 1, ('production-anchor', 'unsupported'): 21})
        self.assertEqual(document['events'], {'step': {}, 'grab': {}})
        self.assertEqual([(event['name'], event['string']) for event in document['animations']['idle']['events']],
                         [('grab', 'attach'), ('step', 'marker')])
        self.assertAlmostEqual(document['animations']['idle']['events'][0]['time'], 2 * 1001 / 24000, places=6)
        self.assertEqual(report['production']['clips'][2],
                         {'clip': 'leave@1.0.0', 'animation': 'leave', 'mode': 'once', 'completion': 'exit', 'frames': 10})
        self.assertNotIn('badge', {name for item in document['animations'].values() for name in item['bones']})

    def test_unused_drawings_count_only_drawings_never_shown_in_selected_clips(self):
        def change(root, actor, records):
            mouth = next(part for part in actor['components'] if part['id'] == 'mouth')
            for name in ('smile', 'frown'):
                mouth['drawings'][name] = copy.deepcopy(mouth['drawings']['open'])
            mouth_track = records[0]['tracks']['mouth']['mouth']
            mouth_track['drawing'] = keys('step', (0, 'default'), (4, 'open'), (8, 'smile'), (9, 'default'))
            mouth_track['visible'] = keys('step', (0, True), (8, False), (9, True))

        project = build_project(self.home / 'project', self.run_dir, clips()[:2], change)
        options = ('--project', project, '--character', CHARACTER)
        for selection, expected in (((), 2), (('--clip', 'walk@1.0.0'), 3)):
            with self.subTest(selection=selection):
                out = self.home / f'out-{expected}'
                code, _, stderr = self.command(*options, *selection, destination=out)
                self.assertEqual(code, 0, stderr)
                document, report = self.read(out)
                names = document['skins'][0]['attachments']['mouth']
                self.assertEqual(set(names), {'mouth', 'mouth/open'} if not selection else {'mouth'})
                self.assertEqual(self.features(report)[('unused-drawing', 'unsupported')], expected)

    def test_nearest_filter_is_reported_if_either_input_requests_it(self):
        non_pixel = self.decompose()
        smooth = build_project(self.home / 'smooth', non_pixel, resampling='bilinear')
        for source, project, expected in ((non_pixel, self.project, 1), (non_pixel, smooth, 0),
                                          (self.run_dir, smooth, 1), (self.run_dir, self.project, 1)):
            with self.subTest(source=source.name, project=project.name):
                out = self.home / f'{source.parent.name}-{project.name}-{expected}'
                code, _, stderr = self.command('--project', project, '--character', CHARACTER, source=source, destination=out)
                self.assertEqual(code, 0, stderr)
                self.assertEqual(self.features(self.read(out)[1]).get(('nearest-filter', 'unsupported'), 0), expected)

    def test_fixture_labels_cover_both_inputs(self):
        nonfixture_run = self.decompose(fixture=False)
        nonfixture_project = build_project(self.home / 'nonfixture', nonfixture_run, fixture=False)
        for source_flag, source in ((True, self.run_dir), (False, nonfixture_run)):
            for project_flag, project in ((True, self.project), (False, nonfixture_project)):
                with self.subTest(source_fixture=source_flag, project_fixture=project_flag):
                    out = self.home / f'out-{source_flag}-{project_flag}'
                    code, stdout, stderr = self.command('--project', project, '--character', CHARACTER,
                                                        source=source, destination=out)
                    self.assertEqual(code, 0, stderr)
                    self.assertIs(json.loads(stdout)['fixture'], source_flag or project_flag)
                    document, report = self.read(out)
                    self.assertIs(report['source']['fixture'], source_flag)
                    self.assertIs(report['production']['fixture'], project_flag)
                    self.assertIn('mouth/open', document['skins'][0]['attachments']['mouth'])

    def test_event_declarations_span_all_clips(self):
        schema = spine_contracts.schemas()['spine-skeleton.schema.json']
        self.assertEqual(schema['properties']['events']['maxProperties'], 256 * 2048)
        records = [clip(name, 1500, 'once', 'hold', {}, events=[
            {'frame': frame, 'id': f'{name}-{frame}', 'type': 'marker'} for frame in range(1500)])
            for name in ('first', 'second', 'third')]
        project = build_project(self.home / 'project', self.run_dir, records)
        code, _, stderr = self.command('--project', project, '--character', CHARACTER)
        self.assertEqual(code, 0, stderr)
        document, report = self.read()
        self.assertEqual(set(document['events']), {event['id'] for record in records for event in record['events']})
        self.assertEqual(self.features(report)[('event', 'preserved')], 4500)
        for record in records:
            timeline = document['animations'][record['id']]['events']
            self.assertEqual([key['name'] for key in timeline], [event['id'] for event in record['events']])

    def test_report_images_span_all_parts_and_drawings(self):
        part_count, drawing_count = 17, 245
        expected_images = part_count * (1 + drawing_count)
        self.assertGreater(expected_images, 4096)

        source = self.home / 'many-parts.png'
        Image.new('RGBA', (part_count, 2), '#4488cc').save(source)
        names = [f'part-{index:02d}' for index in range(part_count)]
        annotation = {
            'schema_version': 1, 'source_sha256': file_sha(source), 'author': 'a', 'note': 'n',
            'components': [{
                'id': name, 'name': name, 'category': 'part', 'parent_id': None if index == 0 else names[0],
                'z_index': index, 'pivot': [index, 0],
                'mask': {'runs': [[0, index, index + 1], [1, index, index + 1]]},
            } for index, name in enumerate(names)]}
        run = self.home / 'many-run'
        create_decomposition(source, run, annotations=annotation, origin='Exporter test input',
                             fixture=True, background='keep')

        project_dir = self.home / 'many-project'
        (project_dir / 'art').mkdir(parents=True)
        alt = project_dir / 'art' / 'alt.png'
        Image.new('RGBA', (1, 2), '#cc4488').save(alt)
        provenance = fixture_provenance()
        alt_image = {'path': 'art/alt.png', 'sha256': file_sha(alt), 'size': [1, 2], 'provenance': provenance}
        drawing_ids = [f'd-{index:03d}' for index in range(drawing_count)]
        drawings = {name: {'viewpoint': 'front', 'costume': 'default', 'image': alt_image, 'alpha': 'straight'}
                    for name in drawing_ids}
        root_anchors = {f'to-{name}': [0, 0] for name in names[1:]}
        components = [{
            'id': name, 'role': 'other', 'parent': None if index == 0 else names[0],
            'parent_anchor': None if index == 0 else f'to-{name}', 'pivot': [0, 0],
            'offset': [0, 0] if index == 0 else [index, 0], 'anchors': root_anchors if index == 0 else {},
            'z': index, 'drawings': drawings, 'default_drawing': drawing_ids[0], 'mask': None, 'visible': True,
        } for index, name in enumerate(names)]
        cast = {'schema_version': 1, 'kind': 'cast', 'id': 'cast', 'version': '1.0.0', 'fixture': True, 'props': [],
                'characters': [{
                    'id': 'many', 'version': '1.0.0', 'name': 'Many', 'dimensions': {'width': part_count, 'height': 2},
                    'relative_scale': 1, 'views': ['front'], 'components': components, 'capabilities': {},
                    'identity': {'proportions': {}, 'palette': {}, 'materials': [], 'markings': [], 'asymmetries': [],
                                 'allowed_facings': ['front'], 'forbid_mirror': True},
                    'costumes': [{'id': 'default', 'differences': [], 'drawings': {}}], 'provenance': provenance}]}
        drawing_track = keys('step', *((frame, name) for frame, name in enumerate(drawing_ids)))
        record = clip('cycle', drawing_count, 'once', 'hold',
                      {'body': {name: {'drawing': drawing_track} for name in names}}, character='many@1.0.0')
        scene = {'schema_version': 1, 'kind': 'scene', 'id': 'scene', 'version': '1.0.0', 'continuity': [], 'shots': [{
            'id': 'shot', 'duration_frames': 1, 'cast_scale': 1, 'instances': [], 'props': [], 'interactions': [],
            'layers': [], 'camera': {'position': track([0, 0]), 'zoom': track(1),
                                     'bounds': {'max_pan_per_frame': 1, 'min_zoom': 1, 'max_zoom': 1}},
            'audio': [], 'lighting': {'direction': 'ambient', 'color_treatment': 'none'},
            'explicit_requirements': [], 'inferred_choices': []}]}
        project = {'schema_version': 1, 'kind': 'project', 'id': 'many-project', 'version': '1.0.0', 'fixture': True,
                   'render': {'width': 32, 'height': 32, 'fps': {'numerator': 24, 'denominator': 1}, 'color_space': 'srgb',
                              'alpha': 'straight', 'resampling': 'bilinear', 'background': '#00000000'},
                   'limits': {'max_frames': drawing_count, 'max_assets': 64, 'max_source_pixels': 100000,
                              'max_work_bytes': 256 * 1024 * 1024, 'max_generation_calls': 0},
                   'cast': write_json(project_dir / 'cast.json', cast),
                   'scenes': [write_json(project_dir / 'scene.json', scene)],
                   'clips': [write_json(project_dir / 'clip-0.json', record)]}
        write_json(project_dir / 'project.json', project)

        code, stdout, stderr = self.command('--project', project_dir, '--character', 'many@1.0.0', source=run)
        self.assertEqual(code, 0, stderr)
        self.assertEqual(json.loads(stdout)['images'], expected_images)
        document, report = self.read()
        schema = spine_contracts.schemas()['spine-loss-report.schema.json']
        self.assertEqual(spine_contracts.MAX_IMAGES, 256 * 257)
        self.assertEqual(schema['properties']['images']['maxItems'], spine_contracts.MAX_IMAGES)
        self.assertEqual(len(report['images']), expected_images)
        self.assertEqual(sum(len(slot) for slot in document['skins'][0]['attachments'].values()), expected_images)
        Draft202012Validator(spine_contracts.schemas()['spine-skeleton.schema.json']).validate(document)
        Draft202012Validator(schema).validate(report)
        expected_paths = ({f'images/{name}.png' for name in names} |
                          {f'images/{name}/{drawing}.png' for name in names for drawing in drawing_ids})
        self.assertEqual({item['path'] for item in report['images']}, expected_paths)
        self.assertEqual({f'images/{path}' for path in tree(self.out / 'images')}, expected_paths)

    def test_clip_selection_requires_valid_scenes(self):
        project = build_project(self.home / 'project', self.run_dir)
        scene = json.loads((project / 'scene.json').read_bytes())
        scene['shots'][0]['camera']['bounds']['min_zoom'] = 2
        manifest = json.loads((project / 'project.json').read_bytes())
        manifest['scenes'] = [write_json(project / 'scene.json', scene)]
        write_json(project / 'project.json', manifest)
        self.rejects('SPINE_PROJECT', '--project', project, '--character', CHARACTER, '--clip', 'walk@1.0.0')

    def test_clip_choice_and_two_versions_of_one_clip(self):
        records = [*clips()[:2], clip('idle', 3, 'hold', 'hold', {}, version='2.0.0')]
        project = build_project(self.home / 'project', self.run_dir, records)
        self.assertEqual(self.command('--project', project, '--character', CHARACTER, '--clip', 'walk@1.0.0')[0], 0)
        self.assertEqual(list(self.read()[0]['animations']), ['walk'])
        other = self.home / 'other'
        self.command('--project', project / 'project.json', '--character', CHARACTER, destination=other)
        document, report = self.read(other)
        self.assertEqual(list(document['animations']), ['idle@1.0.0', 'walk', 'idle@2.0.0'])
        self.assertEqual([item['animation'] for item in report['production']['clips']], list(document['animations']))

    def test_long_production_keys_survive_export(self):
        version = '1' * 260 + '.0.0'
        character = 'robot@' + version

        def update(root, actor, records):
            actor['version'] = version
            for record in records:
                record['character'] = character

        records = [clips()[0], clip('idle', 3, 'hold', 'hold', {}, version=version)]
        project = build_project(self.home / 'project', self.run_dir, records, update)
        path = project / 'project.json'
        manifest = json.loads(path.read_bytes())
        manifest['version'] = version
        write_json(path, manifest)
        code, _, stderr = self.command('--project', project, '--character', character)
        self.assertEqual(code, 0, stderr)
        document, report = self.read()
        production = report['production']
        self.assertEqual(production['project'], 'robot-project@' + version)
        self.assertEqual(production['character'], character)
        key = 'idle@' + version
        self.assertIn(key, document['animations'])
        self.assertEqual(production['clips'][1]['clip'], key)
        self.assertEqual(production['clips'][1]['animation'], key)

    def test_costume_drawings_replace_the_setup_picture(self):
        def change(root, actor, records):
            by_id = {part['id']: part for part in actor['components']}
            actor['costumes'].append({'id': 'winter', 'differences': [], 'drawings': {'head': 'hood'}})
            for name, part in by_id.items():
                default = part['drawings']['default']
                record = {**default, 'costume': 'winter'}
                if name == 'head':
                    path = root / 'art' / 'hood.webp'
                    Image.new('RGBA', tuple(default['image']['size']), '#12345680').save(path, lossless=True)
                    record['image'] = {**default['image'], 'path': 'art/hood.webp', 'sha256': file_sha(path)}
                part['drawings']['hood' if name == 'head' else 'winter'] = record
        project = build_project(self.home / 'project', self.run_dir, [clips()[1]], change)
        options = ('--project', project, '--character', CHARACTER)
        self.assertEqual(self.command(*options, '--costume', 'winter')[0], 0)
        document, _ = self.read()
        self.assertEqual(document['animations']['walk']['slots']['head'], {'attachment': [{'time': 0, 'name': 'head/hood'}]})
        with Image.open(self.out / 'images/head/hood.png') as image:
            self.assertEqual((image.format, image.convert('RGBA').getpixel((0, 0))), ('PNG', (0x12, 0x34, 0x56, 128)))
        self.command(*options, destination=self.home / 'plain')
        self.assertNotIn('head', self.read(self.home / 'plain')[0]['animations']['walk']['slots'])


class RejectionTests(SpineCase):
    def test_positional_command_rejects_mixed_options_and_redacts_errors(self):
        for args, expected in (
                ([self.run_dir, self.out, '--require-approved'], 'SPINE_OPTIONS'),
                ([self.run_dir, self.out, '--project', self.project, '--character', CHARACTER], 'SPINE_OPTIONS'),
                ([self.run_dir, '--destination', self.out], 'SPINE_OPTIONS'),
                ([self.home / 'secret', self.out], 'SPINE_DECOMPOSITION')):
            with self.subTest(expected=expected, args=args):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    self.assertEqual(export_spine_json.main(list(map(str, args))), 2)
                self.assertEqual(json.loads(stderr.getvalue())['error']['code'], expected)
                self.assertNotIn('secret', stderr.getvalue())
                self.assertNotIn(self.home.name, stderr.getvalue())
                self.assertFalse(self.out.exists())

    def test_argument_errors_do_not_echo_private_values(self):
        self.rejects('SPINE_OPTIONS', '--projet', self.home / 'secret')
        self.rejects('SPINE_OPTIONS', '--require-approved=secret')

    def test_options_and_destination(self):
        self.rejects('SPINE_OPTIONS', '--project', self.project)
        self.rejects('SPINE_OPTIONS', '--clip', 'idle@1.0.0')
        self.rejects('SPINE_OPTIONS', '--costume', 'default')
        self.rejects('SPINE_APPROVAL', '--require-approved')
        project = ('--project', self.project, '--character')
        self.rejects('SPINE_CHARACTER', *project, 'secret@1.0.0')
        self.rejects('SPINE_CLIP', *project, CHARACTER, '--clip', 'secret@1.0.0')
        self.rejects('SPINE_COSTUME', *project, CHARACTER, '--costume', 'secret')
        self.rejects('SPINE_DESTINATION', destination=self.run_dir / 'inside')
        self.rejects('SPINE_DESTINATION', *project, CHARACTER, destination=self.project / 'inside')
        kept = self.home / 'kept'
        kept.mkdir()
        self.rejects('SPINE_DESTINATION', destination=kept)
        self.assertEqual(list(kept.iterdir()), [])
        blocked = self.home / 'file'
        blocked.write_text('x', encoding='utf-8')
        self.rejects('SPINE_OUTPUT', destination=blocked / 'out')

    def test_destination_under_input_alias(self):
        package = self.home / 'Creature'
        export_decomposition(self.run_dir, package)
        receipt = decomposition_package.verify_package(package)
        stat = Path.stat
        run = shutil.copytree(self.run_dir, self.home / 'run')
        folder = shutil.copytree(self.project, self.home / 'project')
        manifest = shutil.copytree(self.project, self.home / 'production') / 'project.json'
        for source, project in ((package, None), (run, None), (package, folder), (package, manifest)):
            with self.subTest(source=source.name, project=project):
                root = manifest.parent if project == manifest else project or source
                before = tree(root)
                alias = root.with_name(root.name.swapcase())
                target = alias / 'missing' / 'spine'
                options = ('--project', project, '--character', CHARACTER) if project else ()
                if alias.exists():
                    self.assertTrue(alias.samefile(root))
                    lookup = contextlib.nullcontext()
                else:
                    # Simulate a case-insensitive volume that preserves the supplied spelling.
                    def alias_stat(path, *args, **kwargs):
                        return stat(root if path == alias else path, *args, **kwargs)

                    lookup = mock.patch.object(Path, 'stat', alias_stat)
                with lookup:
                    self.rejects('SPINE_DESTINATION', *options, source=source, destination=target)
                    if project is None:
                        with self.assertRaises(ValueError):
                            export_spine_json.export_spine_json(source, target)
                self.assertFalse(target.parent.exists())
                self.assertEqual(tree(root), before)
                self.assertEqual(decomposition_package.verify_package(package), receipt)

    def test_deep_destination_is_sanitized(self):
        # Shorter platform path limits can prevent reaching the recursive mkdir.
        if sys.platform == 'linux' and sys.getrecursionlimit() <= 1000:
            self.rejects('SPINE_OUTPUT', destination=self.home / ('d/' * 1100) / 'out')
        else:
            with mock.patch.object(Path, 'mkdir', side_effect=RecursionError('secret')):
                self.rejects('SPINE_OUTPUT')

    def test_decomposition_image_warning_is_sanitized(self):
        canvas = self.manifest['canvas']
        limit = canvas['width'] * canvas['height'] - 1
        with warnings.catch_warnings(), mock.patch.object(Image, 'MAX_IMAGE_PIXELS', limit):
            warnings.simplefilter('default')
            self.rejects('SPINE_DECOMPOSITION')

    def test_character_must_match_the_decomposition(self):
        def part(name, **values):
            return lambda root, actor, records: next(
                item for item in actor['components'] if item['id'] == name).update(values)
        self.assertEqual(self.rejects_project('SPINE_CHARACTER', part('mouth', offset=[0, .5]))['asset'], 'mouth')

        def reorder(root, actor, records):
            part('eyes', z=-50)(root, actor, records)

        def rename(root, actor, records):
            part('mouth', id='jaw')(root, actor, records)
            del records[0]['tracks']['mouth'], records[3]['tracks']['mouth']

        def move(root, actor, records):
            # Keep the exact original mouth-to-head bone offset even with a different parent.
            by_id = {item['id']: item for item in actor['components']}
            head, mouth, torso = (by_id[name] for name in ('head', 'mouth', 'torso'))
            anchor = head['anchors'][mouth['parent_anchor']]
            offset = [anchor[i] + mouth['offset'][i] - head['pivot'][i] - torso['anchors']['top'][i] + torso['pivot'][i]
                      for i in (0, 1)]
            part('mouth', parent='torso', parent_anchor='top', offset=offset)(root, actor, records)
        for index, change in enumerate((reorder, rename, move)):
            with self.subTest(change.__name__):
                project = build_project(self.home / f'other-{index}', self.run_dir, change=change)
                error = self.rejects('SPINE_CHARACTER', '--project', project, '--character', CHARACTER)
                if change is move:
                    self.assertEqual(error['asset'], 'mouth')
                    self.assertIn('another parent', error['message'])

    def test_animated_part_needs_an_approved_pivot(self):
        art = self.shared / 'art'
        annotation = json.loads((art / 'annotation.json').read_text(encoding='utf-8'))
        next(item for item in annotation['components'] if item['id'] == 'mouth')['pivot'] = None
        # Mask paths are relative to the annotation file.
        (art / 'no-pivot.json').write_text(json.dumps(annotation), encoding='utf-8')
        create_decomposition(art / 'source.png', self.home / 'run', annotations=art / 'no-pivot.json', origin='o', fixture=True)
        error = self.rejects('SPINE_PIVOT', '--project', self.project, '--character', CHARACTER, source=self.home / 'run')
        self.assertEqual(error['asset'], 'mouth')

    def test_drawing_of_another_viewpoint_costume_or_with_a_reserved_name(self):
        def costume(root, actor, records):
            actor['costumes'].append({'id': 'winter', 'differences': [], 'drawings': {}})
            next(item for item in actor['components'] if item['id'] == 'mouth')['drawings']['open']['costume'] = 'winter'
        self.rejects_project('SPINE_DRAWING', costume)

        def viewpoint(root, actor, records):
            actor['views'].append('side-left')
            next(item for item in actor['components'] if item['id'] == 'mouth')['drawings']['open']['viewpoint'] = 'side-left'

        other_view = build_project(self.home / 'viewpoint', self.run_dir, change=viewpoint)
        self.rejects('SPINE_DRAWING', '--project', other_view, '--character', CHARACTER)

        def reserved(root, actor, records):
            drawings = next(item for item in actor['components'] if item['id'] == 'mouth')['drawings']
            drawings['con'] = drawings.pop('open')
            for record in records:
                for key in record['tracks'].get('mouth', {}).get('mouth', {}).get('drawing', {'keys': []})['keys']:
                    key['value'] = key['value'].replace('open', 'con')
        project = build_project(self.home / 'reserved', self.run_dir, change=reserved)
        self.rejects('SPINE_DRAWING', '--project', project, '--character', CHARACTER)

    def test_unbound_foreground_receipt_prevents_export(self):
        from decomposition_foreground import RETAINED_RECEIPT
        run = shutil.copytree(self.run_dir, self.home / 'run')
        receipt = run / RETAINED_RECEIPT
        receipt.parent.mkdir()
        receipt.write_bytes(b'{}')
        self.rejects('SPINE_DECOMPOSITION', source=run)

    def test_damaged_decompositions(self):
        def copied(name):
            target = self.home / name
            export_decomposition(self.run_dir, target)
            (target / 'decomposition-package.json').unlink()
            return target
        self.rejects('SPINE_DECOMPOSITION', source=self.home / 'secret-missing')
        text = self.home / 'secret.zip'
        text.write_bytes(b'not a zip')
        self.rejects('SPINE_DECOMPOSITION', source=text)
        package = self.home / 'package'
        export_decomposition(self.run_dir, package)
        (package / 'secret.txt').write_text('unlisted', encoding='utf-8')
        self.rejects('SPINE_DECOMPOSITION', source=package)
        asset = self.manifest['components'][0]['asset']['path']
        manifest = (self.run_dir / 'decomposition.json').read_text(encoding='utf-8')
        for index, (name, payload) in enumerate({
                asset: b'\x89PNG\r\n\x1a\nsecret', 'decomposition.json': b'{"secret": 1, "secret": 2}',
                'annotations/current.json': b'[' * 100000}.items()):
            with self.subTest(name):
                run = copied(f'run-{index}')
                (run / name).write_bytes(payload)
                self.rejects('SPINE_DECOMPOSITION', source=run)
        run = copied('run-field')
        (run / 'decomposition.json').write_text(manifest.replace('{', '{"secret": 1,', 1), encoding='utf-8')
        self.rejects('SPINE_DECOMPOSITION', source=run)

    def test_damaged_projects_and_drawings(self):
        def drawing(payload):
            def change(root, actor, records):
                image = next(item for item in actor['components'] if item['id'] == 'mouth')['drawings']['open']['image']
                original = (root / image['path']).read_bytes()
                (root / image['path']).write_bytes(payload(original, image['size']))
                image['sha256'] = file_sha(root / image['path'])
            return change
        damaged = {
            # Pillow reports the last header's size, other decoders may use the first.
            'second header': (lambda data, size: second_header(encoded(Image.new('RGBA', (3, 3))), *size), 'SPINE_IMAGE'),
            'same header twice': (lambda data, size: second_header(data, *size), 'SPINE_IMAGE'),
            # Every checksum is right; only decompressing the pixels finds the damage.
            'bad pixel data': (lambda data, size: data[:33] + chunk(b'IDAT', b'not zlib data') + chunk(b'IEND', b''),
                               'SPINE_IMAGE'),
            'oversized header': (lambda data, size: data[:8] + chunk(
                b'IHDR', struct.pack('>II', 10000, 10000) + data[24:29]) + data[33:], 'SPINE_PROJECT'),
            'truncated end checksum': (lambda data, size: data[:-1], 'SPINE_IMAGE'),
            'wrong end checksum': (lambda data, size: data[:-1] + b'\0', 'SPINE_IMAGE'),
            'truncated': (lambda data, size: data[:-30], 'SPINE_PROJECT'),
            'other type': (lambda data, size: b'secret', 'SPINE_PROJECT')}
        for index, (name, (payload, code)) in enumerate(damaged.items()):
            with self.subTest(name), warnings.catch_warnings():
                warnings.simplefilter('default')
                self.out = self.home / f'out-{index}'
                project = build_project(self.home / f'project-{index}', self.run_dir, change=drawing(payload))
                self.rejects(code, '--project', project, '--character', CHARACTER)
        self.out = self.home / 'out'
        project = build_project(self.home / 'project', self.run_dir)
        for payload in (b'{"secret": NaN}', b'{"secret": 1}', b'\xff', b'[' * 100000):
            (project / 'project.json').write_bytes(payload)
            self.rejects('SPINE_PROJECT', '--project', project, '--character', CHARACTER)

    def test_manifest_read_failures_are_sanitized(self):
        options = ('--project', self.project, '--character', CHARACTER)
        for owner, opener, path, code in (
                (production_contracts, 'open_regular_file', self.project / 'project.json', 'SPINE_PROJECT'),
                (Path, 'open', self.run_dir / 'decomposition.json', 'SPINE_DECOMPOSITION')):
            original = getattr(owner, opener)

            def unreadable(candidate, *args, **kwargs):
                if candidate == path:
                    raise PermissionError(f'cannot read {candidate}')
                return original(candidate, *args, **kwargs)

            with self.subTest(code=code), mock.patch.object(owner, opener, unreadable):
                self.out = self.home / code
                self.rejects(code, *options)

    def test_package_labels_must_match_the_manifest_in_folders_and_archives(self):
        package = self.home / 'package'
        archive = self.home / 'package.zip'
        export_decomposition(self.run_dir, package)
        path = package / decomposition_package.RECEIPT
        original = json.loads(path.read_bytes())
        for field, changed in (('source_sha256', '0' * 64), ('fixture', not original['fixture']),
                               ('accepted', not original['accepted']), ('semantic_status', 'approved')):
            receipt = {**original, field: changed}
            write_json(path, receipt)
            decomposition_package._write_zip(archive, package, receipt['files'], receipt)
            for source in (package, archive):
                with self.subTest(field=field, source=source.name):
                    self.out = self.home / f'out-{field}-{source.name}'
                    self.assertEqual(decomposition_package.verify_package(source), receipt)
                    self.rejects('SPINE_DECOMPOSITION', source=source)

    def test_directory_sources_need_no_import_temporary_directory(self):
        package = self.home / 'package'
        export_decomposition(self.run_dir, package)
        with mock.patch.object(tempfile, 'TemporaryDirectory', side_effect=OSError('secret')) as create:
            for source in (self.run_dir, package):
                with self.subTest(source=source.name):
                    out = self.home / ('out-' + source.name)
                    self.assertEqual(self.command(source=source, destination=out)[0], 0)
            create.assert_not_called()

    def test_archive_temporary_directory_failures_are_sanitized(self):
        archive = self.home / 'package.zip'
        export_decomposition(self.run_dir, archive)
        private = str(self.home / 'secret')
        with self.subTest('creation'), mock.patch.object(tempfile, 'TemporaryDirectory', side_effect=OSError(private)):
            self.rejects('SPINE_DECOMPOSITION', source=archive)

        cleanup = tempfile.TemporaryDirectory.cleanup

        def fail_cleanup(directory):
            cleanup(directory)
            raise OSError(private)

        with self.subTest('cleanup'), mock.patch.object(tempfile.TemporaryDirectory, 'cleanup', fail_cleanup):
            self.rejects('SPINE_DECOMPOSITION', source=archive)

    def test_changed_package_manifest_cannot_pass_as_the_verified_snapshot(self):
        package = self.home / 'package'
        export_decomposition(self.run_dir, package)
        original = decomposition_package.verify_package

        def verify_then_change(root):
            receipt = original(root)
            path = root / 'decomposition.json'
            path.write_bytes(path.read_bytes() + b'\n')
            return receipt

        with mock.patch.object(decomposition_package, 'verify_package', side_effect=verify_then_change):
            self.rejects('SPINE_DECOMPOSITION', source=package)

    def test_changed_annotation_cannot_supply_extension_losses(self):
        run = self.decompose()
        verify = decomposition_package._verified_snapshot

        def verify_then_change(root, receipt):
            snapshot = verify(root, receipt)
            path = root / snapshot[0]['annotation']['path']
            annotation = json.loads(path.read_bytes())
            annotation['extensions']['secret'] = True
            path.write_bytes(json.dumps(annotation).encode())
            return snapshot

        with mock.patch.object(decomposition_package, '_verified_snapshot', side_effect=verify_then_change):
            self.rejects('SPINE_DECOMPOSITION', source=run)

    def test_changed_clip_cannot_pass_as_the_verified_reference(self):
        project = build_project(self.home / 'project', self.run_dir, clips()[:1])
        target = project / 'clip-0.json'

        original = production_contracts.open_regular_file

        @contextlib.contextmanager
        def change_after_read(path, label):
            with original(path, label) as source:
                yield source
            if path == target:
                # Change only whitespace after the inventory read, before parsing.
                path.write_bytes(path.read_bytes() + b'\n')

        with mock.patch.object(production_contracts, 'open_regular_file', change_after_read):
            self.rejects('SPINE_PROJECT', '--project', project, '--character', CHARACTER)

    def test_limits(self):
        for name, options in (('MAX_CLIP_FRAMES', ('--project', self.project, '--character', CHARACTER)),
                              ('MAX_TOTAL_BYTES', ()), ('MAX_PARTS', ())):
            with self.subTest(name), mock.patch.object(export_spine_json, name, 10):
                self.rejects('SPINE_LIMIT', *options)
        with mock.patch.object(export_spine_json, 'MAX_IMAGE_BYTES', 10):
            self.rejects('SPINE_IMAGE')

    def test_missing_pillow_is_reported(self):
        with mock.patch.dict('sys.modules', {'PIL': None}):
            self.assertIn('requirements-delivery.txt', self.rejects('SPINE_DEPENDENCY')['correction'])

    if os.name != 'nt':
        # Ordinary Windows users cannot create links, and a skipped test would fail the delivery gate.
        def test_package_source_links_follow_the_package_import_policy(self):
            for name in ('package', 'package.zip'):
                with self.subTest(name=name):
                    package = self.home / name
                    export_decomposition(self.run_dir, package)
                    link = self.home / ('secret-' + name)
                    link.symlink_to(package, target_is_directory=package.is_dir())
                    self.out = self.home / ('out-' + name)
                    self.rejects('SPINE_DECOMPOSITION', source=link)

        def test_link_loops(self):
            loop = self.home / 'secret-loop'
            loop.symlink_to(loop)
            self.assertIn(self.rejects_any(source=loop), ('SPINE_PATH', 'SPINE_DECOMPOSITION'))
            self.assertIn(self.rejects_any(destination=loop / 'out'), ('SPINE_PATH', 'SPINE_OUTPUT'))
            self.rejects('SPINE_DESTINATION', destination=loop)
            self.assertIn(self.rejects_any('--project', loop, '--character', CHARACTER), ('SPINE_PATH', 'SPINE_PROJECT'))

        def rejects_any(self, *options, **paths):
            """Python 3.13 resolves a loop without an error, so the next step reports it."""
            code, _, stderr = self.command(*options, **paths)
            self.assertEqual(code, 2)
            self.assertNotIn('secret', stderr)
            return json.loads(stderr)['error']['code']


class PlatformDiscoveryTests(unittest.TestCase):
    def test_only_supported_platform_tests_are_discovered(self):
        loader = unittest.TestLoader()
        scoped = 'test_manifest_digest_keeps_the_scoped_root'
        portable = 'test_manifest_hashes_remain_bound_to_the_loaded_bytes'
        dangling = 'test_dangling_destination_symlink_is_preserved'
        for platform, procfs in (('win32', True), ('darwin', True), ('linux', False), ('linux', True)):
            with self.subTest(platform=platform, procfs=procfs):
                with (mock.patch.object(sys, 'platform', platform),
                      mock.patch.object(sys, 'path', sys.path.copy()),
                      mock.patch.object(Path, 'is_dir', return_value=procfs)):
                    tests = runpy.run_path(__file__)
                names = loader.getTestCaseNames(tests['ContractTests'])
                self.assertIn(portable, names)
                self.assertEqual(scoped in names, platform == 'linux' and procfs)
                self.assertEqual(dangling in loader.getTestCaseNames(tests['SpineExportTests']), platform != 'win32')


class ContractTests(SpineCase):
    if sys.platform.startswith('linux') and Path('/proc/self/fd').is_dir():
        # Strict delivery treats skips outside its allowlist as failures.
        def test_manifest_digest_keeps_the_scoped_root(self):
            run = shutil.copytree(self.run_dir, self.home / 'run')
            (self.home / 'alias').symlink_to(run, target_is_directory=True)
            descriptor = os.open(self.home, os.O_RDONLY | os.O_DIRECTORY)
            self.addCleanup(os.close, descriptor)
            with directory_capability(descriptor) as root:
                manifest, digest = load_decomposition(root.path / 'run', with_digest=True)
                self.assertEqual(manifest, self.manifest)
                self.assertEqual(digest, file_sha(run / 'decomposition.json'))
                with self.assertRaises(RigError) as error:
                    load_decomposition(root.path / 'alias', with_digest=True)
                self.assertEqual(error.exception.report['code'], 'RIG_DIRECTORY_PATH')

    def test_manifest_hashes_remain_bound_to_the_loaded_bytes(self):
        animate = export_spine_json.Animator.animation
        for remove in (False, True):
            with self.subTest(remove=remove):
                run = self.home / f'run-{remove}'
                project = self.home / f'project-{remove}'
                shutil.copytree(self.run_dir, run)
                shutil.copytree(self.project, project)
                paths = run / 'decomposition.json', project / 'project.json'
                expected = tuple(file_sha(path) for path in paths)

                def animate_after_change(animator, clip):
                    for path in paths:
                        if remove:
                            path.unlink()
                        else:
                            value = json.loads(path.read_bytes())
                            if path.name == 'project.json':
                                value['id'] = 'revised'
                            else:
                                value['revision'] += 1
                            write_json(path, value)
                    return animate(animator, clip)

                out = self.home / f'out-{remove}'
                with mock.patch.object(export_spine_json.Animator, 'animation', animate_after_change):
                    code, _, stderr = self.command('--project', project, '--character', CHARACTER, '--clip', 'idle@1.0.0',
                                                    source=run, destination=out)
                self.assertEqual((code, stderr), (0, ''))
                _, report = self.read(out)
                self.assertEqual((report['source']['decomposition_sha256'], report['production']['project_sha256']), expected)
                self.assertEqual(report['production']['project'], 'robot-project@1.0.0')

    def test_broken_skeletons_are_refused(self):
        self.command('--project', self.project, '--character', CHARACTER)
        document, report = self.read()
        spine_contracts.validate_skeleton(document)

        def edits():
            yield 'unknown field', lambda d: d.update(secret=1)
            yield 'child first', lambda d: d['bones'].insert(1, d['bones'].pop())
            yield 'second root', lambda d: d['bones'][1].pop('parent')
            yield 'repeated bone', lambda d: d['bones'].append(d['bones'][-1])
            yield 'missing attachment', lambda d: d['slots'][0].update(attachment='secret')
            yield 'missing slot bone', lambda d: d['slots'][0].update(bone='secret')
            yield 'missing slot', lambda d: d['slots'].pop()
            yield 'repeated attachment', lambda d: d['skins'][0]['attachments']['head'].update(
                mouth=d['skins'][0]['attachments']['mouth']['mouth'])
            yield 'unknown bone', lambda d: d['animations']['idle']['bones'].update(secret={})
            yield 'unknown slot', lambda d: d['animations']['idle']['slots'].update(
                secret={'attachment': [{'time': 0, 'name': None}]})
            yield 'unknown picture', lambda d: d['animations']['idle']['slots']['mouth']['attachment'][0].update(name='secret')
            yield 'unsorted keys', lambda d: d['animations']['idle']['bones']['head']['rotate'].reverse()
            yield 'unknown event', lambda d: d['events'].pop('step')
            yield 'unsorted events', lambda d: d['animations']['idle']['events'].reverse()
            yield 'infinite value', lambda d: d['bones'][1].update(x=math.inf)
            yield 'old hash', lambda d: d['bones'][1].update(x=99)
        for name, edit in edits():
            with self.subTest(name):
                broken = copy.deepcopy(document)
                edit(broken)
                if name not in ('old hash', 'infinite value'):
                    broken['skeleton']['hash'] = spine_contracts.skeleton_hash(broken)
                with self.assertRaises(RigError) as caught:
                    spine_contracts.validate_skeleton(broken)
                self.assertNotIn('secret', json.dumps(caught.exception.report))
        silent = copy.deepcopy(report)
        silent['features'][-1].pop('reason')
        doubled = copy.deepcopy(report)
        doubled['features'].append(doubled['features'][0])
        for broken in (silent, doubled):
            with self.assertRaises(RigError):
                spine_contracts.validate_report(broken)


class SpineExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture = make_fixture(self.root / 'art', 'creature')
        annotation = json.loads(fixture.annotation.read_text())
        pivots = {'torso': [62.5, 68], 'head': [38, 49.5], 'eye': [22, 43]}
        for part in annotation['components']:
            if part['id'] in pivots:
                part['pivot'] = pivots[part['id']]
        annotation['extensions']['layer_effects'] = {'eye': ['blur']}
        annotation['extensions']['fixture'] = {'layer_effects': {'torso': ['glow']}}
        annotation['extensions']['fixture_name'] = {'layer_effects': {'eye': ['shadow']}}
        annotation['extensions']['palette'] = {'eye': {'effect': 'blur'}}
        annotation['extensions']['segmentation_diagnostics'] = {'torso': {'effect': 'glow'}}
        fixture.annotation.write_text(json.dumps(annotation))
        self.run = self.root / 'run'
        self.manifest = create_decomposition(fixture.source, self.run, annotations=fixture.annotation,
                                             origin=FIXTURE_ORIGIN, fixture=True)

    def test_named_export_counts_distinct_extensions_including_overwritten_effects(self):
        output = self.root / 'spine'
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = export_spine_json.main(['--source', str(self.run), '--destination', str(output)])
        self.assertEqual(code, 0)
        report = json.loads((output / 'loss_report.json').read_bytes())
        losses = [item for item in report['features'] if item['feature'] == 'decomposition-extension']
        self.assertEqual(len(losses), 1)
        self.assertEqual(losses[0]['disposition'], 'unsupported')
        # Three shared effects plus two versions each of palette and segmentation_diagnostics.
        self.assertEqual(losses[0]['count'], 7)
        self.assertIn('layer effects', losses[0]['reason'])
        self.assertIn('decomposition-extension', json.loads(stdout.getvalue())['not_preserved'])

    def test_all_extensions_are_reported_with_their_values(self):
        output = self.root / 'spine'
        export_spine_json.export_spine_json(self.run, output)
        losses = json.loads((output / 'loss_report.json').read_text())['losses']
        extensions = [loss for loss in losses if loss['kind'] == 'unsupported-extension']
        annotation = json.loads((self.run / self.manifest['annotation']['path']).read_text())
        for name, value in self.manifest['extensions'].items():
            expected_sources = ['manifest']
            if annotation['extensions'].get(name) == value and name in annotation['extensions']:
                expected_sources.append('annotation')
            self.assertIn((name, value, expected_sources),
                          [(e['name'], e['value'], e['sources']) for e in extensions])
        for name in ('palette', 'segmentation_diagnostics'):
            self.assertNotEqual(annotation['extensions'][name], self.manifest['extensions'][name])
            self.assertIn((name, annotation['extensions'][name], ['annotation']),
                          [(e['name'], e['value'], e['sources']) for e in extensions])
        self.assertEqual(len(extensions), len(self.manifest['extensions']) + 2)

    def test_nested_corners_order_and_images(self):
        output = self.root / 'spine'
        self.assertEqual(export_spine_json.export_spine_json(self.run, output), output.resolve())
        data = json.loads((output / 'skeleton.json').read_text())
        losses = json.loads((output / 'loss_report.json').read_text())
        self.assertIn('blur', json.dumps(losses))
        self.assertEqual(data['animations'], {})
        parts = {c['id']: c for c in self.manifest['components']}
        ordered = sorted(parts.values(), key=lambda c: (c['z_index'], c['id']))
        self.assertEqual([s['name'] for s in data['slots']], [c['id'] for c in ordered])
        bones = {b['name']: b for b in data['bones']}
        world = {}
        for bone in data['bones']:
            parent = bone.get('parent')
            self.assertTrue(parent is None or parent in world)
            px, py = world.get(parent, (0, 0))
            world[bone['name']] = (px + bone.get('x', 0), py + bone.get('y', 0))
        self.assertEqual(bones['eye']['parent'], 'head')
        self.assertEqual(bones['head']['parent'], 'torso')
        skin = data['skins'][0]['attachments']
        for part in ordered:
            ident = part['id']
            attachment = skin[ident][ident]
            self.assertEqual((output / (attachment['path'] + '.png')).read_bytes(),
                             (self.run / part['asset']['path']).read_bytes())
            bx, by = world[ident]
            cx, cy = bx + attachment['x'], by + attachment['y']
            w, h = attachment['width'], attachment['height']
            x0, y0, x1, y1 = part['bbox']
            height = self.manifest['canvas']['height']
            self.assertEqual((cx-w/2, cy+h/2, cx+w/2, cy-h/2),
                             (x0, height-y0, x1, height-y1))

    def test_changed_source_and_missing_parent_rejected(self):
        source = self.run / self.manifest['source']['path']
        source.write_bytes(source.read_bytes() + b'changed')
        with self.assertRaises(ValueError):
            export_spine_json.export_spine_json(self.run, self.root / 'bad-source')
        self.assertFalse((self.root / 'bad-source').exists())

    if sys.platform != 'win32':
        # This test needs permission to create a directory symlink.
        def test_dangling_destination_symlink_is_preserved(self):
            destination = self.root / 'spine-link'
            target = self.root / 'missing-target'
            destination.symlink_to(target, target_is_directory=True)
            with self.assertRaises((ValueError, FileExistsError)):
                export_spine_json.export_spine_json(self.run, destination)
            self.assertTrue(destination.is_symlink())
            self.assertFalse(target.exists())

    def test_racing_directory_is_preserved(self):
        import atomic_publish

        destination = self.root / 'spine-race'
        replace = os.replace
        rename_no_replace = atomic_publish._rename_no_replace

        def compete(operation, source, target):
            destination.mkdir()
            return operation(source, target)

        with mock.patch('os.replace', side_effect=lambda src, dst: compete(replace, src, dst)), \
             mock.patch('atomic_publish._rename_no_replace',
                        side_effect=lambda src, dst: compete(rename_no_replace, src, dst)):
            with self.assertRaises(FileExistsError):
                export_spine_json.export_spine_json(self.run, destination)
        self.assertTrue(destination.is_dir())
        self.assertEqual(list(destination.iterdir()), [])
        self.assertEqual(list(self.root.glob('.spine-export-*')), [])

    def test_missing_parent_rejected(self):
        manifest_path = self.run / 'decomposition.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['components'][0]['parent_id'] = 'missing'
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            export_spine_json.export_spine_json(self.run, self.root / 'bad-parent')
        self.assertFalse((self.root / 'bad-parent').exists())


if __name__ == '__main__':
    unittest.main()
