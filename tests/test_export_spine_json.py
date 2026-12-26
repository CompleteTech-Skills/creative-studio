"""Check the Spine-compatible export against the decomposition and the production renderer."""
import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock
import zlib

from jsonschema import Draft202012Validator
from PIL import Image

from character_decomposition import create_decomposition, load_decomposition
from decomposition_fixtures import FIXTURE_ORIGIN, make_fixture
from decomposition_package import export_decomposition
import export_spine_json
from production_contracts import file_sha, load_project
from production_fixture import fixture_provenance, track, write_json
from production_render import _character_layers, transform_point
from rig_errors import RigError
import spine_contracts

ROOT = Path(__file__).resolve().parents[1]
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


def build_project(root, run, records=None, change=None, scale=1.5):
    """A production character cut from the decomposition: same parts, parents, pivots and order."""
    manifest = load_decomposition(run)
    parts = {item['id']: item for item in manifest['components']}
    (root / 'art').mkdir(parents=True)

    def picture(name, image):
        path = root / 'art' / (name + '.png')
        image.save(path)
        return {'path': 'art/' + path.name, 'sha256': file_sha(path), 'size': list(image.size),
                'provenance': fixture_provenance()}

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
    cast = {'schema_version': 1, 'kind': 'cast', 'id': 'cast', 'version': '1.0.0', 'fixture': True, 'props': [],
            'characters': [{
                'id': 'robot', 'version': '1.0.0', 'name': 'Robot', 'dimensions': {'width': 32, 'height': 40},
                'relative_scale': scale, 'views': ['front'], 'components': components, 'capabilities': {},
                'identity': {'proportions': {}, 'palette': {}, 'materials': [], 'markings': [], 'asymmetries': [],
                             'allowed_facings': ['front'], 'forbid_mirror': True},
                'costumes': [{'id': 'default', 'differences': [], 'drawings': {}}], 'provenance': fixture_provenance()}]}
    records = clips() if records is None else records
    project = {'schema_version': 1, 'kind': 'project', 'id': 'robot-project', 'version': '1.0.0', 'fixture': True,
               'render': {'width': 64, 'height': 64, 'fps': {'numerator': 24000, 'denominator': 1001}, 'color_space': 'srgb',
                          'alpha': 'straight', 'resampling': 'nearest', 'background': '#00000000'},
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


def sample(timeline, time, rest):
    """Evaluate one Spine timeline: setup value without keys, stepped or linear between keys."""
    names = [name for name in timeline[0] if name not in ('time', 'curve')] if timeline else list(rest)
    if not timeline or time < timeline[0]['time'] - 1e-9:
        return rest
    index = max(i for i, key in enumerate(timeline) if key['time'] <= time + 2e-6)
    key = timeline[index]
    if index + 1 == len(timeline) or key.get('curve') == 'stepped':
        return {name: key[name] for name in names}
    following = timeline[index + 1]
    fraction = max(0, (time - key['time']) / (following['time'] - key['time']))
    return {name: key[name] + (following[name] - key[name]) * fraction for name in names}


def spine_pose(document, animation, time):
    """Return [(attachment, four Y-up corners)] in draw order, written from Spine's documented rules."""
    animation = document['animations'][animation] if animation else {'bones': {}}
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
            if key['time'] <= time + 2e-6:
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


class SetupPoseTests(SpineCase):
    def test_setup_pose_rebuilds_the_character_pixel_for_pixel(self):
        before = tree(self.run_dir)
        code, stdout, stderr = self.command()
        self.assertEqual((code, stderr), (0, ''))
        self.assertIs(json.loads(stdout)['integration_verified'], False)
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
        self.assertEqual(self.features(report), {('component', 'preserved'): 11, ('nearest-filter', 'unsupported'): 1})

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
        for name in (None, 'package', 'package.zip'):
            source = self.run_dir
            if name:
                source = self.home / name
                export_decomposition(self.run_dir, source)
            self.assertEqual(self.command(source=source, destination=self.home / f'out-{name}')[0], 0)
            outputs.append(tree(self.home / f'out-{name}'))
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0], outputs[2])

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
                                                 ('attachment-point', 'unsupported'): 1})
        self.assertTrue(all('reason' in item for item in report['features'] if item['disposition'] != 'preserved'))
        self.assertIs(report['source']['fixture'], False)


class AnimationTests(SpineCase):
    def test_every_clip_frame_matches_the_production_renderer(self):
        code, _, stderr = self.command('--project', self.project, '--character', CHARACTER)
        self.assertEqual(code, 0, stderr)
        document, report = self.read()
        bundle = load_project(self.project)
        actor = bundle['characters'][CHARACTER]
        base = next(part for part in actor['components'] if part['parent'] is None)
        pivot = next(item['pivot'] for item in self.manifest['components'] if item['id'] == base['id'])
        scale = actor['relative_scale']
        self.assertEqual(scale, 1.5)
        images = tree(self.out / 'images')

        def convert(point):
            return [point[i] / scale - base['offset'][i] + pivot[i] for i in (0, 1)]
        self.assertEqual(set(document['animations']), {'idle', 'walk', 'leave', 'nod', 'freeze', 'vanish', 'stay'})
        for record in bundle['clips'].values():
            length = record['duration_frames']
            animation = document['animations'][record['id']]
            times = [key['time'] for bone in animation['bones'].values() for timeline in bone.values() for key in timeline]
            self.assertAlmostEqual(max(times), length * 1001 / 24000, places=6)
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
                        self.assertEqual(images[name + '.png'], (self.project / layer['image']['path']).read_bytes())
                        width, height = layer['image']['size']
                        for corner, local in zip(corners, ((0, 0), (width, 0), (width, height), (0, height))):
                            x, y = convert(transform_point(layer['world_matrix'], local))
                            self.assertAlmostEqual(corner[0], x - 16, places=3)
                            self.assertAlmostEqual(corner[1], 40 - y, places=3)

        self.assertNotIn('anatomical-right-leg', document['animations']['walk']['bones'])
        # Returning to the start is a cut after the last frame, not a movement during it.
        last, between = (spine_pose(document, 'nod', frame * 1001 / 24000) for frame in (5, 5.9))
        self.assertEqual(between, last)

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
            actor['components'] = [part for part in actor['components'] if part['id'] != 'badge']
        project = build_project(self.home / 'project', self.run_dir, change=change)
        self.assertEqual(self.command('--project', project, '--character', CHARACTER)[0], 0)
        document, report = self.read()
        self.assertEqual(self.features(report), {
            ('component', 'preserved'): 11, ('nearest-filter', 'unsupported'): 1, ('clip', 'preserved'): 7,
            ('static-component', 'approximated'): 1, ('component-mask', 'unsupported'): 1,
            ('full-frame-drawing', 'unsupported'): 1, ('actor-scale', 'approximated'): 1,
            ('loop-root-motion', 'approximated'): 1, ('playback-rules', 'unsupported'): 7, ('event', 'preserved'): 2,
            ('event-binding', 'unsupported'): 1, ('contact', 'unsupported'): 1})
        self.assertEqual(document['events'], {'step': {}, 'grab': {}})
        self.assertEqual([(event['name'], event['string']) for event in document['animations']['idle']['events']],
                         [('grab', 'attach'), ('step', 'marker')])
        self.assertAlmostEqual(document['animations']['idle']['events'][0]['time'], 2 * 1001 / 24000, places=6)
        self.assertEqual(report['production']['clips'][2],
                         {'clip': 'leave@1.0.0', 'animation': 'leave', 'mode': 'once', 'completion': 'exit', 'frames': 10})
        self.assertNotIn('badge', {name for item in document['animations'].values() for name in item['bones']})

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
            part('mouth', parent='torso', parent_anchor='top')(root, actor, records)
        for index, change in enumerate((reorder, rename, move)):
            with self.subTest(change.__name__):
                project = build_project(self.home / f'other-{index}', self.run_dir, change=change)
                self.rejects('SPINE_CHARACTER', '--project', project, '--character', CHARACTER)

    def test_animated_part_needs_an_approved_pivot(self):
        art = self.shared / 'art'
        annotation = json.loads((art / 'annotation.json').read_text(encoding='utf-8'))
        next(item for item in annotation['components'] if item['id'] == 'mouth')['pivot'] = None
        # Mask paths are relative to the annotation file.
        (art / 'no-pivot.json').write_text(json.dumps(annotation), encoding='utf-8')
        create_decomposition(art / 'source.png', self.home / 'run', annotations=art / 'no-pivot.json', origin='o', fixture=True)
        error = self.rejects('SPINE_PIVOT', '--project', self.project, '--character', CHARACTER, source=self.home / 'run')
        self.assertEqual(error['asset'], 'mouth')

    def test_drawing_of_another_costume_or_with_a_reserved_name(self):
        def costume(root, actor, records):
            actor['costumes'].append({'id': 'winter', 'differences': [], 'drawings': {}})
            next(item for item in actor['components'] if item['id'] == 'mouth')['drawings']['open']['costume'] = 'winter'
        self.rejects_project('SPINE_DRAWING', costume)

        def reserved(root, actor, records):
            drawings = next(item for item in actor['components'] if item['id'] == 'mouth')['drawings']
            drawings['con'] = drawings.pop('open')
            for record in records:
                for key in record['tracks'].get('mouth', {}).get('mouth', {}).get('drawing', {'keys': []})['keys']:
                    key['value'] = key['value'].replace('open', 'con')
        project = build_project(self.home / 'reserved', self.run_dir, change=reserved)
        self.rejects('SPINE_DRAWING', '--project', project, '--character', CHARACTER)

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
            'truncated': (lambda data, size: data[:-30], 'SPINE_PROJECT'),
            'other type': (lambda data, size: b'secret', 'SPINE_PROJECT')}
        for index, (name, (payload, code)) in enumerate(damaged.items()):
            with self.subTest(name):
                project = build_project(self.home / f'project-{index}', self.run_dir, change=drawing(payload))
                self.rejects(code, '--project', project, '--character', CHARACTER)
        project = build_project(self.home / 'project', self.run_dir)
        for payload in (b'{"secret": NaN}', b'{"secret": 1}', b'\xff', b'[' * 100000):
            (project / 'project.json').write_bytes(payload)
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


class ContractTests(SpineCase):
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
            yield 'missing slot', lambda d: d['slots'].pop()
            yield 'unknown bone', lambda d: d['animations']['idle']['bones'].update(secret={})
            yield 'unknown picture', lambda d: d['animations']['idle']['slots']['mouth']['attachment'][0].update(name='secret')
            yield 'unsorted keys', lambda d: d['animations']['idle']['bones']['head']['rotate'].reverse()
            yield 'unknown event', lambda d: d['events'].pop('step')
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


if __name__ == '__main__':
    unittest.main()
