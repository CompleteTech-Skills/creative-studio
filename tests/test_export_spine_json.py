"""Setup-pose export checks using authored source-bound artwork."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

HAS_DEPS = all(importlib.util.find_spec(name) for name in ('PIL', 'jsonschema'))
if HAS_DEPS:
    from character_decomposition import create_decomposition
    from decomposition_fixtures import make_fixture, FIXTURE_ORIGIN
    from export_spine_json import export_spine_json


@unittest.skipUnless(HAS_DEPS, 'Pillow and jsonschema are needed for decomposition fixtures')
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

    def test_all_extensions_are_reported_with_their_values(self):
        output = self.root / 'spine'
        export_spine_json(self.run, output)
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
        export_spine_json(self.run, output)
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
            export_spine_json(self.run, self.root / 'bad-source')
        self.assertFalse((self.root / 'bad-source').exists())

    def test_dangling_destination_symlink_is_preserved(self):
        destination = self.root / 'spine-link'
        target = self.root / 'missing-target'
        try:
            destination.symlink_to(target, target_is_directory=True)
        except (OSError, NotImplementedError) as error:
            self.skipTest(f'directory symlinks unavailable: {error}')
        with self.assertRaises((ValueError, FileExistsError)):
            export_spine_json(self.run, destination)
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
                export_spine_json(self.run, destination)
        self.assertTrue(destination.is_dir())
        self.assertEqual(list(destination.iterdir()), [])
        self.assertEqual(list(self.root.glob('.spine-export-*')), [])

    def test_missing_parent_rejected(self):
        manifest_path = self.run / 'decomposition.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['components'][0]['parent_id'] = 'missing'
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            export_spine_json(self.run, self.root / 'bad-parent')
        self.assertFalse((self.root / 'bad-parent').exists())

    def _local_clip(self):
        import copy
        from production_contracts import load_project
        from production_fixture import build_fixture_project

        project = load_project(build_fixture_project(self.root / 'production'))
        clip = copy.deepcopy(project['clips']['idle-a@1.0.0'])
        clip['duration_frames'] = 13
        clip['root']['offset'] = {'interpolation': 'linear', 'keys': [
            {'frame': 0, 'value': [0, 0]}, {'frame': 13, 'value': [12, 24]}]}
        clip['displacement'] = [12, 24]
        clip['tracks'] = {
            'body': {
                'head': {
                    'offset': {'interpolation': 'linear', 'keys': [
                        {'frame': 0, 'value': [2, 4]}, {'frame': 12, 'value': [14, 10]}]},
                    'rotation': {'interpolation': 'linear', 'keys': [
                        {'frame': 0, 'value': 0}, {'frame': 12, 'value': 60}]},
                },
                'eyes': {
                    'rotation': {'interpolation': 'linear', 'keys': [
                        {'frame': 0, 'value': 0}, {'frame': 12, 'value': -30}]},
                },
            },
            'face': {'eyes': {'visible': {'interpolation': 'step', 'keys': [
                {'frame': 0, 'value': True}, {'frame': 6, 'value': False},
                {'frame': 9, 'value': True}]}}},
        }
        return clip

    def test_clip_export_matches_evaluator_for_nested_bones_and_step_visibility(self):
        from production_performance import evaluate_clip

        clip = self._local_clip()
        clip_path = self.root / 'local-clip.json'
        clip_path.write_text(json.dumps(clip))
        output = self.root / 'animated-spine'
        export_spine_json(self.run, output, clip=clip_path,
                          bindings={'head': 'head', 'eyes': 'eye'}, fps=24)
        data = json.loads((output / 'skeleton.json').read_text())
        self.assertEqual([slot['name'] for slot in data['slots']],
                         [part['id'] for part in sorted(self.manifest['components'],
                                                       key=lambda p: (p['z_index'], p['id']))])
        animation = data['animations'][clip['id']]
        bones = {bone['name']: bone for bone in data['bones']}
        self.assertEqual(bones['head']['parent'], 'torso')
        self.assertEqual(bones['eye']['parent'], 'head')

        # Spine times are seconds; query both keyed and intermediate production frames.
        def sample(keys, time, field):
            before = keys[0]
            for after in keys[1:]:
                if time <= after['time']:
                    if time == after['time']:
                        return after.get(field, after.get('angle'))
                    fraction = (time - before['time']) / (after['time'] - before['time'])
                    return before.get(field, before.get('angle')) + fraction * (after.get(field, after.get('angle')) - before.get(field, before.get('angle')))
                before = after
            return before.get(field, before.get('angle'))

        for frame in (0, 3, 6, 9, 12):
            state = evaluate_clip(clip, frame)
            t = frame / 24
            head = animation['bones']['head']
            eye = animation['bones']['eye']
            self.assertAlmostEqual(sample(head['translate'], t, 'x'), state['body']['head']['offset'][0])
            self.assertAlmostEqual(sample(head['translate'], t, 'y'), -state['body']['head']['offset'][1])
            self.assertAlmostEqual(sample(head['rotate'], t, 'angle'), -state['body']['head']['rotation'])
            self.assertAlmostEqual(sample(eye['rotate'], t, 'angle'), -state['body']['eyes']['rotation'])
        eye_slot = animation['slots']['eye']['attachment']
        def visible_at(frame):
            t = frame / 24
            key = eye_slot[0]
            for following in eye_slot[1:]:
                if t < following['time']:
                    break
                key = following
            return key['name'] is not None
        for frame in (0, 3, 6, 9, 12):
            state = evaluate_clip(clip, frame)
            self.assertEqual(visible_at(frame), state['face']['eyes']['visible'])
        self.assertEqual([(k['time'], k['name']) for k in eye_slot],
                         [(0, 'eye'), (6 / 24, None), (9 / 24, 'eye')])
        self.assertEqual(eye_slot[1]['curve'], 'stepped')
        root = animation['bones']['root']['translate']
        self.assertEqual([(key['time'], key['x'], key['y']) for key in root],
                         [(0, 0, 0), (13 / 24, 12, -24)])

    def test_clip_export_rejects_unknown_and_unbound_components(self):
        clip = self._local_clip()
        with self.assertRaisesRegex(ValueError, 'unknown'):
            export_spine_json(self.run, self.root / 'unknown-binding', clip=clip,
                              bindings={'head': 'missing', 'eyes': 'eye'}, fps=24)
        self.assertFalse((self.root / 'unknown-binding').exists())
        with self.assertRaisesRegex(ValueError, 'explicit binding'):
            export_spine_json(self.run, self.root / 'missing-binding', clip=clip,
                              bindings={'head': 'head'}, fps=24)
        self.assertFalse((self.root / 'missing-binding').exists())


    def test_root_only_clip_does_not_require_component_bindings(self):
        clip = self._local_clip()
        clip['tracks'] = {}
        path = self.root / 'root-only.json'
        path.write_text(json.dumps(clip))
        output = self.root / 'root-only-export'
        export_spine_json(self.run, output, clip=path, bindings={}, fps=24)
        animation = json.loads((output / 'skeleton.json').read_text())['animations'][clip['id']]
        self.assertEqual([key['time'] for key in animation['bones']['root']['translate']], [0, 13 / 24])

    def test_clip_export_reports_unavailable_drawing_and_keeps_setup_only_contract(self):
        clip = self._local_clip()
        clip['tracks']['face']['eyes']['drawing'] = {'interpolation': 'step', 'keys': [
            {'frame': 0, 'value': 'default'}, {'frame': 6, 'value': 'unavailable-eye'}]}
        clip['full_frames'] = [{'start_frame': 2, 'end_frame': 3,
            'image': {'path': 'missing-frame.png', 'sha256': '0' * 64, 'size': [1, 1],
                      'provenance': {'kind': 'fixture', 'fixture': True, 'origin': 'synthetic test'}},
            'pivot': [0, 0], 'viewpoint': 'front'}]
        output = self.root / 'drawing-loss'
        export_spine_json(self.run, output, clip=clip,
                          bindings={'head': 'head', 'eyes': 'eye'}, fps=24)
        losses = json.loads((output / 'loss_report.json').read_text())['losses']
        self.assertTrue(any(row['kind'] == 'unsupported-drawing-substitution' and
                            row['component'] == 'eye' for row in losses))
        self.assertTrue(any(row['kind'] == 'missing-artwork' for row in losses))
        slot_keys = json.loads((output / 'skeleton.json').read_text())['animations'][clip['id']]['slots']['eye']['attachment']
        self.assertEqual([(row['time'], row['name']) for row in slot_keys],
                         [(0, 'eye'), (6 / 24, None), (9 / 24, 'eye')])
        setup = self.root / 'setup-only-after-clip'
        export_spine_json(self.run, setup)
        setup_data = json.loads((setup / 'skeleton.json').read_text())
        self.assertEqual(setup_data['animations'], {})
        self.assertEqual(list(self.root.glob('.spine-export-*')), [])
