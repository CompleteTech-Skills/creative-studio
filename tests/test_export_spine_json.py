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
