"""Godot 4 scene export checks against verified decomposition packages."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

HAS_DEPS = all(importlib.util.find_spec(name) for name in ('PIL', 'jsonschema'))
if HAS_DEPS:
    from character_decomposition import create_decomposition
    from decomposition_fixtures import make_fixture, FIXTURE_ORIGIN
    from export_godot_cutout import export_godot_cutout


def node_sections(scene):
    """Map node names to their Godot text resource sections."""
    chunks = re.split(r'(?=\n\[node )', '\n' + scene)
    return {re.search(r'name="([^"]+)"', chunk).group(1): chunk.strip()
            for chunk in chunks if chunk.startswith('\n[node ')}


@unittest.skipUnless(HAS_DEPS, 'Pillow and jsonschema are needed for decomposition fixtures')
class GodotCutoutExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture = make_fixture(self.root / 'art', 'creature')
        annotation = json.loads(fixture.annotation.read_text())
        pivots = {'torso': [62.5, 68], 'head': [38, 49.5], 'eye': [22, 43]}
        by_id = {part['id']: part for part in annotation['components']}
        for ident, pivot in pivots.items():
            by_id[ident]['pivot'] = pivot
        # Nested hierarchy and equal depths make a branch-local z ordering fail.
        by_id['head']['parent_id'] = 'torso'
        by_id['eye']['parent_id'] = 'head'
        for part in annotation['components']:
            part['z_index'] = 7
        fixture.annotation.write_text(json.dumps(annotation))
        self.run = self.root / 'run'
        self.manifest = create_decomposition(fixture.source, self.run, annotations=fixture.annotation,
                                             origin=FIXTURE_ORIGIN, fixture=True)

    def test_scene_resources_hierarchy_transforms_order_and_images(self):
        output = self.root / 'godot'
        export_godot_cutout(self.run, output)
        scene_path = output / 'cutout.tscn'
        scene = scene_path.read_text()
        self.assertRegex(scene, r'^\[gd_scene .*format=3\]')
        resources = re.findall(r'^\[ext_resource type="Texture2D" path="res://images/([^\"]+)" id="([^\"]+)"\]$', scene, re.M)
        self.assertEqual(len(resources), len(self.manifest['components']))
        self.assertEqual(len({resource_id for _, resource_id in resources}), len(resources))
        self.assertEqual(len({path for path, _ in resources}), len(resources))
        nodes = node_sections(scene)
        self.assertIn('root', nodes)
        for ident in ('torso', 'head', 'eye'):
            self.assertIn(ident, nodes)
            self.assertIn('type="Bone2D"', nodes[ident])
        self.assertIn('parent="torso"', nodes['head'])
        self.assertIn('parent="torso/head"', nodes['eye'])

        parts = {part['id']: part for part in self.manifest['components']}
        height = self.manifest['canvas']['height']
        world = {}
        for ident in ('torso', 'head', 'eye'):
            section = nodes[ident]
            parent = parts[ident]['parent_id']
            pos = re.search(r'^position = Vector2\(([-+\d.eE]+), ([-+\d.eE]+)\)$', section, re.M)
            self.assertIsNotNone(pos, section)
            x, y = map(float, pos.groups())
            pivot = parts[ident]['pivot']
            parent_world = world.get(parent, (0, 0))
            world[ident] = (parent_world[0] + x, parent_world[1] + y)
            self.assertAlmostEqual(world[ident][0], pivot[0])
            self.assertAlmostEqual(world[ident][1], pivot[1])

        for ident, part in parts.items():
            x0, y0, x1, y1 = part['bbox']
            pivot = part['pivot'] or [(x0 + x1) / 2, (y0 + y1) / 2]
            world.setdefault(ident, tuple(pivot))

        for ident, part in parts.items():
            sprite_name = ident + '_sprite'
            self.assertIn(sprite_name, nodes)
            sprite = nodes[sprite_name]
            self.assertIn('type="Sprite2D"', sprite)
            x0, y0, x1, y1 = part['bbox']
            offset = re.search(r'^position = Vector2\(([-+\d.eE]+), ([-+\d.eE]+)\)$', sprite, re.M)
            self.assertIsNotNone(offset)
            sx, sy = map(float, offset.groups())
            pivot = part['pivot'] or [(x0 + x1) / 2, (y0 + y1) / 2]
            self.assertAlmostEqual(world[ident][0] + sx - (x1 - x0) / 2, x0)
            self.assertAlmostEqual(world[ident][1] + sy - (y1 - y0) / 2, y0)
            texture_id = re.search(r'^texture = ExtResource\("([^\"]+)"\)$', sprite, re.M).group(1)
            exported = next(path for path, rid in resources if rid == texture_id)
            target = output / 'images' / exported
            self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), part['asset']['sha256'])

        # Tied source depths are resolved deterministically by component ID.
        by_z = []
        for ident, section in nodes.items():
            if ident.endswith('_sprite'):
                z = re.search(r'^z_index = (-?\d+)$', section, re.M)
                by_z.append((int(z.group(1)), ident.removesuffix('_sprite')))
        self.assertEqual([name for _, name in sorted(by_z)], sorted(parts))

    def test_missing_pivot_uses_crop_center(self):
        annotation_path = self.run / self.manifest['annotation']['path']
        annotation = json.loads(annotation_path.read_text())
        part = next(p for p in annotation['components'] if p['id'] == 'eye')
        part['pivot'] = None
        annotation_path.write_text(json.dumps(annotation))
        # Package validation binds annotation bytes, so regenerate from the authored source.
        fixture = make_fixture(self.root / 'art-fallback', 'creature')
        source_annotation = json.loads(fixture.annotation.read_text())
        source_part = next(p for p in source_annotation['components'] if p['id'] == 'eye')
        source_part['pivot'] = None
        fixture.annotation.write_text(json.dumps(source_annotation))
        run = self.root / 'fallback-run'
        manifest = create_decomposition(fixture.source, run, annotations=fixture.annotation,
                                        origin=FIXTURE_ORIGIN, fixture=True)
        output = self.root / 'fallback-godot'
        export_godot_cutout(run, output)
        nodes = node_sections((output / 'cutout.tscn').read_text())
        eye = next(p for p in manifest['components'] if p['id'] == 'eye')
        x0, y0, x1, y1 = eye['bbox']
        parent = next(p for p in manifest['components'] if p['id'] == eye['parent_id'])
        parent_pivot = parent['pivot'] or [(parent['bbox'][0] + parent['bbox'][2]) / 2,
                                           (parent['bbox'][1] + parent['bbox'][3]) / 2]
        match = re.search(r'^position = Vector2\(([-+\d.eE]+), ([-+\d.eE]+)\)$', nodes['eye'], re.M)
        self.assertAlmostEqual(float(match.group(1)), (x0 + x1) / 2 - parent_pivot[0])
        self.assertAlmostEqual(float(match.group(2)), (y0 + y1) / 2 - parent_pivot[1])

    def test_malformed_hierarchy_and_occupied_destination_rejected(self):
        manifest_path = self.run / 'decomposition.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['components'][0]['parent_id'] = 'missing-parent'
        manifest_path.write_text(json.dumps(manifest))
        destination = self.root / 'bad'
        with self.assertRaises(ValueError):
            export_godot_cutout(self.run, destination)
        self.assertFalse(destination.exists())

        valid_run = self.root / 'run'
        occupied = self.root / 'occupied'
        occupied.mkdir()
        marker = occupied / 'keep.txt'
        marker.write_text('preserve')
        with self.assertRaises((ValueError, FileExistsError)):
            export_godot_cutout(valid_run, occupied)
        self.assertEqual(marker.read_text(), 'preserve')
        self.assertEqual(list(self.root.glob('.godot-cutout-*')), [])


if __name__ == '__main__':
    unittest.main()
