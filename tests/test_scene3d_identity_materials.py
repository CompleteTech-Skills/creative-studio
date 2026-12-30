"""Identity material checks against actual evaluated Scene3D shot frames."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from lookdev_contracts import Registry, canonical_bytes
from lookdev_styles import bind_identity
from rig_errors import RigError
from scene3d_evaluate import evaluate_scene
from scene3d_example import build_example
from scene3d_materials import obj_material_bindings
from scene3d_identity_materials import check_identity_materials


ROOT = Path(__file__).resolve().parents[1]


class SceneIdentityMaterialTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.bundle = build_example(Path(self.temp.name) / 'project')
        self.asset = deepcopy(self.bundle['documents']['triangle.json'])
        self.asset['material_bindings'] = obj_material_bindings('triangle')
        self.asset['components'] = {'character-mesh': ['triangle']}
        self.character = {'id': 'hero', 'version': '1.0.0', 'sha256': 'a' * 64}
        self.materials = {}
        for name, color, roughness in (
                ('baseline', [0.2, 0.4, 0.6, 1.0], 0.24),
                ('rough', [0.2, 0.4, 0.6, 1.0], 0.88),
                ('swapped', [0.9, 0.1, 0.1, 1.0], 0.24),
                ('stale', [0.2, 0.4, 0.6, 1.0], 0.24)):
            resource = json.loads((ROOT / 'examples/lookdev-contracts/ceramic.json').read_text())
            resource['id'] = name
            resource['surface']['base_color'] = color
            resource['surface']['roughness'] = roughness
            self.materials[name] = resource
        self.registry = self.registry_with()
        self.refs = {name: self.registry.reference(name, '1.0.0') for name in self.materials}
        self.character_binding = bind_identity(self.registry, character=self.character,
            identity_sha256='b' * 64, slots={'skin': {
                'material': self.refs['baseline'],
                'targets': [{'object_id': 'triangle', 'slot_id': 'surface'}],
                'protected_fields': ['base_color']}})
        self.target = {'object_id': 'triangle', 'node_id': 'mesh', 'asset': self.asset,
                       'baseline_material': self.refs['baseline']}

    def registry_with(self, extra=()):
        entries = [(name + '.json', canonical_bytes(value)) for name, value in self.materials.items()]
        entries.extend(extra)
        return Registry(entries)

    def scene_frame(self, material=None, frame=7):
        shot = self.bundle['documents']['example-shot.json']
        shot['material_overrides'] = [] if material is None else [
            {'target': 'mesh', 'slot': 'surface', 'material': material}]
        return evaluate_scene(self.bundle, 'example-scene', 'example-shot', frame)

    def scene_pin(self, name):
        ref = self.refs[name]
        return {**ref, 'kind': 'material'}

    def check(self, frame, binding=None, target=None):
        return check_identity_materials(frame, self.character, [target or self.target],
                                        binding or self.character_binding, self.registry)

    def test_two_evaluated_shots_allow_roughness_and_report_protected_color_swap(self):
        before = canonical_bytes(self.materials['baseline'])
        allowed = self.check(self.scene_frame(self.scene_pin('rough')))
        self.assertEqual(allowed['frame'], 7)
        self.assertEqual(allowed['targets'][0]['status'], 'verified')
        self.assertEqual(allowed['targets'][0]['semantic'], 'skin')
        self.assertEqual(self.materials['baseline']['surface']['roughness'], 0.24)
        self.assertEqual(canonical_bytes(self.materials['baseline']), before)

        changed = self.check(self.scene_frame(self.scene_pin('swapped')))
        result = changed['targets'][0]
        self.assertEqual(result['status'], 'protected_change')
        self.assertEqual(result['semantic'], 'skin')
        self.assertEqual(result['slot_id'], 'surface')
        self.assertEqual(result['frame'], 7)
        self.assertEqual(result['baseline_material']['id'], 'baseline')
        self.assertEqual(result['resolved_material']['id'], 'swapped')

    def test_stale_instance_pin_is_rejected_and_missing_target_is_distinguished(self):
        stale = deepcopy(self.scene_pin('rough'))
        stale['sha256'] = 'f' * 64
        with self.assertRaises(RigError):
            self.check(self.scene_frame(stale))

        absent = dict(self.target, node_id='not-in-evaluated-frame')
        result = self.check(self.scene_frame(), target=absent)
        self.assertEqual(result['targets'][0]['status'], 'missing_target')

    def test_explicitly_unbound_slot_is_not_reported_as_verified(self):
        unbound = dict(self.target, object_id='different-object')
        result = self.check(self.scene_frame(), target=unbound)
        self.assertEqual(result['targets'][0]['status'], 'unbound')


if __name__ == '__main__':
    unittest.main()
