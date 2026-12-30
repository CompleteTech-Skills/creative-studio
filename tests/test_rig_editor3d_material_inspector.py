"""Editor3D LookDev inspection and candidate editing boundary tests."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from editor3d_material_inspector import create_candidate, inspect_material
from lookdev_contracts import Registry, canonical_bytes
from rig_errors import RigError

ROOT = Path(__file__).resolve().parents[1]
LOOKDEV = ROOT / 'examples/lookdev-contracts'
FEATURES = {'metallic-roughness', 'texture-slots'}


def resource(name):
    return json.loads((LOOKDEV / name).read_text(encoding='utf-8'))


def native_reference(value, path):
    payload = canonical_bytes(value)
    return dict(owner='lookdev', native_kind=value['kind'], id=value['id'],
                version=value['version'], file=dict(path=path,
                media_type='application/json', bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest()))


class Editor3DMaterialInspectorTests(unittest.TestCase):
    def pin(self, value, path):
        (self.root / path).write_bytes(canonical_bytes(value))
        return native_reference(value, path)

    def setUp(self):
        super().setUp()
        self.root_context = tempfile.TemporaryDirectory()
        self.addCleanup(self.root_context.cleanup)
        self.root = Path(self.root_context.name)
        self.base = resource('ceramic.json')
        self.instance = resource('blue-coat.json')
        self.texture = resource('albedo.json')
        self.texture_bytes = (LOOKDEV / 'textures/albedo.png').read_bytes()
        self.entries = [(name, canonical_bytes(value)) for name, value in (
            ('ceramic.json', self.base), ('blue-coat.json', self.instance),
            ('albedo.json', self.texture), ('graph.json', resource('graph.json')),
            ('wet-coat.json', resource('wet-coat.json')))]
        self.payloads = {'textures/albedo.png': self.texture_bytes}
        self.registry = Registry(self.entries, payloads=self.payloads)

    def test_inspection_resolves_actual_base_and_inherited_material(self):
        base = inspect_material(self.pin(self.base, 'ceramic.json'), self.root,
                                self.registry, FEATURES)
        inherited = inspect_material(self.pin(self.instance, 'blue-coat.json'), self.root,
                                     self.registry, FEATURES)
        self.assertEqual(base['effective']['surface']['roughness'], 0.24)
        self.assertEqual(inherited['effective']['surface']['roughness'], 0.8)
        self.assertEqual(inherited['inherited']['base_material']['id'], 'ceramic')
        self.assertIn('roughness', inherited['editable'])
        self.assertEqual(inherited['effective']['texture_slots'], {})

    def test_candidate_is_separate_validated_and_roundtrips_through_registry(self):
        pin = self.pin(self.instance, 'blue-coat.json')
        result = create_candidate(pin, self.root, self.registry, self.entries, self.payloads,
                                  {'roughness': 0.35, 'metallic': 0.2,
                                   'base_color': [0.8, 0.2, 0.1, 1]}, FEATURES)
        candidate_registry = result['registry']
        candidate_ref = result['reference']
        self.assertEqual(self.registry.effective_material(self.registry.reference('blue-coat', '1.0.0'))['surface']['roughness'], 0.8)
        self.assertEqual(candidate_registry.effective_material(candidate_ref)['surface']['roughness'], 0.35)
        self.assertEqual(result['before']['surface']['roughness'], 0.8)
        self.assertEqual(result['after']['surface']['metallic'], 0.2)
        self.assertEqual(candidate_registry.effective_material(candidate_ref), result['after'])

    def test_assigned_texture_slots_are_reported_and_untouched_slots_survive(self):
        # Existing texture assignment is part of the material's actual source.
        base = deepcopy(self.base)
        base['texture_slots'] = {'base_color': dict(
            texture=self.registry.reference('albedo', '1.0.0'), texcoord=0,
            channels='rgb', scale=[1, 1, 1], offset=[0, 0, 0],
            rotation_radians=0, strength=1)}
        base['dependencies'] = [self.registry.reference('albedo', '1.0.0')]
        entries = [('ceramic.json', canonical_bytes(base)), self.entries[2]]
        registry = Registry(entries, payloads=self.payloads)
        pin = self.pin(base, 'ceramic.json')
        view = inspect_material(pin, self.root, registry, FEATURES)
        self.assertEqual(view['effective']['texture_slots']['base_color']['texture']['id'], 'albedo')
        result = create_candidate(pin, self.root, registry, entries, self.payloads,
                                  {'roughness': 0.4}, FEATURES)
        self.assertEqual(result['after']['texture_slots'],
                         view['effective']['texture_slots'])

    def test_invalid_values_wrong_texture_roles_graphs_and_stale_pins_fail(self):
        pin = self.pin(self.base, 'ceramic.json')
        for edits in ({'roughness': -0.1}, {'metallic': True},
                      {'base_color': [0.2, 0.3]}, {'unknown': 0}):
            with self.subTest(edits=edits), self.assertRaises(RigError):
                create_candidate(pin, self.root, self.registry, self.entries, self.payloads,
                                 edits, FEATURES)
        stale = deepcopy(pin)
        stale['file']['sha256'] = '0' * 64
        with self.assertRaises(RigError):
            inspect_material(stale, self.root, self.registry, FEATURES)
        # A structurally valid material graph has no scalar edit support.
        variant = resource('wet-coat.json')
        variant_pin = self.pin(variant, 'wet-coat.json')
        with self.assertRaises(RigError):
            create_candidate(variant_pin, self.root, self.registry, self.entries, self.payloads,
                             {'roughness': 0.3}, FEATURES)

    def test_compatible_texture_selection_and_wrong_role_rejection(self):
        pin = self.pin(self.base, 'ceramic.json')
        albedo = self.registry.reference('albedo', '1.0.0')
        result = create_candidate(pin, self.root, self.registry, self.entries,
                                  self.payloads,
                                  {'texture_slots': {'base_color': albedo}}, FEATURES)
        self.assertEqual(result['after']['texture_slots']['base_color']['texture'], albedo)

        roughness = deepcopy(self.texture)
        roughness['id'] = 'roughness-map'
        roughness['role'] = 'roughness'
        roughness['encoding'] = 'data'
        roughness['file']['path'] = 'textures/roughness.png'
        roughness['file']['sha256'] = hashlib.sha256(self.texture_bytes).hexdigest()
        roughness['file']['bytes'] = len(self.texture_bytes)
        rough_ref = dict(id=roughness['id'], version=roughness['version'],
                         kind=roughness['kind'], path='roughness-map.json',
                         sha256=hashlib.sha256(canonical_bytes(roughness)).hexdigest())
        entries = self.entries + [('roughness-map.json', canonical_bytes(roughness))]
        payloads = dict(self.payloads, **{'textures/roughness.png': self.texture_bytes})
        wrong_registry = Registry(entries, payloads=payloads)
        with self.assertRaises(RigError):
            create_candidate(pin, self.root, wrong_registry, entries, payloads,
                             {'texture_slots': {'base_color': rough_ref}}, FEATURES)

    def test_changed_texture_bytes_are_not_admitted_as_the_existing_reference(self):
        altered = bytes([self.texture_bytes[0] ^ 1]) + self.texture_bytes[1:]
        with self.assertRaises(RigError):
            Registry(self.entries, payloads={'textures/albedo.png': altered})


if __name__ == '__main__':
    unittest.main()
