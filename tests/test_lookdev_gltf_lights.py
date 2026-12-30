"""Contract tests for exporting pinned LookDev light rigs to glTF JSON."""
import copy
import hashlib
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from lookdev_contracts import Registry, canonical_bytes
from lookdev_gltf_lights import export_lighting_rig
from rig_errors import RigError


def common(kind, identifier):
    return dict(schema_version=1, kind=kind, id=identifier, version='1.0.0', dependencies=[],
                provenance=dict(origin='procedural-fixture', tool='lookdev-gltf-tests',
                created_at='2026-10-23T00:00:00Z', source_hashes=[], attribution='Self-authored test fixture',
                license=dict(identifier='CC0-1.0', source='self-authored')), validation_status='unvalidated', capabilities=[])

def policy():
    return dict(strict=True, allow_approximations=False, required_features=[], fallback='reject')

def reference(value):
    return dict(id=value['id'], version=value['version'], kind=value['kind'], path=value['id']+'.json',
                sha256=hashlib.sha256(canonical_bytes(value)).hexdigest())

def make_light(identifier, kind='point', **updates):
    result = dict(**common('light3d', identifier), transform={'translation_meters': [0, 2, 1], 'rotation_xyzw': [0, 0, 0, 1]},
                  color={'value': [1, 0.9, 0.8], 'encoding': 'linear-srgb'},
                  intensity={'value': 100, 'unit': 'candela'}, radius_meters=0.1, casts_shadow=True, render_policy=policy())
    result.update(id=identifier, type=kind,
                  transform={'translation_meters': [1, 2, 3], 'rotation_xyzw': [0, 0, 0, 1]},
                  color={'value': [0.2, 0.4, 0.8], 'encoding': 'linear-srgb'},
                  intensity={'value': 25, 'unit': 'candela' if kind in ('point', 'spot') else 'lux'},
                  casts_shadow=True, render_policy=policy())
    if kind in ('point', 'spot'):
        result['radius_meters'] = 0.15
    if kind == 'directional':
        result.pop('radius_meters', None)
    if kind == 'spot':
        result.update(spot_inner_radians=0.25, spot_outer_radians=0.6)
    if kind == 'area':
        result.pop('radius_meters', None)
        result.update(area_size_meters=[1, 2], intensity={'value': 100, 'unit': 'watt'})
    if kind == 'environment':
        result.pop('radius_meters', None)
        result.update(intensity={'value': 1, 'unit': 'watt-per-square-meter'},
                      environment={'id': 'env', 'version': '1.0.0', 'kind': 'texture3d',
                                   'path': 'env.json', 'sha256': 'a' * 64})
        result['dependencies'] = [result['environment']]
    result.update(updates)
    return result


def registry_for(lights, rig_policy=None):
    payloads = {}
    extra_entries = []
    for lamp in lights:
        if lamp['type'] == 'environment':
            source = b'env-test-bytes'
            texture = dict(**common('texture3d', 'env'), file={'path': 'textures/env.bin',
                'sha256': hashlib.sha256(source).hexdigest(), 'bytes': len(source)}, role='environment',
                encoding='srgb', width=1, height=1, channels=3, bit_depth=8, wrap='repeat',
                filter='linear', normal_orientation='not-applicable')
            lamp['environment'] = reference(texture)
            lamp['dependencies'] = [lamp['environment']]
            extra_entries.append(('env.json', canonical_bytes(texture)))
            payloads['textures/env.bin'] = source
    # Mutations above happen before the exact bytes and pins are generated.
    unique_lights = {lamp['id']: lamp for lamp in lights}
    entries = [(lamp['id'] + '.json', canonical_bytes(lamp)) for lamp in unique_lights.values()]
    entries.extend(extra_entries)
    refs = [reference(lamp) for lamp in lights]
    rig = dict(**common('lighting-rig3d', 'rig'), lights=refs,
               render_policy=rig_policy or policy())
    rig['dependencies'] = list({(ref['id'], ref['version']): ref for ref in refs}.values())
    entries.append(('rig.json', canonical_bytes(rig)))
    return Registry(entries, payloads=payloads), reference(rig)


class LookdevGltfLightsTests(unittest.TestCase):
    def test_mixed_rig_emits_supported_lights_and_reports_losses(self):
        registry, rig = registry_for([make_light('point'), make_light('spot', 'spot'),
                                      make_light('area', 'area'), make_light('environment', 'environment')])
        exported = export_lighting_rig(registry, rig)
        doc, sidecar = (json.loads(json.dumps(exported[key])) for key in ('gltf', 'sidecar'))
        self.assertEqual(doc['extensionsUsed'], ['KHR_lights_punctual'])
        self.assertEqual(len(doc['extensions']['KHR_lights_punctual']['lights']), 2)
        self.assertEqual([node['extensions']['KHR_lights_punctual']['light'] for node in doc['nodes']], [0, 1])
        self.assertEqual({loss['type'] for loss in sidecar['unsupported_lights']}, {'area', 'environment'})
        self.assertTrue(all(any('shadow settings' in item for item in loss['items'])
                            for loss in sidecar['losses']))
        self.assertEqual(sidecar['source_rig']['sha256'], rig['sha256'])

    def test_repeated_resource_reference_reuses_gltf_light_index(self):
        lamp = make_light('reused')
        registry, rig = registry_for([lamp, lamp])
        doc = export_lighting_rig(registry, rig)['gltf']
        self.assertEqual(len(doc['extensions']['KHR_lights_punctual']['lights']), 1)
        self.assertEqual([node['extensions']['KHR_lights_punctual']['light'] for node in doc['nodes']], [0, 0])

    def test_rotated_directional_light_preserves_quaternion_and_values(self):
        q = [0, 0, 2**-0.5, 2**-0.5]
        lamp = make_light('sun', 'directional', transform={'translation_meters': [4, 5, 6], 'rotation_xyzw': q},
                          intensity={'value': 1234, 'unit': 'lux'})
        registry, rig = registry_for([lamp])
        doc = export_lighting_rig(registry, rig)['gltf']
        self.assertEqual(doc['nodes'][0]['rotation'], q)
        self.assertEqual(doc['nodes'][0]['translation'], [4, 5, 6])
        glight = doc['extensions']['KHR_lights_punctual']['lights'][0]
        self.assertEqual(glight['intensity'], 1234)
        self.assertEqual(glight['color'], [0.2, 0.4, 0.8])

    def test_spot_cone_limit_is_inclusive_and_over_limit_is_rejected(self):
        lamp = make_light('edge', 'spot', spot_inner_radians=0.2, spot_outer_radians=3.141592653589793 / 2)
        registry, rig = registry_for([lamp])
        self.assertEqual(export_lighting_rig(registry, rig)['gltf']['extensions']['KHR_lights_punctual']['lights'][0]['spot']['outerConeAngle'], lamp['spot_outer_radians'])
        invalid = make_light('bad', 'spot', spot_inner_radians=0.2, spot_outer_radians=1.571)
        registry, rig = registry_for([invalid])
        with self.assertRaises(RigError):
            export_lighting_rig(registry, rig)

    def test_non_linear_color_encoding_and_required_unsupported_feature_fail(self):
        registry, rig = registry_for([make_light('encoded', color={'value': [0.5, 0.5, 0.5], 'encoding': 'srgb'})])
        color = export_lighting_rig(registry, rig)['gltf']['extensions']['KHR_lights_punctual']['lights'][0]['color']
        self.assertAlmostEqual(color[0], 0.21404114048223255)
        p = policy(); p['required_features'] = ['light-area']
        registry, rig = registry_for([make_light('area-required', 'area')], p)
        with self.assertRaises(RigError):
            export_lighting_rig(registry, rig)

    def test_missing_pin_and_no_exportable_lights_are_actionable_errors(self):
        registry, rig = registry_for([make_light('missing')])
        broken = copy.deepcopy(rig); broken['sha256'] = '0' * 64
        with self.assertRaises(RigError):
            export_lighting_rig(registry, broken)
        registry, rig = registry_for([make_light('only-area', 'area')])
        with self.assertRaises(RigError) as caught:
            export_lighting_rig(registry, rig)
        self.assertIn('Add a point, spot or directional', str(caught.exception))

    def test_export_json_and_sidecar_can_be_read_independently(self):
        registry, rig = registry_for([make_light('readable', 'spot')])
        exported = export_lighting_rig(registry, rig)
        with tempfile.TemporaryDirectory() as directory:
            gp = pathlib.Path(directory) / 'rig.gltf'
            sp = pathlib.Path(directory) / 'rig.losses.json'
            gp.write_text(json.dumps(exported['gltf']), encoding='utf-8')
            sp.write_text(json.dumps(exported['sidecar']), encoding='utf-8')
            doc, sidecar = json.loads(gp.read_text()), json.loads(sp.read_text())
        self.assertEqual(doc['nodes'][0]['extensions']['KHR_lights_punctual']['light'], 0)
        self.assertIn('source_rig', sidecar)


if __name__ == '__main__':
    unittest.main()
