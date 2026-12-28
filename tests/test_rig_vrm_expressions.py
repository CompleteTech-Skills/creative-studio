from copy import deepcopy
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from vrm_expressions import export_expressions


def control(morphs, **settings):
    return dict(schema_version=1, morphs=morphs, bones={}, incompatible=[], **settings)


def inventory():
    return {'nodes': [{'mesh': 0}, {'mesh': 1}], 'meshes': [
        {'extras': {'targetNames': ['blink', 'mouth']}, 'primitives': [
            {'targets': [{}, {}]}, {'targets': [{}, {}]}]},
        {'extras': {'targetNames': ['mouth', 'blink']}, 'primitives': [
            {'targets': [{}, {}]}]}]}


class VrmExpressionsTests(unittest.TestCase):
    def setUp(self):
        self.gltf = inventory()
        self.owners = {'face': 0, 'teeth': 1}

    def test_presets_custom_qualified_and_shared_targets(self):
        controls = {'blink': control({'blink': 1.4}, isBinary=True, overrideBlink='block',
                                     overrideLookAt='blend', overrideMouth='none'),
                    'viseme-E': control({'face::mouth': .7}),
                    'cheekPuff': control({'teeth::mouth': -.2})}
        before = deepcopy(self.gltf)
        out = export_expressions(controls, self.gltf, self.owners)
        self.assertEqual(out['preset']['blink']['morphTargetBinds'], [
            {'node': 0, 'index': 0, 'weight': 1.0},
            {'node': 1, 'index': 1, 'weight': 1.0}])
        self.assertEqual(out['preset']['blink']['isBinary'], True)
        self.assertEqual(out['preset']['blink']['overrideBlink'], 'block')
        self.assertEqual(out['preset']['blink']['overrideLookAt'], 'blend')
        self.assertEqual(out['preset']['blink']['overrideMouth'], 'none')
        self.assertEqual(out['preset']['ee']['morphTargetBinds'][0], {'node': 0, 'index': 1, 'weight': .7})
        self.assertEqual(out['custom']['cheekPuff']['morphTargetBinds'][0]['weight'], 0.)
        self.assertEqual(self.gltf, before)

    def test_supported_viseme_names_and_neutral(self):
        controls = {name: control({'face::mouth': .5}) for name in
                    ('viseme-aa', 'viseme-ih', 'viseme-ou', 'viseme-E', 'viseme-oh')}
        controls['neutral'] = control({})
        result = export_expressions(controls, self.gltf, self.owners)
        self.assertEqual(set(result['preset']), {'aa', 'ih', 'ou', 'ee', 'oh', 'neutral'})
        self.assertEqual(result['preset']['neutral'], {})

    def test_overlapping_morphs_sum_before_clamping_in_either_order(self):
        for shared, qualified, face_weight, teeth_weight in (
                (.3, .2, .5, .3), (.8, .5, 1., .8),
                (.8, -.5, .3, .8), (-.8, .5, 0., 0.)):
            pairs = [('mouth', shared), ('face::mouth', qualified)]
            for entries in (pairs, list(reversed(pairs))):
                with self.subTest(entries=entries):
                    result = export_expressions({'happy': control(dict(entries))},
                                                self.gltf, self.owners)
                    binds = result['preset']['happy']['morphTargetBinds']
                    self.assertEqual(len(binds), 2)
                    weights = {(b['node'], b['index']): b['weight'] for b in binds}
                    self.assertEqual(set(weights), {(0, 1), (1, 0)})
                    self.assertAlmostEqual(weights[(0, 1)], face_weight)
                    self.assertAlmostEqual(weights[(1, 0)], teeth_weight)

    def test_missing_or_ambiguous_targets(self):
        for target in ('unknown', 'face::unknown', 'missing::blink'):
            with self.subTest(target=target), self.assertRaises(ValueError):
                export_expressions({'blink': control({target: 1})}, self.gltf, self.owners)
        self.gltf['meshes'][0]['extras']['targetNames'] = ['blink', 'blink']
        with self.assertRaises(ValueError):
            export_expressions({'blink': control({'face::blink': 1})}, self.gltf, self.owners)

    def test_every_primitive_and_node_ownership_checked(self):
        self.gltf['meshes'][0]['primitives'][1]['targets'].pop()
        with self.assertRaises(ValueError):
            export_expressions({'blink': control({'face::mouth': 1})}, self.gltf, self.owners)
        self.gltf = inventory()
        self.gltf['nodes'][0]['mesh'] = 1
        with self.assertRaises(ValueError):
            export_expressions({'blink': control({'face::blink': 1})}, self.gltf, self.owners)
        self.gltf = inventory()
        self.gltf['nodes'].append({'mesh': 0})
        with self.assertRaises(ValueError):
            export_expressions({'blink': control({'face::blink': 1})}, self.gltf, self.owners)

    def test_bad_weights_and_bone_controls_rejected(self):
        for weight in (float('nan'), float('inf'), True, '1'):
            with self.subTest(weight=weight), self.assertRaises(ValueError):
                export_expressions({'blink': control({'blink': weight})}, self.gltf, self.owners)
        item = control({})
        item['bones'] = {'jaw': {'rotation': [0, 0, 0, 1]}}
        with self.assertRaises(ValueError):
            export_expressions({'jaw': item}, self.gltf, self.owners)

    def test_alias_collision_and_invalid_options_rejected(self):
        with self.assertRaises(ValueError):
            export_expressions({'viseme-E': control({'blink': 1}), 'ee': control({'blink': 1})}, self.gltf, self.owners)
        for setting in ({'isBinary': 1}, {'overrideMouth': 'invalid'}):
            with self.subTest(setting=setting), self.assertRaises(ValueError):
                export_expressions({'blink': control({'blink': 1}, **setting)}, self.gltf, self.owners)
