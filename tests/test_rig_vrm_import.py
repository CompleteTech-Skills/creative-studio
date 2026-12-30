import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vrm_humanoid import resolve_human_bones
from vrm_import import extract_humanoid, extract_expressions
from vrm_expressions import export_expressions


class VrmImportTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / 'rig-templates'
        template = json.loads((root / 'humanoid.json').read_text())
        template['bones'] = json.loads((root / 'custom.json').read_text())['bones'] + template['bones']
        bones = template['bones']
        self.indices = {bone['id']: i for i, bone in enumerate(reversed(bones))}
        self.nodes = [{} for _ in bones]
        for bone in bones:
            if bone['parent'] is not None:
                self.nodes[self.indices[bone['parent']]].setdefault('children', []).append(self.indices[bone['id']])
        self.modern = resolve_human_bones(template, self.indices, self.nodes)

    def document(self, modern=True):
        if modern:
            ext = {'VRMC_vrm': {'humanoid': {'humanBones': copy.deepcopy(self.modern)}}}
        else:
            def legacy_name(name):
                for side in ('left', 'right'):
                    if name.startswith(side + 'Thumb'):
                        if name.endswith('Metacarpal'):
                            return name.replace('Metacarpal', 'Proximal')
                        if name.endswith('Proximal'):
                            return name.replace('Proximal', 'Intermediate')
                return name
            ext = {'VRM': {'humanoid': {'humanBones': [
                {'bone': legacy_name(name), 'node': value['node']} for name, value in self.modern.items()]}}}
        return {'nodes': copy.deepcopy(self.nodes), 'extensions': ext}

    def test_equivalent_versions_and_roundtrip_without_mutation(self):
        docs = [self.document(), self.document(False)]
        before = copy.deepcopy(docs)
        results = [extract_humanoid(doc) for doc in docs]
        self.assertEqual(results[0], results[1])
        roles, unsupported = results[0]
        self.assertEqual(unsupported, [])
        for role in ('pelvis', 'hand.left', 'thumb.1.left', 'thumb.2.left', 'thumb.3.right', 'pinky.3.right'):
            self.assertEqual(roles[role], self.indices[role])
        self.assertEqual(len(roles), len(self.modern))
        self.assertEqual(docs, before)

    def test_unsupported_names_are_reported(self):
        for modern in (True, False):
            doc = self.document(modern)
            bones = doc['extensions']['VRMC_vrm' if modern else 'VRM']['humanoid']['humanBones']
            doc['nodes'].append({})
            if modern:
                bones['futureBone'] = {'node': len(doc['nodes']) - 1}
            else:
                bones.append({'bone': 'futureBone', 'node': len(doc['nodes']) - 1})
            self.assertEqual(extract_humanoid(doc)[1], ['futureBone'])

    def test_conflicts_duplicates_indices_and_missing(self):
        doc = self.document()
        doc['extensions'].update(self.document(False)['extensions'])
        with self.assertRaisesRegex(ValueError, 'extension'):
            extract_humanoid(doc)
        doc = self.document(False)
        bones = doc['extensions']['VRM']['humanoid']['humanBones']
        bones.append(copy.deepcopy(bones[0]))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            extract_humanoid(doc)
        for modern in (True, False):
            for value in (-1, len(self.nodes), True, '0', None):
                doc = self.document(modern)
                bones = doc['extensions']['VRMC_vrm' if modern else 'VRM']['humanoid']['humanBones']
                if modern:
                    bones['hips']['node'] = value
                else:
                    next(b for b in bones if b['bone'] == 'hips')['node'] = value
                with self.subTest(modern=modern, value=value), self.assertRaisesRegex(ValueError, 'node'):
                    extract_humanoid(doc)
            doc = self.document(modern)
            bones = doc['extensions']['VRMC_vrm' if modern else 'VRM']['humanoid']['humanBones']
            if modern:
                bones['head']['node'] = bones['hips']['node']
            else:
                next(b for b in bones if b['bone'] == 'head')['node'] = next(b for b in bones if b['bone'] == 'hips')['node']
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                extract_humanoid(doc)
            doc = self.document(modern)
            bones = doc['extensions']['VRMC_vrm' if modern else 'VRM']['humanoid']['humanBones']
            if modern:
                del bones['head']
            else:
                bones[:] = [b for b in bones if b['bone'] != 'head']
            with self.assertRaisesRegex(ValueError, 'head'):
                extract_humanoid(doc)

    def test_malformed_documents_rejected(self):
        for doc in ({}, {'nodes': [], 'extensions': {}},
                    {'nodes': [], 'extensions': {'VRM': {'humanoid': {'humanBones': {}}}}},
                    {'nodes': [], 'extensions': {'VRMC_vrm': {'humanoid': {'humanBones': []}}}}):
            with self.subTest(doc=doc), self.assertRaises(ValueError):
                extract_humanoid(doc)

    def expression_gltf(self):
        return {
            'nodes': [{'mesh': 0}, {'mesh': 1}, {'mesh': 2}],
            'meshes': [
                {'extras': {'targetNames': ['blink', 'mouth']},
                 'primitives': [{'targets': [{}, {}]}]},
                {'extras': {'targetNames': ['mouth', 'blink']},
                 'primitives': [{'targets': [{}, {}]}]},
                {'extras': {'targetNames': ['smile']},
                 'primitives': [{'targets': [{}]}]},
            ],
        }

    def test_expression_roundtrip_preserves_qualified_mesh_names(self):
        gltf = self.expression_gltf()
        mesh_ids = {'face': 0, 'teeth': 1, 'brow': 2}
        authored = {
            'viseme-E': {'schema_version': 1, 'morphs': {'face::mouth': .7},
                         'bones': {}, 'incompatible': []},
            'cheekPuff': {'schema_version': 1, 'morphs': {'brow::smile': .4},
                          'bones': {}, 'incompatible': []},
        }
        exported = export_expressions(authored, gltf, mesh_ids)
        before = copy.deepcopy((gltf, exported))
        controls, losses = extract_expressions(gltf | {'extensions': {'VRMC_vrm': {'expressions': exported}}}, mesh_ids)
        self.assertEqual(losses, [])
        self.assertEqual(controls['ee']['morphs'], {'face::mouth': .7})
        self.assertEqual(controls['cheekPuff']['morphs'], {'brow::smile': .4})
        self.assertEqual((gltf, exported), before)

    def test_legacy_vowel_percentage_and_custom_control(self):
        gltf = self.expression_gltf()
        gltf['extensions'] = {'VRM': {'blendShapeMaster': {'blendShapeGroups': [
            {'name': 'E', 'presetName': 'e', 'binds': [{'mesh': 0, 'index': 1, 'weight': 70}]},
            {'name': 'cheekPuff', 'presetName': 'unknown', 'binds': [{'mesh': 2, 'index': 0, 'weight': 25}]},
        ]}}}
        controls, losses = extract_expressions(gltf, {'face': 0, 'teeth': 1, 'brow': 2})
        self.assertEqual(controls['ee']['morphs'], {'face::mouth': .7})
        self.assertEqual(controls['cheekPuff']['morphs'], {'brow::smile': .25})
        self.assertEqual(losses, [])

    def test_shared_meshes_are_qualified_and_unsupported_behavior_is_reported(self):
        gltf = self.expression_gltf()
        gltf['extensions'] = {'VRMC_vrm': {'expressions': {'preset': {
            'blink': {'isBinary': True, 'overrideMouth': 'block',
                      'materialColorBinds': [{'material': 0}], 'morphTargetBinds': [
                {'node': 0, 'index': 0, 'weight': 1},
                {'node': 1, 'index': 1, 'weight': .5},
            ]}}, 'custom': {}}}}
        controls, losses = extract_expressions(gltf, {'face': 0, 'teeth': 1, 'brow': 2})
        self.assertEqual(controls['blink']['morphs'], {'face::blink': 1., 'teeth::blink': .5})
        self.assertNotIn('isBinary', controls['blink'])
        self.assertNotIn('overrideMouth', controls['blink'])
        self.assertTrue(any('isBinary' in str(loss) for loss in losses))
        self.assertTrue(any('overrideMouth' in str(loss) for loss in losses))
        self.assertTrue(any('material binds are unsupported' in str(loss) for loss in losses))

        ambiguous, ambiguous_losses = extract_expressions(gltf, {'face': 0, 'faceAlias': 0, 'teeth': 1, 'brow': 2})
        self.assertEqual(ambiguous['blink']['morphs'], {'teeth::blink': .5})
        self.assertTrue(any('mesh 0 has no unique native mesh mapping' in str(loss)
                            for loss in ambiguous_losses))

    def test_bad_target_indices_weights_and_duplicate_bindings_are_reported(self):
        cases = (
            ({'node': 0, 'index': 8, 'weight': .5}, 'missing'),
            ({'node': 9, 'index': 0, 'weight': .5}, 'node'),
            ({'node': 0, 'index': 0, 'weight': 1.1}, 'weight'),
            ({'node': 0, 'index': 0, 'weight': True}, 'weight'),
            ({'node': 0, 'index': 0, 'weight': float('nan')}, 'weight'),
        )
        for bind, expected_loss in cases:
            gltf = self.expression_gltf()
            gltf['extensions'] = {'VRMC_vrm': {'expressions': {'preset': {
                'blink': {'morphTargetBinds': [bind]}}, 'custom': {}}}}
            before = copy.deepcopy(gltf)
            controls, losses = extract_expressions(gltf, {'face': 0, 'teeth': 1, 'brow': 2})
            with self.subTest(bind=bind):
                self.assertNotIn('blink', controls)
                self.assertTrue(any(expected_loss in str(loss).lower() for loss in losses))
                self.assertEqual(gltf, before)
        gltf['extensions'] = {'VRMC_vrm': {'expressions': {'preset': {
            'blink': {'morphTargetBinds': [
                {'node': 0, 'index': 0, 'weight': .8},
                {'node': 0, 'index': 0, 'weight': .7},
            ]}}, 'custom': {}}}}
        before = copy.deepcopy(gltf)
        controls, losses = extract_expressions(gltf, {'face': 0, 'teeth': 1, 'brow': 2})
        self.assertEqual(controls['blink']['morphs'], {'face::blink': 1.})
        self.assertTrue(any('duplicate' in str(loss).lower() for loss in losses))
        self.assertEqual(gltf, before)

    def test_missing_target_name_is_loss_without_face_retargeting(self):
        gltf = self.expression_gltf()
        gltf['extensions'] = {'VRMC_vrm': {'expressions': {'preset': {
            'blink': {'morphTargetBinds': [{'node': 0, 'index': 0, 'weight': .5}]}}, 'custom': {}}}}
        gltf['meshes'][0]['extras']['targetNames'] = []
        before = copy.deepcopy(gltf)
        controls, losses = extract_expressions(gltf, {'face': 0, 'teeth': 1, 'brow': 2})
        self.assertNotIn('blink', controls)
        self.assertTrue(any('no usable target name' in str(loss) for loss in losses))
        self.assertEqual(gltf, before)


if __name__ == '__main__':
    unittest.main()
