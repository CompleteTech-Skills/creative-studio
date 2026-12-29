import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vrm_humanoid import resolve_human_bones
from vrm_import import extract_humanoid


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


if __name__ == '__main__':
    unittest.main()
