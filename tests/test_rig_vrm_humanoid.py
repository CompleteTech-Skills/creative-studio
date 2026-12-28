import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_templates import load_rig_template
from vrm_humanoid import resolve_human_bones


class HumanoidMappingTests(unittest.TestCase):
    def setUp(self):
        self.template = load_rig_template('humanoid')
        bones = self.template['bones']
        # Reverse the exported order to ensure indices are never inferred from it.
        self.indices = {bone['id']: i for i, bone in enumerate(reversed(bones))}
        self.nodes = [{} for _ in bones]
        for bone in bones:
            if bone['parent'] is not None:
                self.nodes[self.indices[bone['parent']]].setdefault('children', []).append(self.indices[bone['id']])

    def test_installed_template_and_reordered_nodes(self):
        result = resolve_human_bones(self.template, self.indices, self.nodes)
        for role, bone in [('hips', 'pelvis'), ('leftHand', 'hand.left'),
                           ('rightToes', 'toe.right'), ('leftEye', 'eye.left'),
                           ('jaw', 'jaw'), ('leftThumbMetacarpal', 'thumb.1.left'),
                           ('rightLittleDistal', 'pinky.3.right')]:
            self.assertEqual(result[role], {'node': self.indices[bone]})
        self.assertEqual(len(result), 54)

    def test_missing_head_and_optional_roles(self):
        missing = dict(self.indices)
        del missing['head']
        with self.assertRaisesRegex(ValueError, 'head'):
            resolve_human_bones(self.template, missing, self.nodes)
        optional = {k: v for k, v in self.indices.items() if not (k.startswith(('thumb.', 'eye.', 'toe.')) or k == 'jaw')}
        result = resolve_human_bones(self.template, optional, self.nodes)
        self.assertNotIn('leftEye', result)
        self.assertNotIn('leftThumbMetacarpal', result)
        self.assertIn('leftHand', result)

    def test_duplicate_role_and_node_ownership(self):
        template = copy.deepcopy(self.template)
        duplicate = copy.deepcopy(next(b for b in template['bones'] if b['role'] == 'hand.left'))
        duplicate['id'] = 'other-hand'
        template['bones'].append(duplicate)
        with self.assertRaisesRegex(ValueError, 'leftHand'):
            resolve_human_bones(template, self.indices, self.nodes)
        indices = dict(self.indices)
        indices['hand.right'] = indices['hand.left']
        with self.assertRaisesRegex(ValueError, 'hand.left.*hand.right|hand.right.*hand.left'):
            resolve_human_bones(self.template, indices, self.nodes)

    def test_invalid_index_and_parent_relationship(self):
        for value in (-1, len(self.nodes), True, '1'):
            indices = dict(self.indices, head=value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'head'):
                resolve_human_bones(self.template, indices, self.nodes)
        nodes = copy.deepcopy(self.nodes)
        nodes[self.indices['forearm.left']]['children'].remove(self.indices['hand.left'])
        nodes[self.indices['forearm.right']].setdefault('children', []).append(self.indices['hand.left'])
        with self.assertRaisesRegex(ValueError, 'leftHand'):
            resolve_human_bones(self.template, self.indices, nodes)

    def test_helpers_between_mapped_nodes(self):
        nodes = copy.deepcopy(self.nodes)
        parent, child = self.indices['forearm.left'], self.indices['hand.left']
        nodes[parent]['children'].remove(child)
        nodes[parent]['children'].append(len(nodes))
        nodes.append({'children': [child]})
        self.assertEqual(resolve_human_bones(self.template, self.indices, nodes)['leftHand'], {'node': child})

    def test_optional_bones_with_required_parents(self):
        cases = []
        for side in ('left', 'right'):
            for finger, label, segments in (
                ('thumb', 'Thumb', ('Metacarpal', 'Proximal', 'Distal')),
                *[(finger, label, ('Proximal', 'Intermediate', 'Distal'))
                  for finger, label in (('index', 'Index'), ('middle', 'Middle'),
                                        ('ring', 'Ring'), ('pinky', 'Little'))],
            ):
                for number in (1, 2):
                    cases.append((f'{finger}.{number}.{side}',
                                  side + label + segments[number],
                                  side + label + segments[number - 1]))
        for bone_id, child, parent in cases:
            indices = dict(self.indices)
            del indices[bone_id]
            with self.subTest(child=child, parent=parent):
                with self.assertRaisesRegex(ValueError, f'{child}.*{parent}'):
                    resolve_human_bones(self.template, indices, self.nodes)

    def test_optional_neck_and_upper_body_omissions(self):
        template = copy.deepcopy(self.template)
        template['bones'].append({'id': 'upper-chest', 'role': 'upper-chest'})
        nodes = copy.deepcopy(self.nodes)
        chest = nodes[self.indices['chest']]
        nodes.append({'children': chest.get('children', [])})
        chest['children'] = [len(nodes) - 1]
        all_indices = dict(self.indices, **{'upper-chest': len(nodes) - 1})
        self.assertIn('upperChest', resolve_human_bones(template, all_indices, nodes))
        missing_chest = dict(all_indices)
        del missing_chest['chest']
        with self.assertRaisesRegex(ValueError, 'upperChest.*chest'):
            resolve_human_bones(template, missing_chest, nodes)
        for omitted in (('neck',), ('upper-chest',), ('chest', 'upper-chest', 'neck')):
            indices = {key: value for key, value in all_indices.items() if key not in omitted}
            with self.subTest(omitted=omitted):
                self.assertIn('head', resolve_human_bones(template, indices, nodes))


if __name__ == '__main__':
    unittest.main()
