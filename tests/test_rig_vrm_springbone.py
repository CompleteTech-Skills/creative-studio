"""Offline contracts for the VRMC_springBone extension fragment."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vrm_springbone import build_springbone


class SpringBoneTests(unittest.TestCase):
    def test_rig_gates_keep_springbone_and_main_additions(self):
        from test_rig_gate import GROUPS
        for group, name in (('interoperability', 'test_rig_vrm_springbone.py'),
                            ('schema-math', 'test_rig_vrm_humanoid.py'),
                            ('animation-ik', 'test_rig_facial_idle.py')):
            with self.subTest(group=group, name=name):
                self.assertEqual(GROUPS[group].count(name), 1)

    def setUp(self):
        self.document = {"nodes": [
            {"children": [1, 4]}, {"children": [2]}, {"children": [3]}, {},
            {"children": [5]}, {},
        ]}
        self.colliders = [
            {"node": 0, "shape": {"sphere": {"offset": [0, 1, 0], "radius": 0.2}}},
            {"node": 1, "shape": {"capsule": {"offset": [0, 0, 0], "tail": [0, 1, 0], "radius": 0.1}}},
        ]
        self.groups = [{"name": "body", "colliders": [1, 0]}]
        joint = lambda n: {"node": n, "hitRadius": 0.01, "stiffness": 1.2,
                           "gravityPower": 0.3, "gravityDir": [0, -1, 0], "dragForce": 0.4}
        self.springs = [
            {"name": "tail", "joints": [joint(1), joint(3)], "colliderGroups": [0], "center": 0},
            {"name": "ear", "joints": [joint(4), joint(5)], "colliderGroups": [0]},
        ]

    def build(self):
        return build_springbone(self.document, self.colliders, self.groups, self.springs)

    def test_branching_round_trip_and_no_mutation(self):
        before = copy.deepcopy((self.document, self.colliders, self.groups, self.springs))
        result = json.loads(json.dumps(self.build(), allow_nan=False))
        self.assertEqual(result, {"specVersion": "1.0", "colliders": self.colliders,
                                  "colliderGroups": self.groups, "springs": self.springs})
        self.assertEqual(result['colliderGroups'][0]['colliders'], [1, 0])
        self.assertEqual([[j['node'] for j in s['joints']] for s in result['springs']], [[1, 3], [4, 5]])
        self.assertEqual([s['colliderGroups'] for s in result['springs']], [[0], [0]])
        self.assertEqual((self.document, self.colliders, self.groups, self.springs), before)
        result['colliders'][0]['shape']['sphere']['offset'][0] = 9
        self.assertEqual((self.document, self.colliders, self.groups, self.springs), before)

    def test_invalid_references_and_hierarchy(self):
        cases = [
            lambda: self.document['nodes'][3].update(children=[1]),
            lambda: self.springs[0]['joints'].reverse(),
            lambda: self.groups[0].update(colliders=[2]),
            lambda: self.springs[0].update(center=6),
            lambda: self.springs[0]['joints'][0].update(hitRadius=-1),
            lambda: self.springs[0].update(colliderGroups=[1]),
            lambda: self.colliders[0].update(node=True),
            lambda: self.document['nodes'][4].update(children=[2]),
        ]
        for change in cases:
            with self.subTest(change=change):
                self.setUp()
                change()
                with self.assertRaises(ValueError):
                    self.build()

    def test_invalid_physics_and_shapes(self):
        cases = [
            lambda: self.springs[0]['joints'][0].update(gravityDir=[0, 1]),
            lambda: self.springs[0]['joints'][0].update(stiffness=float('nan')),
            lambda: self.springs[0]['joints'][0].update(gravityPower=-0.1),
            lambda: self.springs[0]['joints'][0].update(dragForce=1.01),
            lambda: self.colliders[1]['shape']['capsule'].update(radius=-1),
            lambda: self.colliders[1]['shape']['capsule'].update(tail=[0, float('inf'), 0]),
            lambda: self.colliders[0]['shape'].update(capsule={}),
            lambda: self.springs[0].update(joints=[]),
        ]
        for change in cases:
            with self.subTest(change=change):
                self.setUp()
                change()
                with self.assertRaises(ValueError):
                    self.build()

    def test_spring_paths_must_not_overlap(self):
        self.document = {"nodes": [{"children": [1]}, {"children": [2]},
                                   {"children": [3]}, {}]}
        self.colliders = []
        self.groups = []
        for paths in (([0, 2], [2, 3]), ([0, 2], [1, 3]),
                      ([0, 3], [1]), ([1], [1])):
            for ordered in (paths, paths[::-1]):
                with self.subTest(paths=ordered):
                    self.springs = [{"joints": [{"node": n} for n in path]}
                                    for path in ordered]
                    with self.assertRaises(ValueError):
                        self.build()

    def test_center_must_be_own_root_or_uncontrolled_ancestor(self):
        for center in (0, 1):
            with self.subTest(valid_center=center):
                self.springs[0]['center'] = center
                self.build()
        for center in (2, 3, 4, 5):
            with self.subTest(invalid_center=center):
                self.springs[0]['center'] = center
                with self.assertRaises(ValueError):
                    self.build()

        # The center is an ancestor of the root but is controlled by the
        # other spring, or is a descendant of a node on that spring's path.
        self.document = {"nodes": [{"children": [1]}, {"children": [2]},
                                   {"children": [3]}, {"children": [4]}, {}]}
        self.colliders = []
        self.groups = []
        for other_path, center in (([0], 0), ([0], 1), ([0, 2], 1), ([0, 1], 2)):
            for reverse in (False, True):
                with self.subTest(other_path=other_path, center=center, reverse=reverse):
                    self.springs = [
                        {"joints": [{"node": 3}, {"node": 4}], "center": center},
                        {"joints": [{"node": n} for n in other_path]},
                    ]
                    if reverse:
                        self.springs.reverse()
                    with self.assertRaises(ValueError):
                        self.build()


if __name__ == '__main__':
    unittest.main()
