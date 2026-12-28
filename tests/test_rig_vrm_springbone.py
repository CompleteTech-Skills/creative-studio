"""Offline contracts for the VRMC_springBone extension fragment."""
import copy
import json
import unittest

from scripts.vrm_springbone import build_springbone


class SpringBoneTests(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
