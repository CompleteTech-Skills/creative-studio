"""Node viewer IK travel agrees with the native solver's explicit carried pole."""
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from rig_ik import carried_pole, solve_ik
from rig_math import qmatrix
from rig_skeleton import evaluate_fk, neutral_pose, skeleton_from_heads


class RigViewerIKTravelTests(unittest.TestCase):
    def test_viewer_matches_native_with_carried_pole(self):
        node = shutil.which('node')
        if not node:
            self.skipTest('Node.js is unavailable')
        script = Path(__file__).with_name('rig_viewer_ik_travel.mjs')
        if not script.is_file():
            self.fail('Node viewer IK travel test module is missing')
        scenarios = [
            self.scenario('rest', [0, 0, 0], [0, 0, 0, 1], False, 3),
            self.scenario('ten meters', [0, 0, 10], [0, 0, 0, 1], False, 3),
            self.scenario('turned', [0, 0, 10], [0, math.sin(.43), 0, math.cos(.43)], False, 3),
            self.scenario('skeleton root limb', [0, 0, 10], [0, math.sin(.43), 0, math.cos(.43)], True, 3),
            self.scenario('transformed viewer model', [0, 0, 10],
                          [0, math.sin(.43), 0, math.cos(.43)], False, 3,
                          model_frame={'translation': [4., -2., 3.],
                                       'rotation': [0., 0., math.sin(.31), math.cos(.31)]}),
        ]
        native = {}
        for scenario in scenarios:
            skeleton, pose, chain, goal = self.native_case(scenario)
            scenario['boneTransforms'] = [
                {'id': bone['id'], 'translation': bone['rest']['translation'],
                 'rotation': bone['rest']['rotation'], 'scale': bone['rest']['scale']}
                for bone in skeleton['bones']]
            expected_pose = solve_ik(skeleton, pose, chain, goal,
                                     pole=carried_pole(skeleton, pose, chain)).pose
            frames = evaluate_fk(skeleton, expected_pose)
            root_world = frames['b0'][:3, 3]
            inverse = qmatrix(scenario['root']['currentRotation']).T
            elbow_id, end_id = chain['bones'][1:]
            elbow = inverse @ (frames[elbow_id][:3, 3] - root_world)
            endpoint = inverse @ (frames[end_id][:3, 3] - root_world)
            native[scenario['name']] = (elbow, endpoint)
        completed = subprocess.run([node, str(script)], input=json.dumps({'scenarios': scenarios}),
                                   capture_output=True, text=True, check=False, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        observed = {row['name']: row for row in json.loads(completed.stdout)['results']}
        for scenario in scenarios:
            actual = observed[scenario['name']]
            elbow, endpoint = native[scenario['name']]
            np.testing.assert_allclose(actual['elbowRelative'], elbow, atol=2e-4, rtol=0,
                                       err_msg=scenario['name'] + ' elbow')
            np.testing.assert_allclose(actual['endRelative'], endpoint, atol=2e-4, rtol=0,
                                       err_msg=scenario['name'] + ' endpoint')
            self.assertEqual(len(actual['runs']), scenario['repeat'])
            for run in actual['runs'][1:]:
                np.testing.assert_allclose(run['elbowRelative'], actual['elbowRelative'], atol=1e-8, rtol=0)

    @staticmethod
    def scenario(name, current_position, current_rotation, starts_at_root, repeat, model_frame=None):
        return {'name': name,
                'root': {'restPosition': [0., 0., 0.], 'restRotation': [0., 0., 0., 1.],
                         'currentPosition': current_position, 'currentRotation': current_rotation},
                'modelFrame': model_frame or {'translation': [0., 0., 0.], 'rotation': [0., 0., 0., 1.]},
                'chainRootOffset': [0., 1.1, .2], 'lengths': [1.0, .85],
                'pole': [.7, 1.8, .4], 'targetRelative': [1.25, .45, .1],
                'startsAtSkeletonRoot': starts_at_root, 'repeat': repeat}

    @staticmethod
    def native_case(scenario):
        root_start = scenario['startsAtSkeletonRoot']
        offset = scenario['chainRootOffset']
        l1, l2 = scenario['lengths']
        if root_start:
            heads = [[0, 0, 0], [l1, 0, 0], [l1 + l2, 0, 0]]
            ids = ['b0', 'b1', 'b2']
        else:
            heads = [[0, 0, 0], offset, [offset[0] + l1, offset[1], offset[2]],
                     [offset[0] + l1 + l2, offset[1], offset[2]]]
            ids = ['b0', 'b1', 'b2', 'b3']
        bones = [dict(id=bone_id, role='joint', parent=ids[i-1] if i else None,
                      head=head, tail=[head[0]+1., head[1], head[2]], deform=True)
                 for i, (bone_id, head) in enumerate(zip(ids, heads))]
        skeleton = skeleton_from_heads(bones, source='procedural-fixture',
                                       reference='viewer travel parity', confidence=1.)
        root = next(b for b in skeleton['bones'] if b['id'] == 'b0')
        root['rest']['translation'] = scenario['root']['restPosition']
        root['rest']['rotation'] = scenario['root']['restRotation']
        pose = neutral_pose(skeleton)
        current_position = np.asarray(scenario['root']['currentPosition'])
        current_rotation = scenario['root']['currentRotation']
        pose['bones']['b0'] = {'translation': current_position.tolist(), 'rotation': current_rotation}
        chain = {'schema_version': 1, 'id': 'test-chain',
                 'bones': ids[:3] if root_start else ids[1:], 'pole': scenario['pole'],
                 'solver': 'two-bone', 'iterations': 1, 'tolerance': 1e-8}
        goal = current_position + qmatrix(current_rotation) @ np.asarray(scenario['targetRelative'])
        return skeleton, pose, chain, goal


if __name__ == '__main__':
    unittest.main()
