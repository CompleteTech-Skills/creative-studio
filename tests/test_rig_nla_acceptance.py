"""Sampled NLA layers and multi-clip glTF round-trip acceptance."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import sys

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))

from rig_animation import blend_poses, clip_from_poses, evaluate_animation
from rig_gltf import export_gltf, read_gltf
from rig_math import qinverse, qmatrix, qmul
from rig_skeleton import evaluate_fk
from rig_models import load_rig
from nla_evaluator import compose_rotation


ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / 'examples' / 'rig-3d' / 'humanoid'


def reference_slerp(start, end, weight):
    """Small test-side SLERP reference, independent of rig_math.slerp."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    start /= np.linalg.norm(start)
    end /= np.linalg.norm(end)
    dot = float(np.dot(start, end))
    if dot < 0:
        end = -end
        dot = -dot
    dot = float(np.clip(dot, -1., 1.))
    if dot > .9995:
        result = start + weight * (end - start)
        return result / np.linalg.norm(result)
    angle = np.arccos(dot)
    return (np.sin((1 - weight) * angle) * start + np.sin(weight * angle) * end) / np.sin(angle)


class SampledNlaAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = load_rig(DEMO, verify_source=False)
        cls.clips = {name: next(clip for clip in cls.rig.clips.values() if clip['id'] == name)
                     for name in ('walk', 'wave', 'crouch')}

    def test_sampled_walk_crouch_and_additive_wave_roundtrip(self):
        rig = self.rig
        times = (0.0, 0.5, 1.0)
        walk = self.clips['walk']
        wave = self.clips['wave']
        crouch = self.clips['crouch']
        base_reference = evaluate_animation(rig, 'neutral', 0.0, _validated=True)['pose']
        composite_poses = []
        waved_bones = set()
        for time in times:
            locomotion = evaluate_animation(rig, walk, time, _validated=True)['pose']
            crouched = evaluate_animation(rig, crouch, time, _validated=True)['pose']
            under = blend_poses(rig, locomotion, crouched, 0.35)
            root_id = rig.skeleton['root']
            root_bone = next(bone for bone in rig.skeleton['bones'] if bone['id'] == root_id)
            root_rest = np.asarray(root_bone['rest']['translation'])
            walk_root = np.asarray(locomotion['bones'].get(root_id, {}).get('translation', root_rest))
            crouch_root = np.asarray(crouched['bones'].get(root_id, {}).get('translation', root_rest))
            expected_root = walk_root * .65 + crouch_root * .35
            np.testing.assert_allclose(under['bones'][root_id]['translation'], expected_root, atol=1e-7, rtol=0)

            blend_rotations = 0
            for bone in rig.skeleton['bones']:
                if not bone['role'].startswith(('thigh.', 'shin.', 'foot.', 'spine.')):
                    continue
                bone_id = bone['id']
                walk_q = locomotion['bones'].get(bone_id, {}).get('rotation', bone['rest']['rotation'])
                crouch_q = crouched['bones'].get(bone_id, {}).get('rotation', bone['rest']['rotation'])
                if np.allclose(qmatrix(walk_q), qmatrix(crouch_q), atol=1e-7, rtol=0):
                    continue
                expected_q = reference_slerp(walk_q, crouch_q, .35)
                under_q = under['bones'].get(bone_id, {}).get('rotation', bone['rest']['rotation'])
                np.testing.assert_allclose(qmatrix(under_q), qmatrix(expected_q), atol=1e-6, rtol=0)
                self.assertFalse(np.allclose(qmatrix(under_q), qmatrix(walk_q), atol=1e-7, rtol=0))
                self.assertFalse(np.allclose(qmatrix(under_q), qmatrix(crouch_q), atol=1e-7, rtol=0))
                blend_rotations += 1
            self.assertGreater(blend_rotations, 0)
            gesture = evaluate_animation(rig, wave, time, _validated=True)['pose']
            result = deepcopy(under)
            for bone, sampled in gesture['bones'].items():
                role = next(b['role'] for b in rig.skeleton['bones'] if b['id'] == bone)
                if not (role.endswith('.right') and role.startswith((
                        'upper-arm.', 'forearm.', 'hand.', 'thumb.', 'index.', 'middle.', 'ring.', 'little.', 'pinky.'))):
                    continue
                base_q = base_reference['bones'].get(bone, {}).get('rotation',
                            next(b['rest']['rotation'] for b in rig.skeleton['bones'] if b['id'] == bone))
                edited_q = sampled.get('rotation', base_q)
                under_q = under['bones'].get(bone, {}).get('rotation',
                            next(b['rest']['rotation'] for b in rig.skeleton['bones'] if b['id'] == bone))
                waved_bones.add(bone)
                result['bones'].setdefault(bone, {})['rotation'] = compose_rotation(
                    under_q, edited_q, 1.0, 'ADD', base=base_q).tolist()
                expected = qmul(under_q, qmul(qinverse(base_q), edited_q))
                np.testing.assert_allclose(qmatrix(result['bones'][bone]['rotation']), qmatrix(expected), atol=1e-6)
                np.testing.assert_allclose(qmatrix(compose_rotation(under_q, edited_q, 0.0, 'ADD', base=base_q)),
                                           qmatrix(under_q), atol=1e-7)
            for bone in rig.skeleton['bones']:
                if bone['role'].startswith(('root', 'pelvis', 'hip.', 'thigh.', 'shin.', 'leg.', 'foot.', 'toe.')):
                    bone_id = bone['id']
                    for path in ('translation', 'rotation', 'scale'):
                        before = under['bones'].get(bone_id, {}).get(path, bone['rest'][path])
                        after = result['bones'].get(bone_id, {}).get(path, bone['rest'][path])
                        np.testing.assert_allclose(after, before, atol=1e-7, rtol=0)
            composite_poses.append(result)

        self.assertTrue(waved_bones)
        active_contact = next(contact for contact in crouch['contacts'] if contact['start'] < contact['end'])
        planted_time = (active_contact['start'] + active_contact['end']) / 2
        planted = evaluate_animation(rig, crouch, planted_time, _validated=True)
        report = next(item for item in planted['contacts'] if item['id'] == active_contact['id'])
        self.assertTrue(report['reachable'])
        chain = next(item for item in rig.manifest['controllers']['ik'] if item['id'] == active_contact['chain'])
        foot_id = chain['bones'][-1]
        planted_world = evaluate_fk(rig.skeleton, planted['pose'])[foot_id]
        foot_position = planted_world[:3, 3]
        world_foot_error = float(np.linalg.norm(foot_position - np.asarray(active_contact['target'])))
        self.assertLess(world_foot_error, 0.001)

        composite = clip_from_poses(rig, 'sampled-composite', list(times), composite_poses)
        original_clips = rig.clips
        rig.clips = {'walk-source': dict(walk, id='walk-source'), 'sampled-composite': composite}
        try:
            with tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / 'sampled.glb'
                export_gltf(rig, destination, bake=False)
                document = read_gltf(destination)
                animations = {animation['name']: animation for animation in document.json['animations']}
                self.assertEqual(set(animations), {'walk-source', 'sampled-composite'})
                nodes = document.json['nodes']
                for name, expected_clip in (('walk-source', rig.clips['walk-source']),
                                             ('sampled-composite', composite)):
                    animation = animations[name]
                    self.assertTrue(animation['channels'])
                    for track in expected_clip['tracks']:
                        match = next(channel for channel in animation['channels']
                                     if nodes[channel['target']['node']]['name'] == track['target']
                                     and channel['target']['path'] == track['path'])
                        sampler = animation['samplers'][match['sampler']]
                        input_values = document.accessor(sampler['input'])
                        np.testing.assert_allclose(input_values[:, 0], track['times'], atol=1e-6, rtol=0)
                        values = document.accessor(sampler['output'])
                        expected = np.asarray(track['values'])
                        if track['path'] == 'rotation':
                            dots = np.abs(np.sum(values * expected, axis=1))
                            np.testing.assert_allclose(dots, 1.0, atol=2e-5, rtol=0)
                        else:
                            np.testing.assert_allclose(values, expected, atol=2e-5, rtol=0)
        finally:
            rig.clips = original_clips


if __name__ == '__main__':
    unittest.main()
