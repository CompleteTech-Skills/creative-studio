"""Evaluated parent-relative pose continuity across a cut."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuity_pose_delta import compare_pose_delta
from rig_math import qmul


REPO = Path(__file__).resolve().parents[1]
RIG_SOURCE = REPO / 'examples' / 'rig-3d' / 'humanoid'


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class PoseDeltaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        base = Path(self.temp.name)
        self.out_root, self.in_root = base / 'outgoing', base / 'incoming'
        shutil.copytree(RIG_SOURCE, self.out_root)
        shutil.copytree(RIG_SOURCE, self.in_root)
        self.out_skeleton = json.loads((self.out_root / 'rig.json').read_text(encoding='utf-8'))['skeleton']
        self.correspondence = [b['id'] for b in self.out_skeleton['bones']]
        self.out_state = self._state('out', 'terminal', [0, 0, 0])
        self.in_state = self._state('in', 'after', [12, -4, 3])

    def tearDown(self):
        self.temp.cleanup()

    def _state(self, label, boundary, translation):
        pose = {'schema_version': 1, 'kind': 'hatch-3d-pose', 'id': f'{label}-pose',
                'rig_version': self.out_skeleton['version'], 'bones': {}, 'morphs': {}}
        raw = json.dumps(pose, sort_keys=True, separators=(',', ':')).encode()
        root = self.out_root if label == 'out' else self.in_root
        path = f'{label}-pose.json'
        (root / path).write_bytes(raw)
        pointer = {'id': 'source', 'version': '1.0.0', 'path': 'source.json',
                   'sha256': '0' * 64, 'kind': 'native-animation'}
        query = {'project_revision': pointer, 'world_id': 'world', 'timeline_id': 'timeline',
                 'branch_id': 'main', 'story_time': {'numerator': 1, 'denominator': 1},
                 'presentation_time': {'numerator': 1, 'denominator': 1}, 'boundary': boundary}
        return {'schema_version': '1.0.0', 'kind': 'continuity-animation-state', 'entity_id': 'actor',
                'query': query, 'animation': pointer,
                'pose': {'id': f'{label}-pose', 'version': '1.0.0', 'path': path,
                         'sha256': digest(raw), 'kind': 'hatch-3d-pose'},
                'phase': {'numerator': 0, 'denominator': 1}, 'velocity': [0, 0, 0], 'contacts': [],
                'root_transform': {'translation': translation, 'rotation': [0, 0, 0, 1], 'scale': [1, 1, 1]}}

    def compare(self):
        return compare_pose_delta(self.out_state, self.in_state, self.out_root, self.in_root,
                                  self.correspondence)

    def _rewrite_pose(self, root, state, bones):
        path = root / state['pose']['path']
        pose = json.loads(path.read_text(encoding='utf-8'))
        pose['bones'] = bones
        raw = json.dumps(pose, sort_keys=True, separators=(',', ':')).encode()
        path.write_bytes(raw)
        updated = dict(state)
        updated['pose'] = dict(state['pose'], sha256=digest(raw))
        return updated

    def test_relocated_root_keeps_parent_relative_pose_continuous(self):
        result = self.compare()
        self.assertTrue(result['compatible'])
        self.assertEqual(result['status'], 'measured')
        self.assertEqual(result['worst_joint']['angle_rad'], 0)
        self.assertEqual(result['worst_joint']['position_m'], 0)

    def test_quaternion_sign_flip_is_the_same_rotation(self):
        bone = self.correspondence[-1]
        self.out_state = self._rewrite_pose(self.out_root, self.out_state, {bone: {'rotation': [0, 0, 0, 1]}})
        self.in_state = self._rewrite_pose(self.in_root, self.in_state, {bone: {'rotation': [0, 0, 0, -1]}})
        result = self.compare()
        self.assertAlmostEqual(result['worst_joint']['angle_rad'], 0, places=10)

    def test_elbow_delta_reports_radians_and_meters(self):
        forearm = next((b for b in self.out_skeleton['bones'] if 'forearm' in b['role'].lower()), None)
        elbow = forearm['id'] if forearm else None
        self.assertIsNotNone(elbow, 'fixture should expose a forearm joint')
        delta = [0.382683432365, 0, 0, 0.923879532511]
        changed_rotation = qmul(forearm['rest']['rotation'], delta).tolist()
        self.in_state = self._rewrite_pose(self.in_root, self.in_state,
                                           {elbow: {'rotation': changed_rotation}})
        result = self.compare()
        self.assertEqual(result['worst_joint']['bone'], elbow)
        self.assertAlmostEqual(result['worst_joint']['angle_rad'], 0.785398163397, places=8)
        self.assertGreaterEqual(result['worst_joint']['position_m'], 0)

    def test_incomplete_correspondence_is_reported(self):
        self.correspondence = self.correspondence[:-1]
        result = self.compare()
        self.assertTrue(result['incomplete_correspondence'])
        self.assertGreater(result['missing_bones'], 0)

    def test_missing_bone_is_reported(self):
        self.correspondence = self.correspondence + ['not-in-either-rig']
        result = self.compare()
        self.assertTrue(result['incomplete_correspondence'])
        self.assertIn('not-in-either-rig', result['missing_bone_ids'])

    def test_incompatible_skeletons_withhold_measurements(self):
        data = json.loads((self.in_root / 'rig.json').read_text(encoding='utf-8'))
        data['skeleton']['version'] = '9.0.0'
        (self.in_root / 'rig.json').write_text(json.dumps(data), encoding='utf-8')
        result = self.compare()
        self.assertFalse(result['compatible'])
        self.assertIsNone(result['worst_joint'])
        self.assertEqual(result['status'], 'incompatible')

    def test_stale_pose_reference_is_rejected(self):
        (self.out_root / self.out_state['pose']['path']).write_text('{"changed":true}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'stale|hash|changed|reference'):
            self.compare()

    def test_joint_count_is_bounded(self):
        self.correspondence = self.correspondence * 1000
        with self.assertRaisesRegex(ValueError, 'limit|joint|correspondence|bound'):
            self.compare()


if __name__ == '__main__':
    unittest.main()
