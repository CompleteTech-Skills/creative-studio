"""Admission coverage for the calibrated native screen-direction owner."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
from continuity_capabilities import Admission, Policy
from continuity_capability_owners import pointer
from continuity_screen_owner import ScreenDirectionOwner
from continuity_contracts import VERSION


class ScreenDirectionAdmissionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        shutil.copytree(REPO / 'examples/rig-3d/robotic', self.root / 'rig')
        (self.root / 'evidence').mkdir()
        (self.root / 'project.json').write_text('{"fixture":true}\n')
        self.rig_path = 'rig/rig.json'
        self.clip_path = 'rig/animations/gripper-slide-fc9517ed6a51ec55130e8023d9131f5c1fa93aaa637408d415ef3356943624df.json'
        self.camera = {
            'world': np.eye(4).tolist(),
            'projection': [[1,0,0,0],[0,1,0,0],[0,0,-1.002,-0.2002],[0,0,-1,0]],
            'width': 640, 'height': 480,
        }
        self.placement = np.eye(4)
        self.placement[2, 3] = -3

    def owner(self, times=(0.0, 0.5), camera=None, placement=None, clip_path=None):
        return ScreenDirectionOwner(
            self.root, self.rig_path, 'evidence', clip_path or self.clip_path,
            'gripper', times, self.camera if camera is None else camera,
            self.placement if placement is None else placement,
        )

    def admit(self, owner):
        request = dict(schema_version=VERSION, kind='continuity-capability-request',
            request_id='screen-test', project_revision=pointer(self.root, self.root/'project.json', kind='project-revision'),
            checks=[dict(id='screen-check', capability='spatial-screen-checks', schema_version=VERSION,
                inputs=owner.bound, input_types=['hatch-3d-rig','hatch-3d-animation'],
                output_types=['screen-direction-measurement'], resources=dict(memory_bytes=512*1024*1024,
                disk_bytes=8*1024*1024,cpu_seconds=30,gpu_bytes=0,concurrency=1),
                required_fields=['screen-direction','camera-mapping'],allow_fallback=True,
                gpu_required=False,needs_visual_approval=False)])
        admission = Admission(self.root, policy=Policy(allowed_owners=frozenset({'hatch-rig'}),
            asset_rights=True, max_cpu_seconds=60, max_disk_bytes=16*1024*1024,
            max_memory_bytes=512*1024*1024), owners=[owner])
        return admission.run(request)

    def test_admission_reports_measured_opposite_screen_directions(self):
        right = self.admit(self.owner((0.0, 0.5)))
        left = self.admit(self.owner((0.5, 0.0)))
        self.assertEqual(right['checks'][0]['outcome'], 'supported_fallback', right)
        self.assertEqual(left['checks'][0]['outcome'], 'supported_fallback', left)
        self.assertEqual(right['checks'][0]['measurements']['direction'], 'left')
        self.assertEqual(left['checks'][0]['measurements']['direction'], 'right')
        self.assertGreater(right['checks'][0]['measurements']['pixel_displacement']['distance'], 0)
        self.assertNotEqual(right['checks'][0]['measurements']['samples'][0]['world_position'],
                            right['checks'][0]['measurements']['samples'][1]['world_position'])

    def test_camera_rotation_changes_screen_direction(self):
        camera = dict(self.camera)
        camera['world'] = [[0,-1,0,0],[1,0,0,0],[0,0,1,0],[0,0,0,1]]
        report = self.admit(self.owner(camera=camera))
        self.assertEqual(report['checks'][0]['outcome'], 'supported_fallback', report)
        self.assertEqual(report['checks'][0]['measurements']['direction'], 'up')

    def test_stationary_and_behind_camera_points_remain_unresolved(self):
        stationary = self.admit(self.owner((0.0, 0.5), clip_path=self.neutral_clip()))
        self.assertEqual(stationary['checks'][0]['measurements']['direction'], 'unresolved')
        behind = self.placement.copy(); behind[2,3] = 3
        report = self.admit(self.owner(placement=behind))
        self.assertEqual(report['checks'][0]['measurements']['direction'], 'unresolved')
        self.assertFalse(report['checks'][0]['measurements']['samples'][0]['inside'])

    def neutral_clip(self):
        manifest = json.loads((self.root/self.rig_path).read_text())
        return 'rig/' + next(item['path'] for item in manifest['animations'] if item['id'] == 'neutral')

    def test_missing_calibration_is_rejected_and_changed_clip_fails_integrity(self):
        missing = self.admit(self.owner(camera={'world': self.camera['world']}))
        self.assertEqual(missing['checks'][0]['outcome'], 'blocked_missing_capability', missing)
        self.assertIsNone(missing['checks'][0]['measurements'])
        owner = self.owner()
        clip = self.root/self.clip_path
        clip.write_bytes(clip.read_bytes() + b' ')
        report = self.admit(owner)
        self.assertEqual(report['integrity'], 'failed', report)
        self.assertEqual(report['checks'][0]['unsatisfied_gates'], ['integrity'])


if __name__ == '__main__':
    unittest.main()
