"""RenderRequest memory limits are applied while binding native frame specs."""
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from render3d_contracts import Render3DError, frame_hash, make_frame_spec
from render3d_snapshot import NativeRigAdapter, create_snapshot
from rig_test_helpers import fixture
from rig_models import load_rig


def request_for(snapshot, memory_bytes):
    return dict(schema_version=1, kind='render3d-request', id='request',
        project=dict(id='project', version='1.0.0'),
        scene=dict(id='scene', version='1.0.0'),
        shot=dict(id='shot', version='1.0.0'), mode='3d',
        snapshot=dict(path='snapshot.json', bytes=snapshot.stat().st_size,
                      sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest()),
        fps=dict(numerator=24, denominator=1), frame_range=dict(start=10, end=14),
        source_start=dict(numerator=0, denominator=1),
        playback_rate=dict(numerator=1, denominator=1), camera='camera',
        settings=dict(engine='cycles', device_policy='cpu', device=None,
            allow_cpu_fallback=False, resolution=[128, 128], samples=8, seed=17,
            denoise=False,
            output=dict(format='png', bit_depth=8, passes=['combined'],
                        alpha='straight', color_space='srgb'),
            exposure=0, view_transform='standard',
            resources=dict(memory_bytes=memory_bytes, storage_bytes=1024**3,
                timeout_seconds=60, workers=1, max_frames=1000)),
        priority=0, max_attempts=2, cache_policy='verify-reuse',
        destination=dict(path='render/output', owner_token='unique-owner'))


class NativeFrameMemoryLimits(unittest.TestCase):
    def test_request_limit_rejects_before_arrays_and_preserves_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rig = fixture(root, animated=False)
            frozen = root / 'frozen'
            create_snapshot(rig.root, frozen, NativeRigAdapter())
            snapshot_path = frozen / 'snapshot.json'
            before = {item['path']: hashlib.sha256((frozen / item['path']).read_bytes()).hexdigest()
                      for item in __import__('json').loads(snapshot_path.read_text())['files']}
            usage = load_rig(rig.root).resource_usage['estimated_memory_bytes']
            request = request_for(snapshot_path, usage - 1)

            for adapter in (None, NativeRigAdapter()):
                with self.subTest(explicit_adapter=adapter is not None):
                    with patch('rig_models._materialize_array',
                               side_effect=AssertionError('array materialized before request refusal')) as materialize:
                        with self.assertRaises(Render3DError) as caught:
                            make_frame_spec(request, 10, snapshot_path, adapter=adapter)
                    self.assertEqual(caught.exception.report['category'], 'system-memory')
                    materialize.assert_not_called()
            self.assertEqual(hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
                             request['snapshot']['sha256'])
            after = {path: hashlib.sha256((frozen / path).read_bytes()).hexdigest() for path in before}
            self.assertEqual(after, before)

    def test_sufficient_budget_builds_out_of_order_frames_with_stable_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rig = fixture(root, animated=False)
            frozen = root / 'frozen'
            document = create_snapshot(rig.root, frozen, NativeRigAdapter())
            snapshot_path = frozen / 'snapshot.json'
            original = snapshot_path.read_bytes()
            usage = load_rig(rig.root).resource_usage['estimated_memory_bytes']
            request = request_for(snapshot_path, usage)

            later = make_frame_spec(request, 13, snapshot_path)
            earlier = make_frame_spec(request, 10, snapshot_path)
            repeated = make_frame_spec(deepcopy(request), 13, snapshot_path,
                                       adapter=NativeRigAdapter())
            self.assertEqual(later['index'], 13)
            self.assertEqual(earlier['index'], 10)
            self.assertEqual(later['cache_key'], frame_hash(later))
            self.assertEqual(later['cache_key'], repeated['cache_key'])
            self.assertEqual(snapshot_path.read_bytes(), original)
            self.assertEqual(hashlib.sha256(original).hexdigest(), request['snapshot']['sha256'])
            self.assertEqual(document['snapshot_sha256'], later['snapshot_sha256'])


if __name__ == '__main__':
    unittest.main()
