"""Read-only reuse decisions for independently verified Render3D frames."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import png
from render3d_cache_lookup import lookup_frame
from render3d_contracts import make_frame_spec
from render3d_snapshot import Scene3DAdapter, create_snapshot
from render3d_verify import verify_result
from rig_errors import object_hash
from scene3d_example import build_example


class Render3DCacheLookup(unittest.TestCase):
    def fixture(self, root):
        source, snapshot_root = root / 'source', root / 'snapshot'
        build_example(source)
        snapshot = create_snapshot(source, snapshot_root, Scene3DAdapter())
        snapshot_bytes = (snapshot_root / 'snapshot.json').read_bytes()
        request = dict(
            schema_version=1, kind='render3d-request', id='cache-test',
            project={'id': 'project', 'version': '1.0.0'},
            scene={'id': 'example-scene', 'version': '1.0.0'},
            shot={'id': 'example-shot', 'version': '1.0.0'}, mode='3d',
            snapshot={'path': 'snapshot.json', 'sha256': hashlib.sha256(snapshot_bytes).hexdigest(),
                      'bytes': len(snapshot_bytes)},
            fps={'numerator': 24, 'denominator': 1}, frame_range={'start': 0, 'end': 1},
            source_start={'numerator': 0, 'denominator': 1}, playback_rate={'numerator': 1, 'denominator': 1},
            camera='camera',
            settings=dict(engine='cycles', device_policy='cpu', device=None, allow_cpu_fallback=False,
                resolution=[3, 2], samples=1, seed=0, denoise=False,
                output=dict(format='png', bit_depth=8, passes=['combined'], alpha='straight', color_space='srgb'),
                exposure=0, view_transform='standard',
                resources=dict(memory_bytes=1024**3, storage_bytes=1024**3, timeout_seconds=60,
                               workers=1, max_frames=2)),
            priority=0, max_attempts=1, cache_policy='verify-reuse',
            destination={'path': 'output', 'owner_token': 'cache-test'})
        backend = dict(id='blender', adapter_version='1.0.0', application_version='fixture',
            executable_sha256='0' * 64, worker_sha256='1' * 64, platform='fixture',
            engine='cycles', device='cpu')
        output = root / 'cached-output'
        frames = output / 'frames'
        frames.mkdir(parents=True)
        image = frames / '000000.png'
        with image.open('wb') as stream:
            png.Writer(3, 2, greyscale=False, alpha=True).write(stream,
                [[31, 63, 95, 255] * 3, [95, 63, 31, 255] * 3])
        record = dict(path='frames/000000.png', bytes=image.stat().st_size,
                      sha256=hashlib.sha256(image.read_bytes()).hexdigest())
        result = dict(schema_version=1, kind='render3d-result', job='cache-test',
            request_sha256=object_hash(request), snapshot_sha256=snapshot['snapshot_sha256'],
            backend=backend, status='complete', requested_frames=[0], successful=[0], failed=[], skipped=[],
            reused=[], images=[dict(frame=0, file=record, format='png', bit_depth=8,
                                    pass_name='combined', resolution=[3, 2])], diagnostics=[],
            usage=dict(elapsed_seconds=0, peak_memory_bytes=None, output_bytes=None, measurement='unavailable'),
            logs=[], manifest=None, verification=dict(status='not-run', verifier=None, evidence=None))
        report = verify_result(request, result, output, snapshot_root=snapshot_root, expected_backend=backend)
        evidence_bytes = json.dumps(report, sort_keys=True, separators=(',', ':')).encode()
        evidence_path = output / 'verification.json'
        evidence_path.write_bytes(evidence_bytes)
        result['verification'] = dict(status='passed', verifier=report['verifier'], evidence={
            'path': 'verification.json', 'sha256': hashlib.sha256(evidence_bytes).hexdigest(),
            'bytes': len(evidence_bytes)})
        cached = dict(frame_spec=make_frame_spec(request, 0, snapshot_root / 'snapshot.json'), result=result)
        return request, cached, output, snapshot_root, backend, image

    def test_verified_local_png_is_reused_without_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            request, cached, output, snapshot, backend, image = self.fixture(Path(temporary))
            before = image.read_bytes()
            found = lookup_frame(request, 0, snapshot / 'snapshot.json', output, cached, backend)
            self.assertTrue(found['eligible'], found['reasons'])
            self.assertEqual([item['path'] for item in found['files']], ['frames/000000.png'])
            self.assertEqual(image.read_bytes(), before)

    def test_refresh_policy_is_a_miss(self):
        with tempfile.TemporaryDirectory() as temporary:
            request, cached, output, snapshot, backend, _ = self.fixture(Path(temporary))
            request['cache_policy'] = 'refresh'
            found = lookup_frame(request, 0, snapshot / 'snapshot.json', output, cached, backend)
            self.assertFalse(found['eligible'])
            self.assertIn('refresh', found['reasons'][0].lower())

    def test_changed_frame_identity_or_backend_is_a_miss(self):
        with tempfile.TemporaryDirectory() as temporary:
            request, cached, output, snapshot, backend, _ = self.fixture(Path(temporary))
            cases = []
            changed = deepcopy(request); changed['camera'] = 'other-camera'; cases.append(('camera', changed, backend))
            changed = deepcopy(request); changed['settings']['device'] = 'cpu'; changed['settings']['device_policy'] = 'gpu-preferred'; cases.append(('device', changed, backend))
            changed = deepcopy(request); changed['settings']['seed'] += 1; cases.append(('seed', changed, backend))
            changed = deepcopy(request); changed['settings']['samples'] += 1; cases.append(('settings', changed, backend))
            observed = deepcopy(backend); observed['device'] = 'cuda'; cases.append(('backend', request, observed))
            for name, current, observed in cases:
                with self.subTest(name=name):
                    found = lookup_frame(current, 0, snapshot / 'snapshot.json', output, cached, observed)
                    self.assertFalse(found['eligible'])
                    self.assertTrue(found['reasons'])

    def test_missing_requested_pass_is_a_miss(self):
        with tempfile.TemporaryDirectory() as temporary:
            request, cached, output, snapshot, backend, _ = self.fixture(Path(temporary))
            request['settings']['output']['passes'] = ['combined', 'depth']
            found = lookup_frame(request, 0, snapshot / 'snapshot.json', output, cached, backend)
            self.assertFalse(found['eligible'])
            self.assertTrue(found['reasons'])

    def test_substituted_png_with_matching_dimensions_is_a_miss(self):
        with tempfile.TemporaryDirectory() as temporary:
            request, cached, output, snapshot, backend, image = self.fixture(Path(temporary))
            with image.open('wb') as stream:
                png.Writer(3, 2, greyscale=False, alpha=True).write(stream,
                    [[255, 0, 0, 255] * 3, [0, 0, 255, 255] * 3])
            found = lookup_frame(request, 0, snapshot / 'snapshot.json', output, cached, backend)
            self.assertFalse(found['eligible'])
            self.assertIn('verification', found['reasons'][0].lower())


if __name__ == '__main__':
    unittest.main()
