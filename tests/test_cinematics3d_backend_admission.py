"""Caller supplied Render3D evidence admission; no backend is probed here."""
import copy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cinematics3d_backend_admission as backend_admission
from cinematics3d_contracts import default_effect, effect_registry


class BackendAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.evidence = b'probe evidence supplied by caller\n'
        evidence_path = self.root / 'probe.json'
        evidence_path.write_bytes(self.evidence)
        self.request = {
            'render_request': {
                'schema_version': 1, 'kind': 'render3d-request', 'id': 'render-1',
                'project': {'id': 'project', 'version': '1.0.0'},
                'scene': {'id': 'scene', 'version': '1.0.0'},
                'shot': {'id': 'shot', 'version': '1.0.0'}, 'mode': '3d',
                'snapshot': {'path': 'scene.json', 'sha256': 'a' * 64, 'bytes': 1},
                'fps': {'numerator': 24, 'denominator': 1},
                'frame_range': {'start': 0, 'end': 1},
                'source_start': {'numerator': 0, 'denominator': 1},
                'playback_rate': {'numerator': 1, 'denominator': 1}, 'camera': 'camera',
                'settings': {
                    'engine': 'cycles', 'device_policy': 'cpu', 'device': 'cpu',
                    'allow_cpu_fallback': True, 'resolution': [64, 64], 'samples': 1,
                    'seed': 0, 'denoise': False,
                    'output': {'format': 'exr', 'bit_depth': 16, 'passes': ['combined', 'depth'],
                               'alpha': 'opaque', 'color_space': 'linear'},
                    'exposure': 0, 'view_transform': 'standard',
                    'resources': {'memory_bytes': 1024, 'storage_bytes': 1024,
                                  'timeout_seconds': 30, 'workers': 1, 'max_frames': 1}},
                'priority': 0, 'max_attempts': 1, 'cache_policy': 'refresh',
                'destination': {'path': 'out', 'owner_token': 'owner'}},
            'effects': [default_effect('depth-atmosphere', 'depth', scope='shot')]
        }
        self.report = {
            'schema_version': 1, 'kind': 'render3d-capabilities',
            'adapter': {'id': 'adapter', 'version': '1.0.0'},
            'backend': {'id': 'blender-worker', 'adapter_version': '1.0.0',
                        'application_version': '4.2.0', 'executable_sha256': 'b' * 64,
                        'worker_sha256': 'c' * 64, 'platform': 'linux',
                        'engine': 'cycles', 'device': 'cpu'},
            'discovery': 'available', 'initialization': 'passed', 'execution': 'passed',
            'evidence': [{'path': 'probe.json', 'bytes': len(self.evidence),
                          'sha256': hashlib.sha256(self.evidence).hexdigest()}],
            'engines': ['cycles'],
            'features': [effect_registry()['depth-atmosphere']['backend_feature']],
            'diagnostics': []}
        self.request['backend'] = copy.deepcopy(self.report['backend'])
        self.request['effects'] = [default_effect('exposure', 'exposure', scope='shot')]
        self.report['features'] = [effect_registry()['exposure']['backend_feature']]

    def tearDown(self):
        self.tmp.cleanup()

    def admit(self, request=None, report=None):
        return backend_admission.admit(request or self.request,
                                       report or self.report, self.root)

    def test_verified_report_admits_explicit_feature_and_keeps_execution_false(self):
        result = self.admit()
        self.assertTrue(result['admitted'])
        self.assertFalse(result['executed'])

    def test_backend_identity_must_match_the_request(self):
        request = copy.deepcopy(self.request)
        request['backend']['id'] = 'another-worker'
        self.assertFalse(self.admit(request=request)['admitted'])

    def test_changed_evidence_digest_rejects_admission(self):
        (self.root / 'probe.json').write_bytes(self.evidence + b'changed')
        result = self.admit()
        self.assertFalse(result['admitted'])

    def test_wrong_engine_rejects_admission(self):
        report = copy.deepcopy(self.report)
        report['backend']['engine'] = 'eevee'
        report['engines'] = ['eevee']
        result = self.admit(report=report)
        self.assertFalse(result['admitted'])

    def test_failed_probe_rejects_admission(self):
        report = copy.deepcopy(self.report)
        report['initialization'] = 'failed'
        report['execution'] = 'not-run'
        result = self.admit(report=report)
        self.assertFalse(result['admitted'])

    def test_failed_execution_rejects_admission(self):
        report = copy.deepcopy(self.report)
        report['execution'] = 'failed'
        result = self.admit(report=report)
        self.assertFalse(result['admitted'])

    def test_missing_explicit_registry_feature_rejects_admission(self):
        report = copy.deepcopy(self.report)
        report['features'] = []
        result = self.admit(report=report)
        self.assertFalse(result['admitted'])

    def test_disabled_effect_needs_no_feature(self):
        request = copy.deepcopy(self.request)
        request['effects'][0]['enabled'] = False
        report = copy.deepcopy(self.report)
        report['features'] = []
        request['render_request']['settings']['output'] = {
            'format': 'png', 'bit_depth': 8, 'passes': ['combined'],
            'alpha': 'opaque', 'color_space': 'srgb'}
        result = self.admit(request=request, report=report)
        self.assertTrue(result['admitted'])
        self.assertFalse(result['executed'])

    def test_combined_only_png_cannot_supply_depth_effect_pass(self):
        request = copy.deepcopy(self.request)
        request['effects'] = [default_effect('depth-atmosphere', 'depth-atmosphere', scope='shot')]
        request['render_request']['settings']['output'] = {
            'format': 'png', 'bit_depth': 8, 'passes': ['combined'],
            'alpha': 'opaque', 'color_space': 'srgb'}
        result = self.admit(request=request)
        self.assertFalse(result['admitted'])
        self.assertEqual(result['effects'][0]['missing_passes'], ['depth'])

    def test_depth_pass_name_does_not_establish_cinematic_depth_semantics(self):
        request = copy.deepcopy(self.request)
        request['effects'] = [default_effect('depth-atmosphere', 'depth-atmosphere', scope='shot')]
        request['backend'] = copy.deepcopy(self.report['backend'])
        report = copy.deepcopy(self.report)
        report['features'] = [effect_registry()['depth-atmosphere']['backend_feature']]
        result = self.admit(request=request, report=report)
        self.assertFalse(result['admitted'])
        self.assertFalse(result['effects'][0]['missing_passes'])
        self.assertTrue(result['effects'][0]['incompatible_semantics'])


if __name__ == '__main__':
    unittest.main()
