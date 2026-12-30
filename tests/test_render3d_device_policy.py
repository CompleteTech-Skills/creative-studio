import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from render3d_contracts import Render3DError
from render3d_device_policy import select_backend


def settings(policy='cpu', *, device=None, fallback=False, engine='cycles'):
    return dict(engine=engine, device_policy=policy, device=device,
                allow_cpu_fallback=fallback, resolution=[512, 512], samples=16,
                seed=0, denoise=False,
                output=dict(format='png', bit_depth=8, passes=['combined'],
                            alpha='opaque', color_space='srgb'),
                exposure=0, view_transform='standard',
                resources=dict(memory_bytes=1024, storage_bytes=1024,
                               timeout_seconds=30, workers=1, max_frames=1))


def backend(identity, device, *, device_id=None, engine='cycles', load=0,
            available=True, readiness='ready', discovery='available'):
    return dict(id=identity, engine=engine, device=device, device_id=device_id,
                load=load, available=available, readiness=readiness,
                discovery=discovery)


class Render3DDevicePolicyTests(unittest.TestCase):
    def resolve(self, requested, inventory):
        return select_backend(requested, inventory, width=512, height=512,
                              samples=16, has_transmission_or_gi=False)

    def test_cpu_policy_does_not_route_to_lightly_loaded_gpu(self):
        cpu = backend('cpu-worker', 'cpu', load=2)
        gpu = backend('gpu-worker', 'gpu', device_id='gpu-0', load=0)
        result = self.resolve(settings('cpu'), [gpu, cpu])
        self.assertEqual(result.backend, cpu)
        self.assertFalse(result.fallback)

    def test_unavailable_explicit_device_is_refused_as_missing(self):
        pinned = backend('gpu-worker', 'gpu', device_id='gpu-0', available=False)
        result = self.resolve(settings('gpu-preferred', device='gpu-0'), [pinned])
        self.assertIsNone(result.backend)
        self.assertIn('missing', result.reason.lower())
        self.assertNotIn('initial', result.reason.lower())

    def test_initialization_failure_is_not_reported_as_missing_device(self):
        failed = backend('gpu-worker', 'gpu', device_id='gpu-0',
                         readiness='initialization-failed')
        result = self.resolve(settings('gpu-preferred', device='gpu-0'), [failed])
        self.assertIsNone(result.backend)
        self.assertIn('initial', result.reason.lower())
        self.assertNotIn('missing', result.reason.lower())

    def test_discovery_alone_does_not_make_backend_ready(self):
        discovered = backend('gpu-worker', 'gpu', device_id='gpu-0',
                             readiness='not-run', discovery='available')
        result = self.resolve(settings('gpu-required'), [discovered])
        self.assertIsNone(result.backend)
        self.assertIn('ready', result.reason.lower())

    def test_engine_mismatch_is_filtered(self):
        eevee = backend('gpu-worker', 'gpu', device_id='gpu-0', engine='eevee')
        result = self.resolve(settings('gpu-required', engine='cycles'), [eevee])
        self.assertIsNone(result.backend)
        self.assertIn('engine', result.reason.lower())

    def test_gpu_required_never_falls_back_to_cpu(self):
        result = self.resolve(settings('gpu-required'), [backend('cpu-worker', 'cpu')])
        self.assertIsNone(result.backend)
        self.assertFalse(result.fallback)
        self.assertIn('gpu', result.reason.lower())

    def test_gpu_preferred_uses_eligible_gpu_before_lightly_loaded_cpu(self):
        cpu = backend('cpu-worker', 'cpu', load=0)
        gpu = backend('gpu-worker', 'gpu', device_id='gpu-0', load=20)
        result = self.resolve(settings('gpu-preferred'), [cpu, gpu])
        self.assertEqual(result.backend, gpu)
        self.assertFalse(result.fallback)

    def test_gpu_preferred_cpu_fallback_requires_explicit_permission(self):
        cpu = backend('cpu-worker', 'cpu')
        refused = self.resolve(settings('gpu-preferred'), [cpu])
        self.assertIsNone(refused.backend)
        self.assertFalse(refused.fallback)
        allowed = self.resolve(settings('gpu-preferred', fallback=True), [cpu])
        self.assertEqual(allowed.backend, cpu)
        self.assertTrue(allowed.fallback)
        self.assertTrue(allowed.reason)

    def test_gpu_preferred_explicit_cpu_device_requires_fallback_permission(self):
        cpu = backend('cpu-worker', 'cpu')
        refused = self.resolve(settings('gpu-preferred', device='cpu'), [cpu])
        self.assertIsNone(refused.backend)
        self.assertFalse(refused.fallback)
        allowed = self.resolve(settings('gpu-preferred', device='cpu', fallback=True), [cpu])
        self.assertEqual(allowed.backend, cpu)
        self.assertTrue(allowed.fallback)
        self.assertTrue(allowed.reason)

    def test_explicit_device_is_exact_and_cpu_fallback_does_not_override_it(self):
        cpu = backend('cpu-worker', 'cpu')
        other_gpu = backend('gpu-worker', 'gpu', device_id='gpu-1')
        result = self.resolve(settings('gpu-preferred', device='gpu-0', fallback=True),
                              [cpu, other_gpu])
        self.assertIsNone(result.backend)
        self.assertIn('gpu-0', result.reason)

    def test_duplicate_backend_identities_are_rejected(self):
        records = [backend('same', 'gpu', device_id='gpu-0'),
                   backend('same', 'gpu', device_id='gpu-1')]
        with self.assertRaises((ValueError, Render3DError)):
            self.resolve(settings('gpu-required'), records)

    def test_equal_load_ties_are_deterministic(self):
        records = [backend('worker-z', 'gpu', device_id='gpu-z'),
                   backend('worker-a', 'gpu', device_id='gpu-a')]
        for inventory in (records, list(reversed(records))):
            self.assertEqual(self.resolve(settings('gpu-required'), inventory).backend,
                             records[1])

    def test_invalid_settings_rejected_by_contract(self):
        invalid = settings('cpu', device='gpu-0')
        with self.assertRaises(Render3DError):
            self.resolve(invalid, [backend('cpu-worker', 'cpu')])


if __name__ == '__main__':
    unittest.main()
