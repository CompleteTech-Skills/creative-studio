import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from render3d_router import Worker, select_worker


class RenderWorkerAvailabilityTests(unittest.TestCase):
    def test_cross_device_diagnostic_for_empty_and_offline_inventories(self):
        offline = [Worker('cpu-a', 'cpu', available=False),
                   Worker('gpu-a', 'gpu', available=False)]
        for workers in ([], offline):
            for preferred_device in ('cpu', 'gpu'):
                with self.subTest(workers=workers, preferred_device=preferred_device):
                    result = select_worker(
                        workers, 512, 512, 16, False,
                        preferred_device=preferred_device, allow_cross_device=True,
                    )
                    self.assertIsNone(result.worker)
                    self.assertEqual(result.reason,
                                     'No available authorized CPU or GPU worker. Add or free one.')

    def test_single_authorized_device_with_only_other_device_available(self):
        for preferred_device, other_device in (('cpu', 'gpu'), ('gpu', 'cpu')):
            with self.subTest(preferred_device=preferred_device):
                result = select_worker(
                    [Worker('other', other_device)], 512, 512, 16, False,
                    preferred_device=preferred_device,
                )
                self.assertIsNone(result.worker)
                self.assertEqual(
                    result.reason,
                    f'No available authorized {preferred_device.upper()} worker; '
                    'add or free one, or explicitly permit cross-device routing.',
                )

    def test_strict_device_with_only_other_device_available(self):
        for device, other_device, override in (
            ('cpu', 'gpu', {'force_cpu': True}),
            ('gpu', 'cpu', {'gpu_required': True}),
        ):
            with self.subTest(device=device):
                result = select_worker(
                    [Worker('other', other_device)], 512, 512, 16, False,
                    allow_cross_device=True, **override,
                )
                self.assertIsNone(result.worker)
                self.assertEqual(
                    result.reason,
                    f'No available {device.upper()} worker; add or free one for the strict device request.',
                )

    def test_gpu_requirement_with_only_cpu_authorized_reports_conflict(self):
        result = select_worker([Worker('gpu-a', 'gpu')], 512, 512, 16, False,
                               gpu_required=True)
        self.assertIsNone(result.worker)
        self.assertEqual(
            result.reason,
            'GPU requirement conflicts with authorized CPU device; explicitly permit cross-device routing.',
        )

    def test_lower_load_wins_over_heuristic_device_preference(self):
        cpu = Worker('cpu-a', 'cpu', load=3)
        gpu = Worker('gpu-a', 'gpu', load=1)
        result = select_worker([cpu, gpu], 512, 512, 16, False, allow_cross_device=True)
        self.assertEqual(result.worker, gpu)

    def test_strict_device_wins_over_less_loaded_other_device(self):
        for device, other_device, override in (
            ('cpu', 'gpu', {'force_cpu': True}),
            ('gpu', 'cpu', {'gpu_required': True}),
        ):
            with self.subTest(device=device):
                required = Worker('required', device, load=3)
                other = Worker('other', other_device)
                result = select_worker(
                    [other, required], 512, 512, 16, False,
                    allow_cross_device=True, **override,
                )
                self.assertEqual(result.worker, required)


if __name__ == '__main__':
    unittest.main()
