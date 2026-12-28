import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from render3d_router import Worker, estimate_ray_work, select_worker


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.cpu = Worker('cpu-a', 'cpu', load=0)
        self.gpu = Worker('gpu-a', 'gpu', load=3)

    def test_estimate_and_invalid_inputs(self):
        self.assertEqual(estimate_ray_work(512, 512, 16, False), 512 * 512 * 16)
        self.assertGreater(estimate_ray_work(512, 512, 16, True), 512 * 512 * 16)
        for values in [(0, 1, 1, False), (1, -1, 1, False), (1, 1, 0, False),
                       (True, 1, 1, False), (1, 1, 1.5, False), (1, 1, 1, 1)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                estimate_ray_work(*values)

    def test_small_sprite_busy_gpu(self):
        result = select_worker([self.gpu, self.cpu], 512, 512, 16, False,
                               allow_cross_device=True)
        self.assertEqual(result.worker, self.cpu)

    def test_heavy_glass_requires_permission(self):
        args = ([self.cpu, Worker('gpu-a', 'gpu')], 1024, 1024, 128, True)
        self.assertEqual(select_worker(*args).worker, self.cpu)
        self.assertEqual(select_worker(*args, allow_cross_device=True).worker.id, 'gpu-a')

    def test_overrides_and_no_candidate(self):
        workers = [self.cpu, Worker('gpu-a', 'gpu')]
        self.assertEqual(select_worker(workers, 1024, 1024, 128, True,
                                       force_cpu=True, allow_cross_device=True).worker, self.cpu)
        result = select_worker([self.cpu], 512, 512, 16, False, gpu_required=True,
                               allow_cross_device=True)
        self.assertIsNone(result.worker)
        self.assertIn('GPU', result.reason)
        with self.assertRaises(ValueError):
            select_worker(workers, 512, 512, 16, False, force_cpu=True, gpu_required=True)
        with self.assertRaises(ValueError):
            select_worker(workers, 512, 512, 16, False, force_cpu=True, preferred_device='gpu')

    def test_availability_load_and_order(self):
        workers = [Worker('z', 'cpu', load=1), Worker('b', 'cpu'),
                   Worker('a', 'cpu'), Worker('unavailable', 'cpu', available=False)]
        for inventory in (workers, list(reversed(workers))):
            self.assertEqual(select_worker(inventory, 600, 600, 40, False).worker.id, 'a')
        result = select_worker([Worker('offline', 'cpu', available=False)], 1, 1, 1, False)
        self.assertIsNone(result.worker)
        self.assertTrue(result.reason)
        self.assertIn('unmeasured', select_worker(workers, 600, 600, 40, False).reason)

    def test_strict_device_and_fallback(self):
        gpu = Worker('gpu-a', 'gpu')
        self.assertIsNone(select_worker([gpu], 512, 512, 16, False).worker)
        self.assertEqual(select_worker([gpu], 512, 512, 16, False,
                                       allow_cross_device=True).worker, gpu)
        self.assertIsNone(select_worker([gpu], 512, 512, 16, False,
                                        force_cpu=True, allow_cross_device=True).worker)
        self.assertIsNone(select_worker([self.cpu], 512, 512, 16, False,
                                        preferred_device='gpu').worker)
        self.assertEqual(select_worker([self.cpu], 512, 512, 16, False,
                                       preferred_device='gpu', allow_cross_device=True).worker, self.cpu)

    def test_gpu_requirement_respects_device_authorization(self):
        workers = [self.cpu, self.gpu]
        result = select_worker(workers, 512, 512, 16, False, gpu_required=True)
        self.assertIsNone(result.worker)
        self.assertIn('conflict', result.reason.lower())
        self.assertIn('cross-device', result.reason.lower())
        self.assertEqual(select_worker(workers, 512, 512, 16, False,
                                       gpu_required=True, allow_cross_device=True).worker, self.gpu)
        self.assertEqual(select_worker(workers, 512, 512, 16, False,
                                       gpu_required=True, preferred_device='gpu').worker, self.gpu)

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            select_worker([self.cpu, self.cpu], 1, 1, 1, False)


if __name__ == '__main__':
    unittest.main()
