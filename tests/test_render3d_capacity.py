"""Offline capacity planning must respect resource budgets and frame identity."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from render3d_capacity import CapacityReservation, RenderWork, WorkerCapacity, plan_capacity


def request(job_id='job', start=0, end=4, priority=0, device_policy='cpu', allow_cpu_fallback=False):
    return dict(schema_version=1, kind='render3d-request', id=job_id,
        project=dict(id='project', version='1.0.0'), scene=dict(id='scene', version='1.0.0'),
        shot=dict(id='shot', version='1.0.0'), mode='3d',
        snapshot=dict(path='snapshot.json', sha256='0' * 64, bytes=1),
        fps=dict(numerator=24, denominator=1), frame_range=dict(start=start, end=end),
        source_start=dict(numerator=0, denominator=1), playback_rate=dict(numerator=1, denominator=1),
        camera='camera', settings=dict(engine='cycles', device_policy=device_policy, device=None,
            allow_cpu_fallback=allow_cpu_fallback, resolution=[10, 10], samples=2, seed=0, denoise=False,
            output=dict(format='png', bit_depth=8, passes=['combined'], alpha='straight', color_space='srgb'),
            exposure=0, view_transform='standard', resources=dict(memory_bytes=100,
            storage_bytes=1000, timeout_seconds=60, workers=1, max_frames=end-start)),
        priority=priority, max_attempts=1, cache_policy='verify-reuse',
        destination=dict(path='render/' + job_id, owner_token='owner-' + job_id))


def work(job_id='job', start=0, end=4, priority=0, *, cpu=1, gpu=0,
         memory=10, scratch=10, completed=(), **routing):
    gpu_required = routing.get('gpu_required', False)
    preferred = routing.get('preferred_device')
    cross = routing.get('allow_cross_device', False)
    policy = 'gpu-required' if gpu_required else 'gpu-preferred' if preferred == 'gpu' else 'cpu'
    value = request(job_id, start, end, priority, policy, cross)
    return RenderWork(value, cpu, gpu, memory, scratch,
                      completed_frames=completed, **routing)


class CapacityPlannerTests(unittest.TestCase):
    def test_competing_jobs_share_worker_after_current_reservation(self):
        worker = WorkerCapacity('cpu-1', 'cpu', 4, 0, 100, 100)
        jobs = [work('low', priority=2, cpu=2), work('high', priority=9, cpu=2)]
        plan = plan_capacity([worker], jobs,
            reservations=[CapacityReservation('cpu-1', cpu_cores=2)], max_chunk_frames=4)
        self.assertEqual([(a.work_id, a.worker_id) for a in plan.assignments], [('high', 'cpu-1')])
        self.assertEqual([d.work_id for d in plan.deferred], ['low'])
        self.assertTrue(plan.deferred[0].reason)

    def test_exact_cpu_memory_and_scratch_capacity_is_admitted(self):
        worker = WorkerCapacity('cpu-1', 'cpu', 2, 0, 32, 64)
        plan = plan_capacity([worker], [work(cpu=2, memory=32, scratch=64)], max_chunk_frames=4)
        self.assertEqual([(a.start, a.end) for a in plan.assignments], [(0, 4)])

    def test_unavailable_device_and_strict_gpu_override_are_explained(self):
        gpu = WorkerCapacity('gpu-1', 'gpu', 8, 1, 100, 100, available=False)
        result = plan_capacity([gpu], [work(gpu=1, preferred_device='gpu', gpu_required=True)])
        self.assertEqual(result.assignments, ())
        self.assertIn('gpu', result.deferred[0].reason.lower())

    def test_strict_cpu_override_does_not_route_to_gpu(self):
        gpu = WorkerCapacity('gpu-1', 'gpu', 8, 1, 100, 100)
        result = plan_capacity([gpu], [work(force_cpu=True, allow_cross_device=True)])
        self.assertEqual(result.assignments, ())
        self.assertIn('cpu', result.deferred[0].reason.lower())

    def test_completed_holes_are_never_scheduled_and_chunks_are_bounded(self):
        worker = WorkerCapacity('cpu-1', 'cpu', 8, 0, 100, 100)
        result = plan_capacity([worker], [work(start=10, end=18, completed=(11, 12, 15))],
                               max_chunk_frames=2)
        ranges = [(a.start, a.end) for a in result.assignments]
        self.assertEqual(ranges, [(10, 11), (13, 15), (16, 18)])
        self.assertTrue(all(end - start <= 2 for start, end in ranges))
        frames = [frame for start, end in ranges for frame in range(start, end)]
        self.assertEqual(len(frames), len(set(frames)))
        self.assertTrue({11, 12, 15}.isdisjoint(frames))

    def test_oversized_job_is_deferred_with_resource_reason(self):
        worker = WorkerCapacity('cpu-1', 'cpu', 2, 0, 100, 100)
        result = plan_capacity([worker], [work(cpu=3)])
        self.assertEqual(result.assignments, ())
        self.assertIn('cpu', result.deferred[0].reason.lower())

    def test_order_is_deterministic_and_estimate_is_not_runtime(self):
        workers = [WorkerCapacity('z', 'cpu', 2, 0, 100, 100),
                   WorkerCapacity('a', 'cpu', 2, 0, 100, 100)]
        jobs = [work('second', priority=3), work('first', priority=3)]
        left = plan_capacity(workers, jobs, max_chunk_frames=2)
        right = plan_capacity(list(reversed(workers)), list(reversed(jobs)), max_chunk_frames=2)
        self.assertEqual(left, right)
        self.assertTrue(all(a.estimated_work > 0 for a in left.assignments))
        self.assertEqual([a.estimated_work for a in left.assignments], [400, 400, 400, 400])
        self.assertFalse(any(hasattr(a, 'elapsed_seconds') for a in left.assignments))

    def test_render_request_gpu_policy_is_strict_without_explicit_fallback(self):
        gpu = WorkerCapacity('gpu-1', 'gpu', 8, 1, 100, 100)
        cpu = WorkerCapacity('cpu-1', 'cpu', 8, 0, 100, 100)
        strict = plan_capacity([cpu], [work(gpu=1, gpu_required=True)])
        self.assertEqual(strict.assignments, ())
        self.assertIn('gpu', strict.deferred[0].reason.lower())
        preferred_fallback = plan_capacity([cpu], [work(preferred_device='gpu',
            allow_cross_device=True)])
        self.assertEqual(preferred_fallback.assignments[0].worker_id, 'cpu-1')
        strict_gpu = plan_capacity([gpu], [work(gpu=1, gpu_required=True)])
        self.assertEqual(strict_gpu.assignments[0].worker_id, 'gpu-1')

    def test_invalid_request_and_completed_frame_outside_range_reject(self):
        invalid = request('bad')
        invalid['frame_range']['end'] = invalid['frame_range']['start']
        with self.assertRaises(ValueError):
            plan_capacity([WorkerCapacity('cpu-1', 'cpu', 2, 0, 100, 100)],
                          [RenderWork(invalid, 1, 0, 1, 1)])
        with self.assertRaises(ValueError):
            plan_capacity([WorkerCapacity('cpu-1', 'cpu', 2, 0, 100, 100)],
                          [work(start=2, end=5, completed=(5,))])


if __name__ == '__main__':
    unittest.main()
