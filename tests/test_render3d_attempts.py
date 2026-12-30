"""Durable Render3D frame attempts use only validated contract records."""
from copy import deepcopy
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from render3d_contracts import frame_hash, frame_times, object_hash, validate
from render3d_attempts import Render3DAttemptStore


def request():
    return dict(schema_version=1, kind='render3d-request', id='attempt-request',
        project=dict(id='project', version='1.0.0'), scene=dict(id='scene', version='1.0.0'),
        shot=dict(id='shot', version='1.0.0'), mode='3d',
        snapshot=dict(path='snapshot.json', sha256='a'*64, bytes=1),
        fps=dict(numerator=24, denominator=1), frame_range=dict(start=5, end=7),
        source_start=dict(numerator=0, denominator=1), playback_rate=dict(numerator=1, denominator=1),
        camera='camera', settings=dict(engine='cycles', device_policy='cpu', device=None,
            allow_cpu_fallback=False, resolution=[64,64], samples=4, seed=1, denoise=False,
            output=dict(format='png', bit_depth=8, passes=['combined'], alpha='straight', color_space='srgb'),
            exposure=0, view_transform='standard', resources=dict(memory_bytes=1024,
            storage_bytes=1024, timeout_seconds=30, workers=1, max_frames=2)),
        priority=0, max_attempts=2, cache_policy='verify-reuse',
        destination=dict(path='output/shot', owner_token='owner-a'))


def frames(req):
    result = []
    for index in range(req['frame_range']['start'], req['frame_range']['end']):
        presentation, source = frame_times(req, index)
        frame = dict(schema_version=1, kind='render3d-frame', project=deepcopy(req['project']),
            scene=deepcopy(req['scene']), shot=deepcopy(req['shot']), index=index,
            local_index=index-req['frame_range']['start'],
            presentation_time=dict(numerator=presentation.numerator, denominator=presentation.denominator),
            source_time=dict(numerator=source.numerator, denominator=source.denominator), camera=req['camera'],
            snapshot_sha256=req['snapshot']['sha256'], settings_sha256=object_hash(req['settings']),
            dependencies=['b'*64], output=deepcopy(req['settings']['output']), destination=req['destination']['path'])
        frame['cache_key'] = frame_hash(frame)
        result.append(validate(frame, 'FrameSpec'))
    return result


class Render3DAttempts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'attempts.sqlite3'
        self.request = validate(request(), 'RenderRequest')
        self.frames = frames(self.request)
        self.store = Render3DAttemptStore(self.path)
        self.job_id = self.store.submit(self.request, self.frames, now='2026-12-30T12:00:00Z')

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def claim(self, store=None, worker='worker-a'):
        return (store or self.store).claim(self.job_id, worker, now='2026-12-30T12:00:01Z')

    def test_two_connections_cannot_claim_the_same_frame(self):
        other = Render3DAttemptStore(self.path)
        one = deepcopy(self.request)
        one['id'] = 'race-request'
        one['frame_range']['end'] = one['frame_range']['start'] + 1
        one = validate(one, 'RenderRequest')
        race_job = self.store.submit(one, frames(one), now='2026-12-30T12:00:00Z')
        barrier = threading.Barrier(2)
        claimed = []
        errors = []
        def run(store, worker):
            try:
                barrier.wait()
                claimed.append(store.claim(race_job, worker, now='2026-12-30T12:00:01Z'))
            except Exception as exc:
                errors.append(exc)
        threads = [threading.Thread(target=run, args=(self.store, 'worker-a')),
                   threading.Thread(target=run, args=(other, 'worker-b'))]
        for thread in threads: thread.start()
        for thread in threads: thread.join(10)
        self.assertFalse(errors)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(len([item for item in claimed if item is not None]), 1)
        self.assertEqual(self.store.get_job(race_job)['counts']['active'], 1)
        other.close()

    def test_reopen_preserves_claim_and_heartbeat(self):
        claim = self.claim()
        self.store.heartbeat(self.job_id, claim['frame'], self.request['destination']['owner_token'],
                             claim['attempt'], at='2026-12-30T12:00:02Z')
        self.store.close()
        self.store = Render3DAttemptStore(self.path)
        job = self.store.get_job(self.job_id)
        self.assertEqual(job['counts'], dict(requested=2, queued=1, active=1, completed=0, failed=0))
        self.assertEqual(job['heartbeat_at'], '2026-12-30T12:00:02Z')

    def test_stale_attempt_owner_and_frame_identity_are_rejected(self):
        claim = self.claim()
        args = (self.job_id, claim['frame'])
        with self.assertRaises(Exception):
            self.store.heartbeat(*args, 'wrong-owner', claim['attempt'], at='2026-12-30T12:00:02Z')
        with self.assertRaises(Exception):
            self.store.heartbeat(*args, self.request['destination']['owner_token'], claim['attempt']+1,
                                 at='2026-12-30T12:00:02Z')
        self.store.fail(*args, self.request['destination']['owner_token'], claim['attempt'],
                        reason='worker-crash', at='2026-12-30T12:00:03Z')
        retry = self.claim(worker='worker-b')
        self.assertEqual(retry['frame'], claim['frame'])
        with self.assertRaises(Exception):
            self.store.fail(*args, self.request['destination']['owner_token'], claim['attempt'],
                            reason='late-worker', at='2026-12-30T12:00:04Z')

    def test_retry_exhaustion_marks_frame_failed(self):
        first = self.claim()
        self.store.fail(self.job_id, first['frame'], 'owner-a', first['attempt'], reason='worker-crash', at='2026-12-30T12:00:02Z')
        second = self.claim(worker='worker-b')
        self.store.fail(self.job_id, second['frame'], 'owner-a', second['attempt'], reason='worker-crash', at='2026-12-30T12:00:03Z')
        row = {item['index']: item for item in self.store.get_frames(self.job_id)}[first['frame']]
        self.assertEqual(row['state'], 'failed')
        self.assertEqual(self.store.get_job(self.job_id)['counts']['failed'], 1)

    def test_cancel_preserves_completed_frame_evidence(self):
        first = self.claim()
        evidence = dict(path='output/shot/frame-5.png', sha256='c'*64, bytes=12,
                        verification=dict(status='passed',
                            verifier=dict(id='test-verifier', version='1.0.0', code_sha256='e'*64, platform='test'),
                            evidence=dict(path='output/shot/frame-5.png', sha256='c'*64, bytes=12)))
        self.store.complete(self.job_id, first['frame'], 'owner-a', first['attempt'], evidence=evidence,
                            at='2026-12-30T12:00:02Z')
        self.store.cancel(self.job_id, at='2026-12-30T12:00:03Z')
        rows = {item['index']: item for item in self.store.get_frames(self.job_id)}
        self.assertEqual(rows[first['frame']]['state'], 'completed')
        self.assertEqual(rows[first['frame']]['evidence'], evidence)
        self.assertEqual(self.store.get_job(self.job_id)['counts']['completed'], 1)

    def test_unverified_success_is_rejected(self):
        claim = self.claim()
        with self.assertRaises(Exception):
            self.store.complete(self.job_id, claim['frame'], 'owner-a', claim['attempt'],
                                evidence={'path':'output/frame.png','sha256':'d'*64,'bytes':4},
                                at='2026-12-30T12:00:02Z')

    def test_transition_rolls_back_when_sqlite_aborts_mid_update(self):
        self.store.connection.execute("CREATE TRIGGER stop_claim BEFORE UPDATE ON frames BEGIN SELECT RAISE(ABORT, 'injected'); END")
        with self.assertRaises(sqlite3.DatabaseError):
            self.claim()
        self.store.connection.execute('DROP TRIGGER stop_claim')
        self.assertEqual(self.store.get_job(self.job_id)['counts']['queued'], 2)
        self.assertEqual(sum(row['state'] == 'active' for row in self.store.get_frames(self.job_id)), 0)


if __name__ == '__main__':
    unittest.main()
