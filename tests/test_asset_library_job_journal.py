"""Standalone journal and injected adapter tests; no native workflow claims."""
from contextlib import contextmanager
from unittest.mock import patch
import asset_library_jobs as jobs
from pathlib import Path
import errno
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest

from asset_library_jobs import JobManager
from rig_errors import RigError, atomic_json


def child_environment():
    root = Path(__file__).absolute().parent.parent
    env = os.environ.copy()
    paths = [str(root / 'scripts'), str(root / 'tests')]
    paths.extend(part for part in env.get('PYTHONPATH', '').split(os.pathsep) if part)
    env['PYTHONPATH'] = os.pathsep.join(paths)
    return env


class FileAdapter:
    def __init__(self, destination, *, crash=None):
        self.destination = Path(destination)
        self.calls = []
        self.crash = crash

    def stage(self, context):
        self.calls.append('stage')
        context.progress(.1, 'copy-exact-original')
        data = context.parameters['text'].encode()
        target = context.stage_dir / 'exact.txt'
        target.write_bytes(data)
        return {'path': 'exact.txt', 'sha256': __import__('hashlib').sha256(data).hexdigest()}

    def verify(self, context, staged):
        self.calls.append('verify')
        data = (context.stage_dir / staged['path']).read_bytes()
        assert __import__('hashlib').sha256(data).hexdigest() == staged['sha256']
        return {'sha256': staged['sha256'], 'bytes': len(data)}

    def recover(self, context, staged, verified):
        self.calls.append('recover')
        marker = self.destination / (context.token + '.json')
        if marker.exists():
            receipt = json.loads(marker.read_text())
            assert receipt['sha256'] == verified['sha256']
            assert __import__('hashlib').sha256((self.destination / receipt['file']).read_bytes()).hexdigest() == receipt['sha256']
            return {'status': 'published', 'receipt': receipt}
        return {'status': 'unpublished'}

    def publish(self, context, staged, verified):
        self.calls.append('publish')
        self.destination.mkdir(exist_ok=True)
        filename = context.token + '.txt'
        data = (context.stage_dir / staged['path']).read_bytes()
        with (self.destination / filename).open('xb') as stream:
            stream.write(data)
        receipt = {'token': context.token, 'file': filename, **verified}
        atomic_json(self.destination / (context.token + '.json'), receipt)
        if self.crash == 'published':
            os._exit(72)
        return receipt


class JobTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve(strict=True)
        self.manager = JobManager(self.root / 'jobs', create=True)
        self.adapter = FileAdapter(self.root / 'published')

    def error(self, code, function):
        with self.assertRaises(RigError) as caught:
            function()
        self.assertEqual(caught.exception.report['code'], code)

    def test_publisher_allows_progress_submission_and_another_worker(self):
        manager = self.manager
        manager.submit('import', {'text': 'a'}, key='first')
        inner = self.adapter

        class Overlap(FileAdapter):
            def publish(self, context, staged, verified):
                context.progress(.8, 'publishing')
                manager.submit('import', {'text': 'b'}, key='second')
                manager.run('second', inner)
                return super().publish(context, staged, verified)

        manager.run('first', Overlap(self.adapter.destination))
        self.assertEqual([r['status'] for r in manager.list()], ['published'] * 2)

    def test_worker_retries_progress_checkpoint_and_failure(self):
        manager = self.manager
        manager.submit('import', {'text': 'a'}, key='busy')
        original = jobs.job_lock
        pending = False
        collisions = []

        @contextmanager
        def busy(path):
            nonlocal pending
            if path.name == 'journal' and pending:
                pending = False
                collisions.append(path)
                raise RigError('RIG_BUSY', 'temporary')
            with original(path):
                yield

        class Busy(FileAdapter):
            def stage(self, context):
                nonlocal pending
                pending = True
                data = super().stage(context)
                pending = True
                return data

            def verify(self, context, staged):
                nonlocal pending
                pending = True
                raise ValueError('failed verification')

        with patch.object(jobs, 'job_lock', busy):
            self.error('ASSET_JOB_ADAPTER', lambda: manager.run('busy', Busy(self.root)))
        self.assertEqual(len(collisions), 3)
        self.assertEqual(manager.status('busy')['status'], 'failed')

    def test_worker_wait_is_bounded(self):
        with jobs.job_lock(self.manager.root / 'journal'):
            with patch.object(time, 'monotonic', side_effect=[0, 10]):
                self.error('ASSET_JOB_BUSY', lambda: self.manager._transition('busy', 'failed'))

    def test_revalidate_changed_fifo_and_concurrent_submission(self):
        manager = self.manager
        manager.submit('import', {'text': 'one'}, key='one')
        manager.cancel('one')
        manager.submit('import', {'text': 'two'}, key='two')
        snapshot = manager._snapshot()
        manager.resume('one')
        manager.submit('import', {'text': 'three'}, key='three')
        with patch.object(manager, '_snapshot', return_value=snapshot):
            self.error('ASSET_JOB_QUEUED', lambda: manager.run('two', self.adapter))
            self.assertEqual(manager.submit('import', {}, key='four')['sequence'], 3)
            self.assertEqual([r['queue_position'] for r in manager.list()], [1, 2, 3, 4])

    def test_unchanged_records_parsed_outside_lock_and_released(self):
        import weakref
        manager = self.manager
        manager.submit('import', {'text': 'other'}, key='other', resources=['cpu'])
        original = manager._read
        seen = []

        class Watched(dict):
            pass

        def read(identifier):
            if identifier != 'other':
                return original(identifier)
            with jobs.job_lock(manager.root / 'journal'):
                value = Watched(original(identifier))
                seen.append(weakref.ref(value))
                return value

        class Observe(FileAdapter):
            def stage(self, context):
                if any(ref() is not None for ref in seen):
                    raise AssertionError('worker retained unrelated jobs')
                return super().stage(context)

        with patch.object(manager, '_read', read):
            manager.submit('import', {'text': 'own'}, key='own')
            manager.list()
            manager.run('own', Observe(self.adapter.destination))
        self.assertEqual(len(seen), 3)

    def test_cancel_precedes_failure_and_verification(self):
        for when in ('stage', 'verify'):
            manager = self.manager
            manager.submit('import', {'text': 'a'}, key=when)

            class Cancel(FileAdapter):
                def stage(self, context):
                    if when == 'stage':
                        manager.cancel(context.id)
                        raise RuntimeError('stage error')
                    return super().stage(context)

                def verify(self, context, staged):
                    manager.cancel(context.id)
                    return {}

            self.error('ASSET_JOB_CANCELLED', lambda: manager.run(when, Cancel(self.root)))
            result = manager.status(when)
            self.assertEqual(result['status'], 'cancelled')
            self.assertIsNone(result['verified'])
            self.assertEqual(result['error']['code'], 'ASSET_JOB_CANCELLED')

    def _exit_after_cancel(self, identifier):
        code = """
import os, sys
from asset_library_jobs import JobManager
class Exit:
    def stage(self, context):
        context.manager.cancel(context.id)
        os._exit(75)
JobManager(sys.argv[1]).run(sys.argv[2], Exit())
"""
        child = subprocess.run([sys.executable, '-c', code, str(self.manager.root), identifier],
                               env=child_environment(), timeout=15)
        self.assertEqual(child.returncode, 75)

    def test_cancel_survives_worker_exit(self):
        self.manager.submit('import', {}, key='exit')
        self._exit_after_cancel('exit')
        self.assertEqual(self.manager.status('exit')['status'], 'cancelled')

    def test_cancel_survives_exit_during_direct_resume(self):
        code = """
import json, os, sys
from pathlib import Path
from asset_library_jobs import JobManager
manager = JobManager(sys.argv[1])
identifier = sys.argv[2]
replace = os.replace
def exit_before_requeue(source, destination):
    if json.loads(Path(source).read_bytes())['status'] == 'queued':
        os._exit(78)
    replace(source, destination)
os.replace = exit_before_requeue
manager.resume(identifier)
"""
        for state, attempts in (('running', 1), ('queued', 0)):
            with self.subTest(state=state):
                self.manager.submit('import', {'text': state}, key=state)
                marker = self.manager.root / 'cancel' / (state + '.json')
                if state == 'running':
                    self._exit_after_cancel(state)
                else:
                    # Older stores could commit the marker before cancelling a queued job.
                    atomic_json(marker, {'id': state, 'at': jobs.timestamp()})
                self.assertTrue(marker.exists())
                child = subprocess.run([sys.executable, '-c', code, str(self.manager.root), state],
                                       env=child_environment(), timeout=15)
                self.assertEqual(child.returncode, 78)
                self.assertFalse(marker.exists())
                reopened = JobManager(self.manager.root)
                saved = reopened.status(state)
                self.assertEqual(saved['status'], 'cancelled')
                self.assertEqual(saved['attempts'], attempts)
                self.error('ASSET_JOB_CANCELLED', lambda: reopened.run(state, self.adapter))
                reopened.resume(state)
                result = reopened.run(state, self.adapter)
                self.assertEqual(result['status'], 'published')
                self.assertEqual(result['attempts'], attempts + 1)

    def test_diagnostic_paths_keys_bounds_and_encoding(self):
        for key, exc in [
            ('plain', FileNotFoundError(2, 'missing', '/private/hidden file')),
            ('typed', RigError('TEST', 'missing </hidden/path>',
                               expected={'/one two three four five/hidden name': 'ok'},
                               observed=[r'C:\hidden folder\name', r'\\hidden\share', '\udcff',
                                         'x' * 100000, object()]))]:
            self.manager.submit('import', {}, key=key)
            with patch.object(self.adapter, 'stage', side_effect=exc):
                with self.assertRaises(RigError):
                    self.manager.run(key, self.adapter)
            record = self.manager.status(key)
            self.assertEqual(record['status'], 'failed')
            saved = json.dumps(record['error'], ensure_ascii=False).encode()
            self.assertNotIn(b'hidden', saved)
            self.assertLess(len(saved), 2048)
            self.assertEqual(self.manager.list()[-1]['error'], record['error'])

    def test_terminal_release_and_unlock_failure(self):
        manager = self.manager
        manager.submit('import', {'text': 'a'}, key='done', resources=['cpu'])
        original = jobs.job_lock
        released = []

        @contextmanager
        def unlock(path):
            with original(path):
                yield
                if path.name == 'journal' and not released and manager._read('done')['status'] == 'published':
                    with original(manager.root / 'leases/done'), original(manager.root / 'slots/cpu-0'):
                        released.append(True)
                    raise OSError('unlock failed')

        with patch.object(jobs, 'job_lock', unlock):
            result = manager.run('done', self.adapter)
        self.assertEqual(released, [True])
        self.assertEqual(result['status'], 'published')
        self.assertEqual(manager.status('done')['receipt']['token'], 'done')

    def test_saved_config_requires_all_limits(self):
        path = self.manager.root / 'config.json'
        for limits in (None, {}, {'io': 1}):
            atomic_json(path, dict(schema_version=1, limits=limits))
            self.error('ASSET_JOB_CORRUPT', lambda: JobManager(self.manager.root))

    def test_public_limits_copy_preserves_durable_configuration(self):
        self.manager.limits['io'] = 1
        submitted = self.manager.submit('import', {'text': 'a'}, key='first')
        reopened = JobManager(self.manager.root)
        self.assertEqual(reopened.list()[0]['limits'], reopened.limits)
        self.assertEqual(submitted['limits'], reopened.limits)
        self.assertEqual(self.manager.limits, reopened.limits)
        self.assertEqual(reopened.run('first', self.adapter)['status'], 'published')
        with self.assertRaises(AttributeError):
            self.manager.limits = {'io': 1}

    def test_default_limits_are_read_only(self):
        # Assign the same value so a regression cannot affect other tests.
        with self.assertRaises(TypeError):
            jobs.DEFAULT_LIMITS['io'] = jobs.DEFAULT_LIMITS['io']

    def test_saved_record_requires_complete_normalized_limits(self):
        record = self.manager.submit('import', {'text': 'a'}, key='limits')
        path = self.manager.root / 'records/limits.json'
        for limits in (None, {}, {'io': 2}):
            atomic_json(path, dict(record, limits=limits))
            self.error('ASSET_JOB_CORRUPT', lambda: self.manager.status('limits'))
        record['limits']['io'] = 2.0
        atomic_json(path, record)
        self.assertIs(type(self.manager.status('limits')['limits']['io']), int)
        self.assertEqual(self.manager.run('limits', self.adapter)['status'], 'published')

    def test_stale_progress_after_resume_and_publication(self):
        contexts = []
        manager = self.manager
        manager.submit('import', {'text': 'a'}, key='late')

        class Capture(FileAdapter):
            def stage(self, context):
                contexts.append(context)
                if len(contexts) == 1:
                    raise RuntimeError('first attempt')
                with self_test.assertRaises(RigError):
                    contexts[0].progress(.3, 'stale')
                return super().stage(context)

        self_test = self
        adapter = Capture(self.adapter.destination)
        self.error('ASSET_JOB_ADAPTER', lambda: manager.run('late', adapter))
        manager.resume('late')
        result = manager.run('late', adapter)
        self.error('ASSET_JOB_PROGRESS', lambda: contexts[1].progress(.1, 'late'))
        self.assertEqual(manager.status('late'), result)

    def test_scan_error_and_unencodable_names(self):
        manager = self.manager
        manager.submit('import', {}, key='scan')
        stage = manager.root / 'staging/scan'
        stage.mkdir()
        (stage / 'blocked').mkdir()
        original = os.scandir

        def denied(path):
            if Path(path).name == 'blocked':
                raise PermissionError('denied')
            return original(path)

        with patch.object(os, 'scandir', denied):
            self.error('ASSET_JOB_PATH', lambda: manager._inventory('scan'))
        for dirs, files in [(['\udcff'], []), ([], ['\udcff'])]:
            with patch.object(os, 'walk', return_value=[(stage, dirs, files)]):
                self.error('ASSET_JOB_PATH', lambda: manager._inventory('scan'))
        if sys.platform.startswith('linux') and sys.getfilesystemencodeerrors() == 'surrogateescape':
            try:
                with open(os.fsencode(stage) + b'/invalid-\xff', 'wb'):
                    pass
            except OSError as exc:
                if exc.errno != errno.EILSEQ:
                    raise
            else:
                self.error('ASSET_JOB_PATH', lambda: manager.run('scan', self.adapter))
                self.assertEqual(manager.status('scan')['status'], 'failed')

    def test_scan_error_test_handles_non_linux_and_eilseq(self):
        real_open = open
        attempted = []

        def fail_with(code):
            def guarded_open(file, *args, **kwargs):
                if isinstance(file, bytes) and b'invalid-\xff' in file:
                    attempted.append(file)
                    raise OSError(code, os.strerror(code))
                return real_open(file, *args, **kwargs)
            return guarded_open

        for label, platform, errors in (
            ('macos-scan', 'darwin', 'surrogateescape'),
            ('strict-linux-scan', 'linux', 'strict'),
        ):
            self.manager = JobManager(self.root / label, create=True)
            with patch.object(sys, 'platform', platform), \
                    patch.object(sys, 'getfilesystemencodeerrors', return_value=errors), \
                    patch('builtins.open', side_effect=fail_with(errno.EILSEQ)):
                self.test_scan_error_and_unencodable_names()
        self.assertEqual(attempted, [])

        self.manager = JobManager(self.root / 'eilseq-scan', create=True)
        with patch.object(sys, 'platform', 'linux'), \
                patch.object(sys, 'getfilesystemencodeerrors', return_value='surrogateescape'), \
                patch('builtins.open', side_effect=fail_with(errno.EILSEQ)):
            self.test_scan_error_and_unencodable_names()
        self.assertEqual(len(attempted), 1)

        self.manager = JobManager(self.root / 'eacces-scan', create=True)
        with patch.object(sys, 'platform', 'linux'), \
                patch.object(sys, 'getfilesystemencodeerrors', return_value='surrogateescape'), \
                patch('builtins.open', side_effect=fail_with(errno.EACCES)):
            with self.assertRaises(OSError) as caught:
                self.test_scan_error_and_unencodable_names()
        self.assertEqual(caught.exception.errno, errno.EACCES)

    def test_resume_reverifies_restored_bytes_after_verifier_mutation(self):
        from hashlib import sha256

        class Changed(FileAdapter):
            def verify(self, context, staged):
                (context.stage_dir / staged['path']).write_bytes(b'b')
                return {'sha256': sha256(b'b').hexdigest(), 'bytes': 1}

        self.manager.submit('import', {'text': 'a'}, key='restore')
        changed = Changed(self.adapter.destination)
        self.error('ASSET_JOB_CHANGED', lambda: self.manager.run('restore', changed))
        self.assertFalse(self.adapter.destination.exists())
        failed = self.manager.status('restore')

        (self.root / 'jobs/staging/restore/exact.txt').write_bytes(b'a')
        self.manager.resume('restore')
        result = self.manager.run('restore', self.adapter)
        self.assertEqual(self.adapter.calls, ['verify', 'recover', 'publish'])
        self.assertIsNone(failed['verified'])
        self.assertEqual(result['receipt']['sha256'], sha256(b'a').hexdigest())
        self.assertEqual((self.adapter.destination / result['receipt']['file']).read_bytes(), b'a')

    def test_reused_adapter_dictionaries_keep_saved_stage_and_verify_inputs(self):
        from copy import deepcopy
        from hashlib import sha256

        sha_a = sha256(b'alpha').hexdigest()
        sha_b = sha256(b'beta').hexdigest()
        expected_staged = {'path': 'a.txt', 'sha256': sha_a, 'meta': {'file': 'a.txt'}}
        expected_verified = {'path': 'b.txt', 'sha256': sha_a, 'bytes': len(b'alpha'),
                             'meta': {'checked': 'a.txt'}}

        class ReusingAdapter(FileAdapter):
            def __init__(self, destination, *, fail_after_publish=False):
                super().__init__(destination)
                self.working = {}
                self.seen = {}
                self.fail_after_publish = fail_after_publish

            def stage(self, context):
                self.calls.append('stage')
                (context.stage_dir / 'a.txt').write_bytes(b'alpha')
                (context.stage_dir / 'b.txt').write_bytes(b'beta')
                self.working.clear()
                self.working.update({'path': 'a.txt', 'sha256': sha_a, 'meta': {'file': 'a.txt'}})
                return self.working

            def verify(self, context, staged):
                self.calls.append('verify')
                self.seen['verify_staged'] = deepcopy(staged)
                data = (context.stage_dir / staged['path']).read_bytes()
                assert sha256(data).hexdigest() == staged['sha256']
                staged['path'] = 'mutated-arg.txt'
                staged['meta']['file'] = 'mutated-arg.txt'
                self.working.clear()
                self.working.update({'path': 'b.txt', 'sha256': sha_a, 'bytes': len(data),
                                     'meta': {'checked': 'a.txt'}})
                return self.working

            def recover(self, context, staged, verified):
                self.seen['recover'] = (deepcopy(staged), deepcopy(verified))
                staged['path'] = 'mutated-recover.txt'
                verified['sha256'] = sha_b
                verified['meta']['checked'] = 'b.txt'
                self.working['path'] = 'b.txt'
                self.working['sha256'] = sha_b
                self.working['bytes'] = len(b'beta')
                self.working.setdefault('meta', {})['checked'] = 'b.txt'
                return super().recover(context, self.seen['recover'][0], self.seen['recover'][1])

            def publish(self, context, staged, verified):
                self.seen['publish'] = (deepcopy(staged), deepcopy(verified))
                receipt = super().publish(context, staged, verified)
                if self.fail_after_publish:
                    raise RuntimeError('lost receipt after publish')
                return receipt

        self.manager.submit('import', {'text': 'alpha'}, key='reuse-publish')
        direct = ReusingAdapter(self.adapter.destination)
        result = self.manager.run('reuse-publish', direct)
        self.assertEqual(result['status'], 'published')
        self.assertEqual(direct.seen['verify_staged'], expected_staged)
        self.assertEqual(direct.seen['recover'], (expected_staged, expected_verified))
        self.assertEqual(direct.seen['publish'], (expected_staged, expected_verified))
        self.assertEqual(result['staged']['data'], expected_staged)
        self.assertEqual(result['verified'], expected_verified)
        self.assertEqual(result['receipt']['sha256'], sha_a)
        self.assertEqual((self.adapter.destination / result['receipt']['file']).read_bytes(), b'alpha')

        self.manager.submit('import', {'text': 'alpha'}, key='reuse-recover')
        interrupted = ReusingAdapter(self.adapter.destination, fail_after_publish=True)
        self.error('ASSET_JOB_ADAPTER', lambda: self.manager.run('reuse-recover', interrupted))
        self.assertEqual(interrupted.seen['publish'], (expected_staged, expected_verified))

        reopened = JobManager(self.manager.root)
        reopened.resume('reuse-recover')
        observer = ReusingAdapter(self.adapter.destination)
        recovered = reopened.run('reuse-recover', observer)
        self.assertEqual(recovered['status'], 'published')
        self.assertEqual(observer.calls, ['recover'])
        self.assertEqual(observer.seen['recover'], (expected_staged, expected_verified))
        self.assertEqual(observer.seen['recover'], interrupted.seen['publish'])
        self.assertEqual(recovered['receipt']['sha256'], sha_a)
        self.assertEqual((self.adapter.destination / recovered['receipt']['file']).read_bytes(), b'alpha')

    def test_recovery_cannot_change_verified_bytes(self):
        class Changed(FileAdapter):
            def recover(self, context, staged, verified):
                (context.stage_dir / staged['path']).write_bytes(b'b')
                return {'status': 'unpublished'}

        self.manager.submit('import', {'text': 'a'}, key='edit')
        self.error('ASSET_JOB_CHANGED', lambda: self.manager.run('edit', Changed(self.adapter.destination)))
        self.assertFalse(self.adapter.destination.exists())

    def test_key_distinguishes_json_types(self):
        self.manager.submit('import', {'x': [True]}, key='typed')
        self.error('ASSET_JOB_CONFLICT', lambda: self.manager.submit('import', {'x': [1]}, key='typed'))

    def test_submit_keeps_request_when_caller_mutates_inputs_during_scan(self):
        manager = self.manager
        manager.submit('import', {'text': 'other'}, key='other')
        snapshot = manager._snapshot
        parameters = {'text': 'a', 'options': [{'size': 1}]}
        resources = ['cpu']
        estimates = {'bytes': 10}

        def mutate_during_scan():
            parameters['text'] = 'b'
            parameters['options'][0]['size'] = 2
            resources.clear()
            estimates['bytes'] = -1
            return snapshot()

        with patch.object(manager, '_snapshot', mutate_during_scan):
            submitted = manager.submit('import', parameters, resources=resources,
                                       estimates=estimates, key='shared')

        reopened = JobManager(manager.root)
        self.assertEqual([r['id'] for r in reopened.list()], ['other', 'shared'])
        self.assertEqual(reopened.status('shared'), submitted)
        self.assertEqual(submitted['parameters'], {'text': 'a', 'options': [{'size': 1}]})
        self.assertEqual(submitted['resources'], ['cpu'])
        self.assertEqual(submitted['estimates'], {'bytes': 10})
        self.assertEqual(reopened.run('other', self.adapter)['status'], 'published')
        self.assertEqual(reopened.submit('import', {}, key='next')['sequence'], 2)

    def test_submit_compares_original_request_on_key_retry(self):
        manager = self.manager
        saved = manager.submit('import', {'text': 'a'}, key='same', estimates={'bytes': 10})
        snapshot = manager._snapshot
        parameters = {'text': 'a'}
        resources = ['io']
        estimates = {'bytes': 10}

        def mutate_during_scan():
            parameters['text'] = 'b'
            resources[0] = 'cpu'
            estimates['bytes'] = 20
            return snapshot()

        with patch.object(manager, '_snapshot', mutate_during_scan):
            retry = manager.submit('import', parameters, resources=resources,
                                   estimates=estimates, key='same')
        self.assertEqual(retry, saved)

    def test_reserve_receipt_before_authorizing_publication(self):
        manager = JobManager(self.root / 'tight', create=True, limits={'journal_bytes': 4096})
        manager.submit('import', {'text': 'a'}, key='tight')
        with patch.object(self.adapter, 'verify', return_value={'large': 'x' * 2050}):
            self.error('ASSET_JOB_LIMIT', lambda: manager.run('tight', self.adapter))
        self.assertNotIn('publish', self.adapter.calls)
        self.assertEqual(manager.status('tight')['status'], 'failed')

    def test_near_full_history_allows_repeated_recovery_at_ceiling(self):
        manager = JobManager(self.root / 'tight', create=True,
                             limits={'journal_bytes': 2300, 'attempts': 1})
        manager.submit('import', {'text': 'a'}, key='tight')

        class Lost(FileAdapter):
            def publish(self, *args):
                super().publish(*args)
                raise RuntimeError('lost receipt')

        self.error('ASSET_JOB_ADAPTER', lambda: manager.run('tight', Lost(self.adapter.destination)))
        for _ in range(6):
            manager.resume('tight')
            with patch.object(self.adapter, 'recover', return_value={'status': 'unknown'}):
                self.error('ASSET_JOB_RECOVERY', lambda: manager.run('tight', self.adapter))
        manager.resume('tight')
        result = manager.run('tight', self.adapter)
        self.assertEqual(result['attempts'], 1)
        self.assertEqual(result['receipt']['token'], 'tight')
        self.assertEqual(self.adapter.calls, ['recover'])

    def test_exhausted_receipt_recovery_and_holds(self):
        manager = JobManager(self.root / 'one', limits={'attempts': 1}, create=True)
        manager.submit('preview', {'text': 'immutable'}, key='last')
        class ReceiptException(FileAdapter):
            def publish(self, *args):
                super().publish(*args)
                raise RuntimeError('receipt interrupted')
        self.error('ASSET_JOB_ADAPTER', lambda: manager.run('last', ReceiptException(self.root / 'published')))
        self.error('ASSET_JOB_RECOVERY', lambda: manager.cancel('last'))
        manager.resume('last')
        class Ambiguous(FileAdapter):
            def recover(self, *args):
                self.calls.append('recover')
                return {'status': 'unknown'}
        ambiguous = Ambiguous(self.root / 'published')
        self.error('ASSET_JOB_RECOVERY', lambda: manager.run('last', ambiguous))
        self.assertEqual(ambiguous.calls, ['recover'])
        self.error('ASSET_JOB_RECOVERY', lambda: manager.cancel('last'))
        manager.resume('last')
        class Unpublished(FileAdapter):
            def recover(self, *args):
                self.calls.append('recover')
                return {'status': 'unpublished'}
        unpublished = Unpublished(self.root / 'published')
        self.error('ASSET_JOB_ATTEMPTS', lambda: manager.run('last', unpublished))
        self.assertEqual(unpublished.calls, ['recover'])
        manager.resume('last')
        result = manager.run('last', self.adapter)
        self.assertEqual(result['status'], 'published')
        self.assertEqual(result['attempts'], 1)
        self.assertEqual(self.adapter.calls, ['recover'])
        self.assertEqual(len(list(self.adapter.destination.glob('*.txt'))), 1)

    def test_exhausted_receipt_is_recovered_without_another_attempt(self):
        manager = JobManager(self.root / 'one', limits={'attempts': 1}, create=True)
        manager.submit('preview', {'text': 'immutable'}, key='last')
        class ReceiptException(FileAdapter):
            def publish(self, *args):
                super().publish(*args)
                raise RuntimeError('receipt interrupted')
        self.error('ASSET_JOB_ADAPTER', lambda: manager.run('last', ReceiptException(self.root / 'published')))
        manager.resume('last')
        result = manager.run('last', self.adapter)
        self.assertEqual(result['status'], 'published')
        self.assertEqual(result['attempts'], 1)
        self.assertEqual(self.adapter.calls, ['recover'])

    def test_exhausted_unstaged_work_cannot_resume(self):
        manager = JobManager(self.root / 'one', limits={'attempts': 1}, create=True)
        manager.submit('preview', {'text': 'input'}, key='last')
        class Failure(FileAdapter):
            def stage(self, context): raise RuntimeError('stage failed')
        self.error('ASSET_JOB_ADAPTER', lambda: manager.run('last', Failure(self.root / 'published')))
        self.error('ASSET_JOB_ATTEMPTS', lambda: manager.resume('last'))

    def test_real_exact_publication_idempotency_and_fifo(self):
        first = self.manager.submit('import', {'text': 'source bytes'}, key='one')
        self.assertEqual(first, self.manager.submit('import', {'text': 'source bytes'}, key='one'))
        self.error('ASSET_JOB_CONFLICT', lambda: self.manager.submit('import', {'text': 'other'}, key='one'))
        self.manager.submit('preview', {'text': 'next'}, key='two')
        self.error('ASSET_JOB_QUEUED', lambda: self.manager.run('two', self.adapter))
        self.assertEqual([r['queue_position'] for r in self.manager.list()], [1, 2])
        result = self.manager.run('one', self.adapter)
        self.assertEqual(result['status'], 'published')
        self.assertEqual((self.adapter.destination / result['receipt']['file']).read_bytes(), b'source bytes')
        self.assertEqual(self.manager.run('one', self.adapter), result)
        self.assertEqual(self.adapter.calls, ['stage', 'verify', 'recover', 'publish'])
        self.assertEqual(self.manager.run('two', self.adapter)['status'], 'published')
        self.error('ASSET_JOB_PUBLISHED', lambda: self.manager.cancel('one'))

    def test_cancel_before_start_then_explicit_resume(self):
        self.manager.submit('preview', {'text': 'preserved'}, key='cancel')
        self.manager.cancel('cancel')
        self.error('ASSET_JOB_CANCELLED', lambda: self.manager.run('cancel', self.adapter))
        self.assertEqual(self.adapter.calls, [])
        self.manager.resume('cancel')
        self.assertEqual(self.manager.run('cancel', self.adapter)['status'], 'published')

    def test_cooperative_cancel_after_staging_never_publishes(self):
        manager = self.manager
        class Cancel(FileAdapter):
            def verify(self, context, staged):
                manager.cancel(context.id)
                return super().verify(context, staged)
        self.manager.submit('import', {'text': 'original'}, key='cancel')
        adapter = Cancel(self.root / 'published')
        self.error('ASSET_JOB_CANCELLED', lambda: self.manager.run('cancel', adapter))
        self.assertFalse(adapter.destination.exists())
        self.assertEqual(self.manager.status('cancel')['status'], 'cancelled')
        self.assertEqual((self.root / 'jobs/staging/cancel/exact.txt').read_bytes(), b'original')
        self.manager.resume('cancel')
        self.assertEqual(self.manager.run('cancel', self.adapter)['status'], 'published')
        self.assertNotIn('stage', self.adapter.calls)

    def test_real_process_exit_after_publication_recovers_without_duplicate(self):
        self.manager.submit('archive', {'text': 'immutable'}, key='crash')
        code = """
import sys
from pathlib import Path
from asset_library_jobs import JobManager
from test_asset_library_job_journal import FileAdapter
root=Path(sys.argv[1])
JobManager(root/'jobs').run('crash',FileAdapter(root/'published',crash='published'))
"""
        completed = subprocess.run([sys.executable, '-c', code, str(self.root)], check=False,
                                   env=child_environment())
        self.assertEqual(completed.returncode, 72)
        self.assertEqual(self.manager.status('crash')['status'], 'interrupted')
        self.manager.resume('crash')
        result = self.manager.run('crash', self.adapter)
        self.assertEqual(result['status'], 'published')
        self.assertEqual(self.adapter.calls, ['recover'])
        self.assertEqual(len(list(self.adapter.destination.glob('*.txt'))), 1)
        self.assertEqual(result['attempts'], 2)

    def test_process_exit_at_staged_and_verified_checkpoints(self):
        for checkpoint in ('staged', 'verified'):
            with self.subTest(checkpoint=checkpoint):
                name = 'exit-' + checkpoint
                self.manager.submit('preview', {'text': checkpoint}, key=name)
                code = """
import os,sys
from pathlib import Path
from asset_library_jobs import JobManager
from test_asset_library_job_journal import FileAdapter
class CrashManager(JobManager):
 def _transition(self, identifier, state, **changes):
  result=super()._transition(identifier,state,**changes)
  if state==sys.argv[2]:os._exit(73)
  return result
root=Path(sys.argv[1]);CrashManager(root/'jobs').run(sys.argv[3],FileAdapter(root/'published'))
"""
                result = subprocess.run([sys.executable, '-c', code, str(self.root), checkpoint, name],
                                        env=child_environment())
                self.assertEqual(result.returncode, 73)
                self.assertEqual(self.manager.status(name)['status'], 'interrupted')
                self.manager.resume(name)
                adapter = FileAdapter(self.root / 'published')
                result = self.manager.run(name, adapter)
                self.assertEqual(result['status'], 'published')
                self.assertNotIn('stage', adapter.calls)
                self.assertEqual('verify' in adapter.calls, checkpoint == 'staged')
                self.assertEqual((adapter.destination / result['receipt']['file']).read_bytes(), checkpoint.encode())

    def test_integral_float_limits_and_oversized_numbers(self):
        manager = JobManager(self.root / 'numeric', create=True,
                             limits={'io': 1.0, 'journal_bytes': 65536.0, 'attempts': 1.0})
        reopened = JobManager(self.root / 'numeric')
        self.assertIs(type(reopened.limits['io']), int)
        self.assertIs(type(reopened.limits['journal_bytes']), int)
        manager.submit('preview', {'text': 'numeric'}, key='numeric')
        self.assertEqual(reopened.run('numeric', self.adapter)['status'], 'published')
        for value in (10**1000, float('inf'), float('nan'), True, 1.5):
            with self.subTest(value_type=type(value).__name__):
                self.error('ASSET_JOB_LIMIT', lambda: JobManager(self.root / 'numeric', limits={'io': value}))
        self.error('ASSET_JOB_ESTIMATE', lambda: manager.submit('preview', {}, estimates={'bytes': 10**1000}))

    def test_runtime_failure_and_durable_pool_configuration(self):
        manager = JobManager(self.root / 'short', limits={'runtime_seconds': 1, 'io': 1}, create=True)
        manager.submit('import', {'text': 'slow'}, key='slow')
        self.assertEqual(JobManager(self.root / 'short').limits['io'], 1)
        self.error('ASSET_JOB_LIMIT', lambda: JobManager(self.root / 'short', limits={'io': 2}))
        class Slow(FileAdapter):
            def stage(self, context):
                time.sleep(1.05)
                context.check_cancelled()
                return super().stage(context)
        adapter = Slow(self.root / 'published')
        self.error('ASSET_JOB_TIMEOUT', lambda: manager.run('slow', adapter))
        self.assertFalse(adapter.destination.exists())
        self.assertEqual(manager.status('slow')['status'], 'failed')
        self.assertEqual(manager.status('slow')['error']['code'], 'ASSET_JOB_TIMEOUT')

    def test_retained_staging_tamper_and_ambiguous_publisher_fail_closed(self):
        class Ambiguous(FileAdapter):
            def recover(self, context, staged, verified):
                return {'status': 'unknown'}
        self.manager.submit('index', {'text': 'input'}, key='ambiguous')
        adapter = Ambiguous(self.root / 'published')
        self.error('ASSET_JOB_RECOVERY', lambda: self.manager.run('ambiguous', adapter))
        self.assertFalse(adapter.destination.exists())
        (self.root / 'jobs/staging/ambiguous/exact.txt').write_bytes(b'mutated')
        self.manager.resume('ambiguous')
        self.error('ASSET_JOB_CHANGED', lambda: self.manager.run('ambiguous', self.adapter))
        self.assertEqual(self.adapter.calls, [])

    def test_resource_slots_release_on_worker_exit_and_bound_concurrency(self):
        self.manager.submit('import', {'text': 'one'}, resources=['blender'], key='first')
        self.manager.submit('import', {'text': 'two'}, resources=['blender'], key='second')
        code = """
import sys,time
from pathlib import Path
from asset_library_jobs import JobManager
from test_asset_library_job_journal import FileAdapter
class Blocking(FileAdapter):
 def stage(self,c):
  (Path(sys.argv[1])/'started').write_text('yes')
  time.sleep(30)
root=Path(sys.argv[1]);JobManager(root/'jobs').run('first',Blocking(root/'published'))
"""
        worker = subprocess.Popen([sys.executable, '-c', code, str(self.root)],
                                  env=child_environment())
        try:
            deadline = time.monotonic() + 5
            while not (self.root / 'started').exists() and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertTrue((self.root / 'started').exists())
            self.assertEqual(self.manager.status('first')['status'], 'running')
            self.error('ASSET_JOB_BUSY', lambda: self.manager.run('second', self.adapter))
        finally:
            worker.kill(); worker.wait(timeout=5)
        self.assertEqual(self.manager.status('first')['status'], 'interrupted')
        self.assertEqual(self.manager.run('second', self.adapter)['status'], 'published')

    def test_limits_paths_bad_data_and_runtime(self):
        self.error('ASSET_JOB_ID', lambda: self.manager.submit('../bad', {}))
        self.error('ASSET_JOB_JSON', lambda: self.manager.submit('import', {'x': float('nan')}))
        self.error('ASSET_JOB_JSON', lambda: self.manager.submit('import', {1: 'non-string'}))
        self.error('ASSET_JOB_RESOURCE', lambda: self.manager.submit('import', {}, resources=[{}]))
        self.error('ASSET_JOB_LIMIT', lambda: JobManager(self.root / 'jobs', limits={'blender': 9}))
        self.error('ASSET_JOB_LIMIT', lambda: JobManager(self.root / 'jobs', limits={'runtime_seconds': True}))
        limited = JobManager(self.root / 'limited', limits={'stage_bytes': 2}, create=True)
        limited.submit('import', {'text': 'long'}, key='large')
        self.error('ASSET_JOB_LIMIT', lambda: limited.run('large', self.adapter))
        self.assertFalse(self.adapter.destination.exists())
        if os.name == 'posix':
            (self.root / 'alias').symlink_to(self.root / 'jobs', target_is_directory=True)
            self.error('ASSET_JOB_PATH', lambda: JobManager(self.root / 'alias'))

    def test_corrupt_record_and_stage_links_reject(self):
        self.manager.submit('import', {'text': 'bytes'}, key='bad')
        record = self.root / 'jobs/records/bad.json'
        value = json.loads(record.read_text());value['parameters']['text'] = 'changed'
        atomic_json(record, value)
        self.error('ASSET_JOB_CORRUPT', lambda: self.manager.status('bad'))
        if os.name == 'posix':
            self.manager = JobManager(self.root / 'links', create=True)
            self.manager.submit('import', {'text': 'bytes'}, key='linked')
            class Linked(FileAdapter):
                def stage(self, context):
                    outside = context.manager.root.parent / 'outside';outside.write_bytes(b'outside')
                    (context.stage_dir / 'link').symlink_to(outside)
                    return {}
            self.error('ASSET_JOB_PATH', lambda: self.manager.run('linked', Linked(self.root / 'published')))

    def test_reopen_requires_staging_for_verification_and_receipt_for_publication(self):
        self.manager.submit('import', {'text': 'original'}, key='proof')
        published = self.manager.run('proof', self.adapter)
        path = self.manager.root / 'records/proof.json'
        failed = dict(published, status='failed', receipt=None)
        self.adapter.calls.clear()
        for damaged in (dict(failed, staged=None),
                        dict(failed, staged={'data': {}, 'inventory': None}),
                        dict(failed, status='staged', staged=None, verified=None),
                        dict(failed, status='publishing', verified=None),
                        dict(published, status='failed'),
                        dict(published, receipt=None),
                        dict(published, verified=None)):
            with self.subTest(status=damaged['status'], staged=damaged['staged']):
                atomic_json(path, damaged)
                reopened = JobManager(self.manager.root)
                self.error('ASSET_JOB_CORRUPT', lambda: reopened.resume('proof'))
                self.error('ASSET_JOB_CORRUPT', lambda: reopened.run('proof', self.adapter))
                self.assertEqual(self.adapter.calls, [])

    def test_saved_counts_use_integral_configured_ranges(self):
        manager = JobManager(self.root / 'small', create=True, limits={'attempts': 2, 'jobs': 3})
        record = manager.submit('import', {}, key='count')
        path = manager.root / 'records/count.json'
        for field, bad in [('attempts', 1.5), ('attempts', 3), ('sequence', .5),
                           ('sequence', 3), ('attempts', True), ('sequence', -1)]:
            with self.subTest(field=field, value=bad):
                atomic_json(path, dict(record, **{field: bad}))
                reopened = JobManager(manager.root)
                self.error('ASSET_JOB_CORRUPT', lambda: reopened.status('count'))
        atomic_json(path, dict(record, attempts=2.0, sequence=1.0))
        saved = manager.status('count')
        for field in ('attempts', 'sequence'):
            self.assertIs(type(saved[field]), int)
        self.assertEqual(manager.submit('import', {}, key='last')['sequence'], 2)

    def test_sequence_exhaustion_with_space_never_commits_invalid_job(self):
        manager = JobManager(self.root / 'gap', create=True, limits={'jobs': 2})
        record = manager.submit('import', {}, key='existing')
        atomic_json(manager.root / 'records/existing.json', dict(record, sequence=1))
        self.assertEqual(manager.submit('import', {}, key='existing')['sequence'], 1)
        self.error('ASSET_JOB_LIMIT', lambda: manager.submit('import', {}, key='overflow'))
        self.assertFalse((manager.root / 'records/overflow.json').exists())
        self.assertEqual([r['id'] for r in manager.list()], ['existing'])

    def test_json_stops_encoding_repeated_strings_at_utf8_budget(self):
        original = json.JSONEncoder.iterencode
        chunks = []

        def track(encoder, value, **kwargs):
            for chunk in original(encoder, value, **kwargs):
                chunks.append(chunk)
                yield chunk

        repeated = ['é' * 32] * 256
        with patch.object(json.JSONEncoder, 'iterencode', track):
            self.error('ASSET_JOB_LIMIT', lambda: jobs._json(repeated, 100))
        sizes = [len(chunk.encode('utf-8')) for chunk in chunks]
        self.assertGreater(sum(sizes), 100)
        self.assertLessEqual(sum(sizes[:-1]), 100)
        self.assertLess(sum(map(len, chunks)), 100)

    def test_persisted_json_budget_preserves_recoverable_record(self):
        self.manager.submit('preview', {'text': 'retained'}, key='oversized')
        path = self.root / 'jobs/records/oversized.json'
        before = path.read_bytes()
        record = self.manager.status('oversized')
        nested = [0] * 60000
        for _ in range(10):
            nested = [nested]
        record['staged'] = {'data': {'nested': nested}, 'inventory': []}
        self.assertLess(len(json.dumps(record).encode()), self.manager.limits['journal_bytes'])
        encoded = (json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
        self.assertGreater(len(encoded), self.manager.limits['journal_bytes'])
        self.error('ASSET_JOB_LIMIT', lambda: self.manager._write(record))
        self.assertEqual(path.read_bytes(), before)
        class Oversized(FileAdapter):
            def stage(self, context):
                super().stage(context)
                return {'nested': nested}
        self.error('ASSET_JOB_LIMIT', lambda: self.manager.run('oversized', Oversized(self.root / 'published')))
        reopened = JobManager(self.root / 'jobs')
        self.assertEqual(reopened.status('oversized')['status'], 'failed')
        self.assertLessEqual(path.stat().st_size, reopened.limits['journal_bytes'])
        reopened.resume('oversized')
        self.assertEqual(reopened.run('oversized', self.adapter)['status'], 'published')

    def test_process_exit_during_atomic_write_keeps_jobs_usable(self):
        self.manager.submit('preview', {'text': 'interrupted write'}, key='crash-write')
        code = """
import json,os,sys
from pathlib import Path
import rig_errors
from asset_library_jobs import JobManager
from test_asset_library_job_journal import FileAdapter
original_replace = rig_errors.os.replace
def interrupted_replace(source, destination):
 if Path(destination).name == 'crash-write.json' and json.loads(Path(source).read_text())['status'] == 'staged':
  os._exit(74)
 return original_replace(source, destination)
rig_errors.os.replace = interrupted_replace
root=Path(sys.argv[1])
JobManager(root/'jobs').run('crash-write',FileAdapter(root/'published'))
"""
        child = subprocess.run([sys.executable, '-c', code, str(self.root)],
                               check=False, env=child_environment(), timeout=15)
        self.assertEqual(child.returncode, 74)
        temporaries = list((self.root / 'jobs/records').glob('.crash-write.json-*.tmp'))
        self.assertEqual(len(temporaries), 1)
        retained = temporaries[0].read_bytes()
        self.assertEqual(json.loads(retained)['status'], 'staged')
        reopened = JobManager(self.root / 'jobs')
        self.assertEqual([r['id'] for r in reopened.list()], ['crash-write'])
        self.assertEqual(reopened.status('crash-write')['status'], 'interrupted')
        reopened.submit('preview', {'text': 'independent'}, key='independent')
        self.assertEqual(reopened.run('independent', self.adapter)['status'], 'published')
        reopened.resume('crash-write')
        result = reopened.run('crash-write', self.adapter)
        self.assertEqual(result['status'], 'published')
        self.assertEqual((self.adapter.destination / result['receipt']['file']).read_bytes(), b'interrupted write')
        self.assertEqual(temporaries[0].read_bytes(), retained)
        self.assertEqual(len(reopened.list()), 2)

    def test_atomic_temporary_recognition_rejects_unrelated_entries(self):
        records = self.root / 'jobs/records'
        malformed = records / '.unrelated.tmp'
        malformed.write_bytes(b'unrelated')
        self.error('ASSET_JOB_CORRUPT', self.manager.list)
        self.assertEqual(malformed.read_bytes(), b'unrelated')
        malformed.unlink()
        temporary = records / '.pending.json-abcdefgh.tmp'
        temporary.mkdir()
        self.error('ASSET_JOB_CORRUPT', self.manager.list)
        temporary.rmdir()
        if os.name == 'posix':
            outside = self.root / 'original'
            outside.write_bytes(b'original')
            temporary.symlink_to(outside)
            self.error('ASSET_JOB_PATH', self.manager.list)
            self.assertEqual(outside.read_bytes(), b'original')
            temporary.unlink()
            temporary.write_bytes(b'unfinished')
            temporary.chmod(0o644)
            self.error('ASSET_JOB_CORRUPT', self.manager.list)
            self.assertEqual(temporary.read_bytes(), b'unfinished')

    def test_atomic_temporary_enumeration_is_bounded_and_non_destructive(self):
        from unittest.mock import patch
        records = self.root / 'jobs/records'
        for suffix in ('aaaaaaaa', 'bbbbbbbb'):
            path = records / ('.pending.json-' + suffix + '.tmp')
            path.write_bytes(b'partial')
            path.chmod(0o600)
        with patch('asset_library_jobs.MAX_ATOMIC_TEMPORARIES', 1):
            self.error('ASSET_JOB_LIMIT', self.manager.list)
        self.assertEqual(self.manager.list(), [])
        self.assertEqual(sorted(p.read_bytes() for p in records.iterdir()), [b'partial', b'partial'])
        self.manager.submit('preview', {'text': 'still usable'}, key='new')
        self.assertEqual(self.manager.run('new', self.adapter)['status'], 'published')

    def test_invalid_identifiers_have_no_filesystem_side_effects(self):
        from asset_library_jobs import JobContext
        invalid = (str(self.root / 'outside' / 'absolute'), '../../outside/traversal',
                   '../outside', '', 'UPPER', 'bad.name', None, 1,
                   'nul', 'con', 'prn', 'aux', 'com0', 'com1', 'com9', 'lpt0', 'lpt1', 'lpt9')
        operations = (
            self.manager.status, self.manager.cancel, self.manager.resume,
            lambda identifier: self.manager.run(identifier, self.adapter),
            lambda identifier: JobContext(self.manager, identifier, time.monotonic() + 10),
        )
        before = {p.relative_to(self.root) for p in self.root.rglob('*')}
        with patch.object(jobs, '_safe_tree', side_effect=AssertionError('path accessed')), \
                patch.object(jobs, '_lock', side_effect=AssertionError('lock requested')):
            for identifier in invalid:
                for operation in operations:
                    with self.subTest(identifier=identifier, operation=operation):
                        self.error('ASSET_JOB_ID', lambda: operation(identifier))
                        self.assertEqual({p.relative_to(self.root) for p in self.root.rglob('*')}, before)
                if identifier is not None:  # None requests an automatically generated key.
                    with self.subTest(identifier=identifier, operation='submit'):
                        self.error('ASSET_JOB_ID', lambda: self.manager.submit('preview', {}, key=identifier))
                        self.assertEqual({p.relative_to(self.root) for p in self.root.rglob('*')}, before)
        self.assertEqual(self.adapter.calls, [])

    def test_context_revalidates_changed_id_before_staging_or_returning_token(self):
        context = jobs.JobContext(self.manager, 'one', time.monotonic() + 10)
        context.id = '../../outside'
        with self.subTest(access='token'):
            self.error('ASSET_JOB_ID', lambda: context.token)
        with self.subTest(access='stage_dir'):
            self.error('ASSET_JOB_ID', lambda: context.stage_dir)
        self.assertFalse((self.root / 'outside').exists())

    def test_record_inventory_rejects_device_ids_before_inspection(self):
        from types import SimpleNamespace
        # Simulate a store copied from another OS without touching a device on Windows.
        lstat = Path.lstat

        def check_entry(path):
            self.assertNotEqual(path, entry.path)
            return lstat(path)

        for name in ('nul.json', '.com1.json-abcdefgh.tmp'):
            with self.subTest(name=name), patch.object(os, 'scandir') as scan, \
                    patch.object(Path, 'lstat', check_entry):
                entry = SimpleNamespace(path=self.manager.root / 'records' / name)
                scan.return_value.__enter__.return_value = [entry]
                self.error('ASSET_JOB_CORRUPT', self.manager.list)

    def test_private_store_permissions_and_ownership(self):
        parent = self.root / 'shared-parent'
        parent.mkdir()
        if os.name != 'nt':
            parent.chmod(0o755)
            previous_umask = os.umask(0o022)
            try:
                store = parent / 'private-jobs'
                manager = JobManager(store, create=True)
                self.assertEqual(stat.S_IMODE(store.lstat().st_mode), 0o700)
                for name in ('records', 'staging', 'leases', 'slots', 'cancel'):
                    self.assertEqual(stat.S_IMODE((store / name).lstat().st_mode), 0o700)

                class CancelAfterStage(FileAdapter):
                    def verify(self, context, staged):
                        manager.cancel(context.id)
                        return super().verify(context, staged)

                manager.submit('import', {'text': 'secret bytes'}, key='secret')
                self.error('ASSET_JOB_CANCELLED', lambda: manager.run('secret', CancelAfterStage(self.root / 'pub')))
                self.assertEqual(stat.S_IMODE(store.lstat().st_mode), 0o700)
                self.assertEqual(stat.S_IMODE((store / 'staging/secret').lstat().st_mode), 0o700)
                self.assertEqual((store / 'staging/secret/exact.txt').read_bytes(), b'secret bytes')

                loose = parent / 'existing-loose'
                loose.mkdir()
                loose.chmod(0o755)
                self.error('ASSET_JOB_PATH', lambda: JobManager(loose, create=True))
                self.assertEqual(list(loose.iterdir()), [])

                store.chmod(0o755)
                try:
                    self.error('ASSET_JOB_PATH', lambda: JobManager(store))
                    self.error('ASSET_JOB_PATH', lambda: JobManager(store, create=True))
                finally:
                    store.chmod(0o700)
                self.assertEqual(JobManager(store).status('secret')['status'], 'cancelled')

                staging = store / 'staging'
                staging.chmod(0o755)
                try:
                    self.error('ASSET_JOB_PATH', lambda: JobManager(store))
                finally:
                    staging.chmod(0o700)

                with patch.object(os, 'geteuid', return_value=os.geteuid() + 1):
                    self.error('ASSET_JOB_PATH', lambda: JobManager(store))
                    self.error('ASSET_JOB_PATH', lambda: JobManager(store, create=True))
            finally:
                os.umask(previous_umask)
        else:
            store = parent / 'private-jobs'
            manager = JobManager(store, create=True)
            self.assertEqual(JobManager(store).list(), [])

    def test_queued_cancel_is_single_commit_and_keeps_first_attempt(self):
        store = self.root / 'cancel-atomic'
        manager = JobManager(store, limits={'attempts': 1}, create=True)
        manager.submit('import', {'text': 'one'}, key='one')
        manager.submit('import', {'text': 'two'}, key='two')

        code = """
import os, sys
import rig_errors
from asset_library_jobs import JobManager
mode = sys.argv[2]
original_replace = rig_errors.os.replace
def stop_on_first_replace(source, destination):
    if mode == 'before':
        os._exit(76)
    original_replace(source, destination)
    os._exit(77)
rig_errors.os.replace = stop_on_first_replace
JobManager(sys.argv[1]).cancel('one')
"""
        before = subprocess.run([sys.executable, '-c', code, str(store), 'before'],
                                check=False, env=child_environment(), timeout=15)
        self.assertEqual(before.returncode, 76)
        self.assertFalse((store / 'cancel/one.json').exists())
        self.assertEqual(manager.status('one')['status'], 'queued')
        self.assertEqual(manager.status('one')['attempts'], 0)

        after = subprocess.run([sys.executable, '-c', code, str(store), 'after'],
                               check=False, env=child_environment(), timeout=15)
        self.assertEqual(after.returncode, 77)
        self.assertFalse((store / 'cancel/one.json').exists())
        self.assertEqual(manager.status('one')['status'], 'cancelled')
        self.assertEqual(manager.status('one')['attempts'], 0)
        self.assertEqual(manager.run('two', self.adapter)['status'], 'published')
        self.adapter.calls.clear()
        self.error('ASSET_JOB_CANCELLED', lambda: manager.run('one', self.adapter))
        self.assertEqual(self.adapter.calls, [])
        self.assertEqual(manager.status('one')['attempts'], 0)
        manager.resume('one')
        result = manager.run('one', self.adapter)
        self.assertEqual(result['status'], 'published')
        self.assertEqual(result['attempts'], 1)

        # Also reconcile a pre-existing pending cancel marker on a queued record.
        pending_store = self.root / 'cancel-pending'
        pending = JobManager(pending_store, limits={'attempts': 1}, create=True)
        pending.submit('import', {'text': 'first'}, key='one')
        pending.submit('import', {'text': 'second'}, key='two')
        atomic_json(pending_store / 'cancel/one.json', {'id': 'one', 'at': '2026-01-01T00:00:00Z'})
        adapter = FileAdapter(self.root / 'published-pending')
        self.assertEqual(pending.run('two', adapter)['status'], 'published')
        adapter.calls.clear()
        self.error('ASSET_JOB_CANCELLED', lambda: pending.run('one', adapter))
        self.assertEqual(adapter.calls, [])
        self.assertEqual(pending.status('one')['status'], 'cancelled')
        self.assertEqual(pending.status('one')['attempts'], 0)
        pending.resume('one')
        recovered = pending.run('one', adapter)
        self.assertEqual(recovered['status'], 'published')
        self.assertEqual(recovered['attempts'], 1)

        pending.submit('import', {'text': 'third'}, key='three')
        atomic_json(pending_store / 'cancel/three.json', {'id': 'three', 'at': '2026-01-01T00:00:00Z'})
        self.assertEqual(pending.status('three')['status'], 'cancelled')
        self.assertEqual(pending.status('three')['attempts'], 0)

    def test_raw_rounded_fractional_json_tokens_are_rejected(self):
        store = self.root / 'raw-json'
        manager = JobManager(store, limits={'io': 2, 'attempts': 2, 'jobs': 4}, create=True)
        manager.submit('import', {'text': 'ok', 'scale': 1e23}, key='raw')
        reopened = JobManager(store)
        loaded = reopened.status('raw')
        self.assertIs(type(loaded['parameters']['scale']), float)
        self.assertEqual(loaded['parameters']['scale'], 1e23)

        config_path = store / 'config.json'
        original_config = config_path.read_text(encoding='utf-8')
        for bad_token in ('1.99999999999999999', '1.0000000000000001', '1e-400'):
            with self.subTest(target='config', token=bad_token):
                config_path.write_text(original_config.replace('"io": 2,', f'"io": {bad_token},', 1),
                                       encoding='utf-8')
                self.error('ASSET_JOB_CORRUPT', lambda: JobManager(store))
        config_path.write_text(
            original_config.replace('"io": 2,', '"io": 2.0,', 1).replace('"attempts": 2,', '"attempts": 1.0,', 1),
            encoding='utf-8')
        control = JobManager(store)
        self.assertIs(type(control.limits['io']), int)
        self.assertEqual(control.limits['io'], 2)
        self.assertIs(type(control.limits['attempts']), int)
        self.assertEqual(control.limits['attempts'], 1)
        config_path.write_text(original_config, encoding='utf-8')

        record_path = store / 'records/raw.json'
        original_record = record_path.read_text(encoding='utf-8')
        for field, bad_token in (
            ('"attempts": 0,', '"attempts": 1e-400,'),
            ('"attempts": 0,', '"attempts": 1.99999999999999999,'),
            ('"sequence": 0,', '"sequence": 1e-400,'),
            ('"sequence": 0,', '"sequence": 0.99999999999999999,'),
        ):
            with self.subTest(target='record-count', replacement=bad_token):
                record_path.write_text(original_record.replace(field, bad_token, 1), encoding='utf-8')
                self.error('ASSET_JOB_CORRUPT', lambda: JobManager(store).status('raw'))
        record_path.write_text(original_record.replace('"io": 2,', '"io": 1.99999999999999999,', 1),
                               encoding='utf-8')
        self.error('ASSET_JOB_LIMIT', lambda: JobManager(store).status('raw'))

        record_path.write_text(
            original_record.replace('"attempts": 0,', '"attempts": 1.0,', 1)
                           .replace('"sequence": 0,', '"sequence": 2.0,', 1)
                           .replace('"io": 2,', '"io": 2.0,', 1),
            encoding='utf-8')
        saved = JobManager(store).status('raw')
        self.assertIs(type(saved['attempts']), int)
        self.assertEqual(saved['attempts'], 1)
        self.assertIs(type(saved['sequence']), int)
        self.assertEqual(saved['sequence'], 2)
        self.assertIs(type(saved['limits']['io']), int)
        self.assertEqual(saved['limits']['io'], 2)
        self.assertEqual(JobManager(store).run('raw', self.adapter)['status'], 'published')


if __name__ == '__main__':
    unittest.main()
