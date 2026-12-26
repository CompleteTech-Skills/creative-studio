"""Real files and processes against the local artifact cache; no build tool runs."""
from contextlib import contextmanager
import errno
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import studio_artifact_cache as module
from rig_errors import RigError, job_lock
from studio_artifact_cache import ArtifactCache, cache_key

DIGEST = hashlib.sha256(b'input').hexdigest()


def key(name):
    return cache_key('test.build', {'source': DIGEST}, {'name': name}, 'tool 1')


class KeyTests(unittest.TestCase):
    def fields(self, **changes):
        return dict(dict(operation='opencad.tessellate', input_hashes={'model.step': DIGEST},
                         params={'deflection': .1, 'parts': ['a', 'b']}, tool_version='FreeCAD 1.0'), **changes)

    def test_key_is_canonical_and_depends_on_every_field(self):
        base = cache_key(**self.fields())
        self.assertEqual(base, 'cda4f846229614b9c46753d5b02eb43c46ce9878c984cc377935a4a3cf7922ba')
        self.assertEqual(base, cache_key(**self.fields(params={'parts': ('a', 'b'), 'deflection': .1})))
        other = hashlib.sha256(b'other').hexdigest()
        changed = [cache_key(**self.fields(**change)) for change in (
            dict(operation='geonodes.evaluate'), dict(input_hashes={'model.step': other}),
            dict(input_hashes={'other.step': DIGEST}), dict(input_hashes={}),
            dict(params={'deflection': .1, 'parts': ['b', 'a']}), dict(params=None),
            dict(params=1), dict(params=1.), dict(params=True), dict(tool_version='FreeCAD 1.1'))]
        self.assertEqual(len({base, *changed}), 11)
        self.assertNotEqual(base, cache_key(**self.fields(tool_version='FreeCAD 1.0\n')))

    def test_invalid_fields_fail_with_a_typed_error(self):
        cyclic = []
        cyclic.append(cyclic)
        for change in (dict(operation='Bad Name'), dict(operation='a\n'), dict(operation=None),
                       dict(input_hashes=[DIGEST]), dict(input_hashes={'a': DIGEST.upper()}),
                       dict(input_hashes={'a': DIGEST + '\n'}), dict(input_hashes={'../a': DIGEST}),
                       dict(input_hashes={1: DIGEST}), dict(tool_version=''), dict(tool_version=' '),
                       dict(tool_version='\n'), dict(tool_version='\t\u2003'), dict(tool_version=1),
                       dict(params=float('nan')), dict(params={1: 'a'}), dict(params=b'raw'), dict(params={1, 2}),
                       dict(params=10 ** 5000), dict(params=cyclic)):
            with self.subTest(field=list(change), tool_version=change.get('tool_version')), self.assertRaises(RigError):
                cache_key(**self.fields(**change))

    def test_locations_cannot_enter_a_key(self):
        for location in ('/srv/project/a.png', 'C:\\project\\a.png', 'c:/project/a.png', '\\\\host\\share\\a.png',
                         'file:///srv/a.png'):
            for change in (dict(input_hashes={location: DIGEST}), dict(params={'map': [location]}),
                           dict(params={location: 1}), dict(tool_version=location)):
                with self.subTest(location=location, field=list(change)), self.assertRaises(RigError):
                    cache_key(**self.fields(**change))
        cache_key(**self.fields(params={'map': 'maps/a.png', 'ratio': '1/2', 'label': 'a:b'}))


class CacheTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name).resolve()
        self.root = self.work / 'cache'
        self.cache = self.open()
        self.count = 0

    def open(self, **changes):
        return ArtifactCache(self.root, **dict(dict(max_bytes=1000, max_entries=10), **changes))

    def source(self, payload):
        self.count += 1
        path = self.work / f'source-{self.count}'
        path.write_bytes(payload)
        return path

    def put(self, name, cache=None, **files):
        files = {label.replace('_', '.'): self.source(payload) for label, payload in files.items()}
        return (cache or self.cache).put(key(name), files)

    def fetch(self, name, cache=None):
        """Return the published bytes by relative name, or None for a miss."""
        self.count += 1
        output = self.work / f'output-{self.count}'
        records = (cache or self.cache).fetch(key(name), output)
        if records is None:
            self.assertFalse(output.exists())
            return None
        found = {path.relative_to(output).as_posix(): path.read_bytes()
                 for path in output.rglob('*') if path.is_file()}
        self.assertEqual(records, {label: dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
                                   for label, data in found.items()})
        return found

    def blob(self, payload):
        return self.root / 'blobs' / hashlib.sha256(payload).hexdigest()

    def assert_consistent(self):
        """The disk holds exactly the indexed blobs and no leftovers."""
        index = json.loads((self.root / 'index.json').read_bytes())
        sizes = {record['sha256']: record['bytes'] for entry in index['entries'].values()
                 for record in entry['files'].values()}
        self.assertEqual({path.name: path.stat().st_size for path in (self.root / 'blobs').iterdir()}, sizes)
        self.assertEqual(list((self.root / 'staging').iterdir()), [])
        self.assertEqual([path.name for path in self.work.iterdir() if path.name.startswith('.')], [])
        self.assertEqual(self.cache.stats()['bytes'], sum(sizes.values()))

    @contextmanager
    def fail_read(self, path, error):
        regular_file = module._regular_file

        @contextmanager
        def open_file(target):
            with regular_file(target) as (stream, info):
                if target == path:
                    stream = mock.Mock(wraps=stream)
                    stream.read.side_effect = OSError(error, os.strerror(error))
                yield stream, info

        with mock.patch.object(module, '_regular_file', open_file):
            yield

    def test_hit_publishes_exact_nested_files_and_persists(self):
        files = {'mesh.glb': self.source(b'mesh'), 'maps/base.png': self.source(b''),
                 'maps/copy.glb': self.source(b'mesh')}
        self.assertIsNone(self.fetch('a'))
        self.assertTrue(self.cache.put(key('a'), files))
        expected = {'mesh.glb': b'mesh', 'maps/base.png': b'', 'maps/copy.glb': b'mesh'}
        self.assertEqual(self.fetch('a'), expected)
        self.assertEqual(self.fetch('a', self.open()), expected)
        self.assertIsNone(self.fetch('b'))
        self.assertEqual(self.cache.stats(), dict(entries=1, files=3, bytes=4))
        self.assert_consistent()

    def test_nothing_in_the_cache_names_a_host_location(self):
        self.put('a', mesh_glb=b'mesh')
        for path in self.root.rglob('*'):
            if path.is_file():
                self.assertNotIn(self.work.name.encode(), path.read_bytes())

    def test_damaged_blob_is_a_miss_evicts_its_users_and_can_be_rebuilt(self):
        def flip(path):
            path.write_bytes(b'MESH')

        def truncate(path):
            path.write_bytes(b'mes')

        def extend(path):
            path.write_bytes(b'mesh' * 1000)

        def folder(path):
            path.unlink()
            (path / 'child').mkdir(parents=True)

        def link(path):
            path.unlink()
            path.symlink_to(self.source(b'mesh'))

        def fifo(path):
            path.unlink()
            os.mkfifo(path)

        damages = [flip, truncate, extend, Path.unlink, folder]
        damages += [link, fifo] if os.name == 'posix' else []
        for damage in damages:
            with self.subTest(damage=damage.__name__):
                self.put('a', good_png=b'good', mesh_glb=b'mesh')
                self.put('shares', mesh_glb=b'mesh')
                self.put('other', mesh_glb=b'other')
                damage(self.blob(b'mesh'))
                self.assertIsNone(self.fetch('a'))
                self.assert_consistent()
                self.assertEqual(self.cache.stats()['entries'], 1)
                self.assertIsNone(self.fetch('shares'))
                self.assertEqual(self.fetch('other'), {'mesh.glb': b'other'})
                self.put('a', mesh_glb=b'mesh')
                self.assertEqual(self.fetch('a'), {'mesh.glb': b'mesh'})

    def test_put_repairs_a_damaged_blob_shared_with_another_entry(self):
        self.put('a', mesh_glb=b'mesh')
        self.blob(b'mesh').write_bytes(b'MESH')
        self.put('b', mesh_glb=b'mesh')
        self.assertEqual(self.fetch('a'), {'mesh.glb': b'mesh'})

    def test_damaged_index_resets_to_an_empty_working_cache(self):
        self.put('a', mesh_glb=b'mesh')
        index = self.root / 'index.json'
        good = index.read_bytes()
        value = json.loads(good)
        value['entries'][key('b')] = value['entries'].pop(key('a'))
        swapped = json.dumps(value).encode()
        for payload in (b'', good[:-5], b'[]', b'{"a":1,"a":2}', b'\xff', b'[' * 100000, swapped):
            with self.subTest(payload=payload[:20]):
                index.write_bytes(payload)
                self.assertIsNone(self.fetch('b'))
                self.assertEqual(list((self.root / 'blobs').iterdir()), [])
                self.assertIsNone(self.fetch('a'))
                self.put('a', mesh_glb=b'mesh')
                self.assertEqual(self.fetch('a'), {'mesh.glb': b'mesh'})
                self.assert_consistent()

    def test_index_read_error_resets_cache_and_sweeps_blobs(self):
        self.put('a', mesh_glb=b'mesh')
        orphan = self.blob(b'orphan')
        orphan.write_bytes(b'orphan')
        with self.fail_read(self.root / 'index.json', errno.EIO):
            self.assertIsNone(self.fetch('a'))
            self.assertEqual(self.cache.stats(), dict(entries=0, files=0, bytes=0))
            self.assertEqual(list(orphan.parent.iterdir()), [])
            self.assertTrue(self.put('b', mesh_glb=b'new'))
        self.assertIsNone(self.fetch('a'))
        self.assertEqual(self.fetch('b'), {'mesh.glb': b'new'})
        self.assert_consistent()

    def test_directory_in_place_of_index_can_be_rebuilt(self):
        self.put('a', mesh=b'mesh')
        index = self.root / 'index.json'
        index.unlink()
        index.mkdir()
        (index / 'debris').touch()
        self.assertEqual(self.cache.stats()['entries'], 0)
        self.assertFalse(index.exists())
        self.assertTrue(self.put('b', mesh=b'new'))
        self.assert_consistent()

    def test_transient_index_read_error_cannot_revive_swept_entries(self):
        self.put('a', mesh=b'mesh')
        empty = dict(entries=0, files=0, bytes=0)
        with self.fail_read(self.root / 'index.json', errno.EIO):
            self.assertEqual(self.cache.stats(), empty)
        self.assertEqual(list((self.root / 'blobs').iterdir()), [])
        self.assertEqual(self.open().stats(), empty)

    def test_failed_index_invalidation_preserves_blobs(self):
        self.put('a', mesh=b'mesh')
        index = self.root / 'index.json'
        with self.fail_read(index, errno.EIO), mock.patch.object(Path, 'unlink', side_effect=PermissionError):
            with self.assertRaises(RigError) as caught:
                self.cache.stats()
        self.assertEqual(caught.exception.report['code'], 'CACHE_IO')
        self.assertEqual(self.fetch('a'), {'mesh': b'mesh'})

    def test_windows_devices_are_refused_in_put_and_index(self):
        source = self.source(b'mesh')
        record = dict(sha256=self.blob(b'mesh').name, bytes=4)
        for name in ('COM¹.txt', 'com²', 'maps/CoM³.bin', 'lpt¹', 'LPT².png/base', 'maps/LpT³', 'COM0', 'lpt1 .txt'):
            with self.subTest(name=name, operation='put'), self.assertRaises(RigError):
                self.cache.put(key('a'), {name: source})
            with self.subTest(name=name, operation='load'):
                self.cache.put(key('a'), {'mesh': source})
                entry = dict(used=1, files={name: record})
                (self.root / 'index.json').write_bytes(module._encode(1, {key('a'): entry}))
                self.assertEqual(self.cache.stats(), dict(entries=0, files=0, bytes=0))
                self.assertFalse(self.blob(b'mesh').exists())

    def test_index_with_a_valid_digest_still_cannot_escape_or_mislead(self):
        self.put('a', mesh_glb=b'mesh')
        record = dict(sha256=hashlib.sha256(b'mesh').hexdigest(), bytes=4)
        for files in ({'../escape': record}, {'/srv/escape': record}, {}, {'a': record, 'A': record},
                      {'a': dict(record, sha256='../../source-1')}, {'a': dict(record, bytes=True)},
                      {'a': record, 'b': dict(record, bytes=5)}):
            with self.subTest(files=files):
                (self.root / 'index.json').write_bytes(module._encode(1, {key('a'): dict(used=1, files=files)}))
                self.assertIsNone(self.fetch('a'))
        self.assertFalse((self.work / 'escape').exists())

    def test_index_with_aliased_parent_directories_is_unreadable(self):
        self.put('a', mesh_glb=b'mesh')
        record = dict(sha256=self.blob(b'mesh').name, bytes=4)
        files = {'Maps/base.png': record, 'maps/normal.png': record}
        index = self.root / 'index.json'
        index.write_bytes(module._encode(1, {key('a'): dict(used=1, files=files)}))
        self.assertIsNone(self.fetch('a'))
        self.assertEqual(list((self.root / 'blobs').iterdir()), [])

    def test_least_recently_used_entries_leave_first_by_bytes(self):
        for name in 'abc':
            self.put(name, a_bin=name.encode() * 300)
        self.fetch('a')
        self.put('d', a_bin=b'd' * 300)
        self.assertIsNone(self.fetch('b'))
        self.assertEqual(self.cache.stats(), dict(entries=3, files=3, bytes=900))
        self.put('e', a_bin=b'e' * 700)
        self.assertEqual([name for name in 'abcde' if self.fetch(name)], ['d', 'e'])
        self.assert_consistent()

    def test_entry_limit_and_smaller_limits_on_reopen(self):
        cache = self.open(max_entries=2)
        for name in 'abc':
            self.put(name, cache, a_bin=name.encode())
        self.assertEqual([name for name in 'abc' if self.fetch(name, cache)], ['b', 'c'])
        self.assertIsNotNone(self.fetch('b', self.open(max_entries=1)))
        self.assertIsNone(self.fetch('c'))
        self.assert_consistent()

    def test_shared_bytes_count_once_and_survive_eviction_of_one_user(self):
        shared = b's' * 600
        self.put('a', a_bin=shared)
        self.put('b', a_bin=shared, b_bin=b'b' * 300)
        self.assertEqual(self.cache.stats(), dict(entries=2, files=3, bytes=900))
        self.put('c', a_bin=b'c' * 100)
        self.assertEqual(self.cache.stats()['entries'], 3)
        self.fetch('b')
        self.put('d', a_bin=b'd' * 100)
        self.assertEqual([name for name in 'abcd' if self.fetch(name)], ['b', 'd'])
        self.assert_consistent()
        # Evicting only one of the two users would free nothing.
        self.put('a', a_bin=shared)
        self.put('b', a_bin=shared, b_bin=b'b' * 300)
        self.put('c', a_bin=b'c' * 200)
        self.assertEqual([name for name in 'abcd' if self.fetch(name)], ['c'])
        self.assert_consistent()

    def test_eviction_is_repeatable(self):
        def run(root):
            cache = ArtifactCache(root, max_bytes=1000, max_entries=4)
            for step in range(40):
                name = str(step * 7 % 11)
                if self.fetch(name, cache) is None:
                    self.put(name, cache, a_bin=name.encode() * (50 + step * 13 % 200))
            return (root / 'index.json').read_bytes()
        self.assertEqual(run(self.work / 'one'), run(self.work / 'two'))

    def test_artifact_that_cannot_fit_changes_nothing(self):
        self.put('a', a_bin=b'a' * 900)
        self.assertFalse(self.put('b', a_bin=b'b' * 1001))
        self.assertFalse(self.put('a', a_bin=b'b' * 600, b_bin=b'c' * 600))
        with mock.patch.object(module, 'MAX_INDEX_BYTES', 1400):
            self.assertFalse(self.cache.put(key('b'), {'n' * 200: self.source(b'')}))
        self.assertEqual(self.fetch('a'), {'a.bin': b'a' * 900})
        self.assertTrue(self.put('b', a_bin=b'b' * 1000))
        self.assert_consistent()

    def test_index_stays_readable_at_its_own_byte_limit(self):
        with mock.patch.object(module, 'MAX_INDEX_BYTES', 4096):
            cache = self.open(max_entries=1000)
            for step in range(30):
                cache.put(key(step), {'\u00e9' * 50 + str(step): self.source(b'')})
                self.assertLessEqual((self.root / 'index.json').stat().st_size, 4096)
            self.assertIsNotNone(self.fetch(29, cache))
            self.assertGreater(cache.stats()['entries'], 5)
        self.assert_consistent()

    def test_interrupted_put_keeps_the_previous_state(self):
        self.put('a', a_bin=b'old')
        replace = os.replace
        for allowed in range(3):
            calls = []

            def fail(*args):
                calls.append(args)
                if len(calls) > allowed:
                    raise OSError(28, 'no space left')
                return replace(*args)

            with self.subTest(allowed=allowed), mock.patch.object(module.os, 'replace', fail):
                with self.assertRaises(RigError) as caught:
                    self.put('a', a_bin=b'new', b_bin=b'two')
                self.assertEqual(caught.exception.report['code'], 'CACHE_IO')
            self.assertEqual(self.fetch('a'), {'a.bin': b'old'})
            self.assert_consistent()

    def test_next_operation_reclaims_blobs_after_an_index_write_fails(self):
        self.put('a', a_bin=b'old')
        index = self.root / 'index.json'
        committed = index.read_bytes()
        for operation in ('stats', 'fetch miss', 'oversized put'):
            with self.subTest(operation=operation):
                with mock.patch.object(module.os, 'fsync', side_effect=OSError(errno.ENOSPC, 'no space left')):
                    with self.assertRaises(RigError) as caught:
                        self.put('a', a_bin=b'new', b_bin=b'two')
                self.assertEqual(caught.exception.report['code'], 'CACHE_IO')
                self.assertEqual(index.read_bytes(), committed)
                self.assertTrue(self.blob(b'new').is_file())
                self.assertTrue(self.blob(b'two').is_file())

                if operation == 'stats':
                    self.assertEqual(self.cache.stats(), dict(entries=1, files=1, bytes=3))
                elif operation == 'fetch miss':
                    self.assertIsNone(self.fetch('miss'))
                else:
                    with mock.patch.object(module, 'MAX_INDEX_BYTES', 1400):
                        self.assertFalse(self.cache.put(key('b'), {'n' * 200: self.source(b'')}))

                self.assert_consistent()
                self.assertEqual(index.read_bytes(), committed)
        self.assertEqual(self.fetch('a'), {'a.bin': b'old'})

    def test_killed_writer_leaves_a_usable_cache_and_no_debris(self):
        self.put('a', a_bin=b'old')
        script = ('import os, sys; sys.path.insert(0, sys.argv[1]); import studio_artifact_cache as m\n'
                  'm.ArtifactCache._commit = lambda *_: os._exit(9)\n'
                  'm.ArtifactCache(sys.argv[2], max_bytes=1000, max_entries=9).put(sys.argv[3], {"a.bin": sys.argv[4]})')
        result = subprocess.run([sys.executable, '-c', script, str(ROOT / 'scripts'), str(self.root), key('a'),
                                 str(self.source(b'new'))], timeout=60)
        self.assertEqual(result.returncode, 9)
        self.assertTrue(self.blob(b'new').exists())
        (self.root / 'staging' / '0').write_bytes(b'partial')
        self.put('b', a_bin=b'next')
        self.assertEqual(self.fetch('a'), {'a.bin': b'old'})
        self.assert_consistent()

    def test_killed_fetch_leaves_staging_beside_the_destination(self):
        self.put('a', a_bin=b'artifact')
        output = self.work / 'output'
        script = ('import os, sys; sys.path.insert(0, sys.argv[1]); import studio_artifact_cache as m\n'
                  'm._rename_no_replace = lambda *_: os._exit(9)\n'
                  'm.ArtifactCache(sys.argv[2], max_bytes=1000, max_entries=9).fetch(sys.argv[3], sys.argv[4])')
        result = subprocess.run([sys.executable, '-c', script, str(ROOT / 'scripts'), str(self.root), key('a'),
                                 str(output)], timeout=60)
        self.assertEqual(result.returncode, 9)
        self.assertFalse(output.exists())
        [stage] = self.work.glob('.artifact-*')
        self.assertEqual(self.fetch('a'), {'a.bin': b'artifact'})
        self.assertEqual((stage / 'payload' / 'a.bin').read_bytes(), b'artifact')

    def test_delivery_discovery_has_no_skipped_cache_tests(self):
        loader = unittest.TestLoader()
        for case in (CacheTests, KeyTests):
            for name in loader.getTestCaseNames(case):
                with self.subTest(test=name):
                    self.assertFalse(getattr(getattr(case, name), '__unittest_skip__', False))

    def test_parallel_processes_lose_no_entry(self):
        script = ('import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path\n'
                  'from studio_artifact_cache import ArtifactCache, cache_key\n'
                  'work, worker = Path(sys.argv[2]), sys.argv[3]\n'
                  'cache = ArtifactCache(work / "cache", max_bytes=10**6, max_entries=100)\n'
                  'for step in range(8):\n'
                  '    source = work / f"in-{worker}-{step}"; source.write_text(f"{worker} {step}" * 50)\n'
                  '    key = cache_key("parallel", {}, [worker, step], "1")\n'
                  '    assert cache.put(key, {"a.txt": source})\n'
                  '    assert cache.fetch(key, work / f"out-{worker}-{step}")\n')
        workers = [subprocess.Popen([sys.executable, '-c', script, str(ROOT / 'scripts'), str(self.work), str(index)])
                   for index in range(4)]
        self.assertEqual([worker.wait(timeout=120) for worker in workers], [0] * 4)
        self.assertEqual(self.cache.stats()['entries'], 32)
        self.assert_consistent()

    def test_busy_cache_times_out_with_a_retryable_error(self):
        self.put('a', a_bin=b'a')
        with job_lock(self.root / 'cache'), self.assertRaises(RigError) as caught:
            self.fetch('a', self.open(lock_timeout=.05))
        self.assertEqual((caught.exception.report['code'], caught.exception.report['retryable']), ('CACHE_BUSY', True))
        self.assertEqual(self.fetch('a'), {'a.bin': b'a'})

    def test_foreign_directory_is_refused_and_left_alone(self):
        notes = self.root / 'blobs' / DIGEST
        notes.parent.mkdir(parents=True)
        notes.write_text('mine')
        with self.assertRaises(RigError) as caught:
            self.put('a', a_bin=b'a')
        self.assertEqual(caught.exception.report['code'], 'CACHE_ROOT')
        self.assertEqual([path for path in self.root.rglob('*') if path.is_file()], [notes])

    if os.name == 'posix':
        def test_directory_writable_by_others_is_refused(self):
            self.put('a', a_bin=b'a')
            self.assertEqual(self.root.stat().st_mode & 0o777, 0o700)
            self.root.chmod(0o777)
            with self.assertRaises(RigError) as caught:
                self.fetch('a')
            self.assertEqual(caught.exception.report['code'], 'CACHE_ROOT')

        def test_index_is_owner_only_in_a_readable_cache_root(self):
            previous_umask = os.umask(0o022)
            self.addCleanup(os.umask, previous_umask)
            self.root.mkdir(mode=0o755)
            self.put('a', mesh_glb=b'mesh')
            index = self.root / 'index.json'
            self.assertEqual(index.stat().st_mode & 0o777, 0o600)
            index.chmod(0o644)
            self.assertEqual(self.fetch('a'), {'mesh.glb': b'mesh'})
            self.assertEqual(index.stat().st_mode & 0o777, 0o600)

    def test_put_refuses_aliased_parent_directories(self):
        source = self.source(b'map')
        for first, second in (('Maps', 'maps'), ('maps/Color', 'maps/color'),
                              ('m\u00e9sh', 'me\u0301sh'), ('Stra\u00dfe', 'STRASSE')):
            with self.subTest(first=first, second=second):
                with self.assertRaises(RigError) as caught:
                    self.cache.put(key('a'), {first + '/base.png': source, second + '/normal.png': source})
                self.assertEqual(caught.exception.report['code'], 'CACHE_FILES')
        self.assertIsNone(self.fetch('a'))

    def test_unsafe_names_sources_and_destinations_are_refused(self):
        source = self.source(b'a')
        for files in ({}, {'../a': source}, {'/srv/a': source}, {'a': source, 'A': source},
                      {'a': source, 'a/b': source}, {'x' * 256: source}, {'a': self.work}, {'a': self.work / 'missing'}, [source]):
            with self.subTest(files=str(files)[:40]), self.assertRaises(RigError):
                self.cache.put(key('a'), files)
        with self.assertRaises(RigError):
            self.cache.put('not-a-key', {'a': source})
        self.put('a', a_bin=b'a')
        taken = self.work / 'taken'
        taken.mkdir()
        for destination in (taken, source, self.root / 'inside', self.root):
            with self.subTest(destination=destination.name), self.assertRaises(RigError):
                self.cache.fetch(key('a'), destination)
        self.assertEqual(list(taken.iterdir()), [])
        self.assert_consistent()

    if os.name == 'posix':
        def test_special_sources_are_refused_without_blocking(self):
            link, fifo = self.work / 'link', self.work / 'fifo'
            link.symlink_to(self.source(b'a'))
            os.mkfifo(fifo)
            for source in (link, fifo):
                with self.subTest(source=source.name), self.assertRaises(RigError):
                    self.cache.put(key('a'), {'a': source})

    def test_destination_created_during_a_fetch_is_not_overwritten(self):
        self.put('a', a_bin=b'a')
        output, copy = self.work / 'output', module._copy

        def racing(*args):
            output.mkdir()
            (output / 'mine').write_text('mine')
            return copy(*args)

        with mock.patch.object(module, '_copy', racing), self.assertRaises(RigError):
            self.cache.fetch(key('a'), output)
        self.assertEqual([path.name for path in output.iterdir()], ['mine'])
        self.assert_consistent()

    def test_source_changed_during_the_copy_is_not_cached(self):
        source = self.source(b'a' * 100)
        copy = module._copy

        def racing(stream, target, limit):
            result = copy(stream, target, limit)
            with source.open('ab') as writer:
                writer.write(b'more')
            return result

        with mock.patch.object(module, '_copy', racing), self.assertRaises(RigError) as caught:
            self.cache.put(key('a'), {'a': source})
        self.assertEqual(caught.exception.report['code'], 'CACHE_SOURCE')
        self.assertIsNone(self.fetch('a'))

    def test_resource_exhaustion_is_reported_and_evicts_nothing(self):
        self.put('a', a_bin=b'a')
        real = os.open

        def exhausted(path, *args, **options):
            if 'blobs' in Path(path).parts:
                raise OSError(24, 'too many open files')
            return real(path, *args, **options)

        with mock.patch.object(module.os, 'open', exhausted), self.assertRaises(RigError):
            self.fetch('a')
        self.assertEqual(self.fetch('a'), {'a.bin': b'a'})

    def test_resource_exhaustion_during_reads_is_reported_and_evicts_nothing(self):
        self.put('a', a_bin=b'a')
        index = self.root / 'index.json'
        committed = index.read_bytes()
        for path in (index, self.blob(b'a')):
            with self.subTest(path=path.name):
                with self.fail_read(path, errno.ENOMEM), self.assertRaises(RigError) as caught:
                    self.fetch('a')
                self.assertEqual(caught.exception.report['code'], 'CACHE_IO')
                self.assertEqual(index.read_bytes(), committed)
                self.assertTrue(self.blob(b'a').is_file())
        self.assertEqual(self.fetch('a'), {'a.bin': b'a'})

    def test_invalid_limits_are_refused(self):
        for change in (dict(max_bytes=0), dict(max_bytes=1.5), dict(max_entries=True), dict(max_entries=0),
                       dict(max_entries=module.MAX_ENTRIES + 1)):
            with self.subTest(change=change), self.assertRaises(RigError):
                self.open(**change)


if __name__ == '__main__':
    unittest.main()
