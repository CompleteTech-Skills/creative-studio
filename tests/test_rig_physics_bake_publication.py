"""Publication regressions using retained cache bytes and a stand-in solver."""
import errno
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import atomic_publish
import physics_backends as physics
import physics_publication as publication

CACHE = Path(__file__).resolve().parent / 'results/physics-backends-20261024/pybullet-demo/cache'


@unittest.skipUnless(atomic_publish.private_stage_fd_supported(), 'descriptor staging unavailable')
class BakePublicationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dest = self.root / 'out'
        manifest = json.loads((CACHE / 'cache.json').read_bytes())
        world = json.loads((CACHE / 'world.json').read_bytes())
        self.backend = physics.BlenderBackend()
        self.backend.backend_id = 'pybullet'
        token = 'retained'
        info = CACHE.stat()
        self.backend._owned[token] = dict(root=CACHE, inode=(info.st_dev, info.st_ino), world=world,
            inventory={str(i): {'sha256': h} for i, h in enumerate(manifest['upstream_hashes'])})
        self.result = physics.SimulationResult(token, CACHE, manifest['world_sha256'], manifest['backend'],
            tuple(manifest['files']), manifest['usage'], {}, manifest['fixture'])
        self.backend._results[token] = self.result
        self.backend._prepare = lambda world, payloads, cleanup: type('Prepared', (), {'root': CACHE})()
        self.backend.simulate = lambda prepared, **kwargs: self.result

    def publish(self, kind):
        if kind == 'bake':
            return self.backend.bake(self.result, self.dest)
        return physics.demonstrate(self.dest, self.backend)

    def test_temporary_space_only_for_source_verification(self):
        scratch = self.root / 'scratch'
        scratch.mkdir()
        capacity = sum(item['bytes'] for item in self.result.files
                        if item['path'].startswith('inputs/'))
        write = physics._write

        def limited_write(path, data):
            if path.is_relative_to(scratch):
                used = sum(file.stat().st_size for file in scratch.rglob('*') if file.is_file())
                if used + len(data) > capacity:
                    raise OSError(errno.ENOSPC, 'temporary filesystem full')
            write(path, data)

        for kind in ('bake', 'demo'):
            with self.subTest(kind=kind), patch.object(tempfile, 'tempdir', str(scratch)), \
                    patch.object(physics, '_write', limited_write):
                self.dest = self.root / kind
                self.publish(kind)
                cache = self.dest if kind == 'bake' else self.dest / 'cache'
                self.assertEqual(physics.verify_cache(cache)['status'], 'hash-and-contract-verified')
                self.assertEqual(list(scratch.iterdir()), [])

    def test_demo_keeps_nested_writes_and_cleanup_in_moved_workspace(self):
        moved = self.root / 'moved'
        foreign = self.root / 'foreign'
        foreign.mkdir()

        def move_workspace(*args, **kwargs):
            workspace, = self.root.glob('.physics-demo-*')
            workspace.rename(moved)
            workspace.symlink_to(foreign, target_is_directory=True)
            return self.result

        with patch.object(self.backend, 'simulate', side_effect=move_workspace):
            self.publish('demo')
        self.assertEqual(list(foreign.iterdir()), [])
        self.assertEqual(list(moved.iterdir()), [])
        self.assertEqual(physics.verify_cache(self.dest / 'cache')['status'], 'hash-and-contract-verified')

    def test_legacy_path_publication_and_conflict(self):
        stage = self.root / 'stage'
        stage.mkdir()
        (stage / 'data').write_bytes(b'published')
        physics._publish(stage, self.dest)
        self.assertEqual((self.dest / 'data').read_bytes(), b'published')
        stage.mkdir()
        with self.assertRaises(physics.BackendError) as error:
            physics._publish(stage, self.dest)
        self.assertEqual(error.exception.report['code'], 'PHYSICS_DESTINATION_EXISTS')
        self.assertTrue(stage.is_dir())
        self.assertEqual((self.dest / 'data').read_bytes(), b'published')

    def test_demo_rejects_tampering_before_first_snapshot(self):
        snapshot = physics._snapshot_workspace
        for name in ('animation/export.json', 'cache/states.json'):
            with self.subTest(name=name):
                self.dest = self.root / name.split('/')[0]
                def tamper(root):
                    files = snapshot(root)
                    if name in files and 'animation/export.json' in files:
                        if name == 'animation/export.json':
                            metadata = json.loads(files[name])
                            metadata['review_status'] = 'approved'
                            files[name] = physics.canonical(metadata)
                        else:
                            files[name] = b'damaged cache'
                    return files
                with patch.object(physics, '_snapshot_workspace', side_effect=tamper):
                    with self.assertRaises(physics.BackendError) as error:
                        self.publish('demo')
                self.assertEqual(error.exception.report['code'], 'PHYSICS_CACHE_CORRUPT')
                self.assertFalse(self.dest.exists())

    def test_demo_rejects_missing_or_corrupt_receipt_files_before_parsing(self):
        snapshot = physics._snapshot_workspace
        for name in ('animation/export.json', 'animation/transforms.json', 'cache/cache.json'):
            for damage in ('missing', 'invalid'):
                with self.subTest(name=name, damage=damage):
                    self.dest = self.root / (name.replace('/', '-') + '-' + damage)
                    def tamper(root):
                        files = snapshot(root)
                        if name in files and 'animation/export.json' in files:
                            if damage == 'missing':
                                del files[name]
                            else:
                                files[name] = b'not json'
                        return files
                    with patch.object(physics, '_snapshot_workspace', side_effect=tamper):
                        with self.assertRaises(physics.BackendError) as error:
                            self.publish('demo')
                    self.assertEqual(error.exception.report['code'], 'PHYSICS_CACHE_CORRUPT')
                    self.assertFalse(self.dest.exists())

    def test_demo_rejects_export_removed_after_nested_publication(self):
        export = self.backend.export_animation
        def remove_export(*args, **kwargs):
            report = export(*args, **kwargs)
            target = args[1]
            fd = os.open(target.name, os.O_RDONLY | os.O_DIRECTORY, dir_fd=target.parent_fd)
            try:
                os.unlink('export.json', dir_fd=fd)
            finally:
                os.close(fd)
            return report
        with patch.object(self.backend, 'export_animation', side_effect=remove_export):
            with self.assertRaises(physics.BackendError) as error:
                self.publish('demo')
        self.assertEqual(error.exception.report['code'], 'PHYSICS_CACHE_CORRUPT')
        self.assertFalse(self.dest.exists())

    def test_demo_reports_only_nested_cache_cleanup_failure(self):
        clear = atomic_publish._clear_private_directory_fd
        calls = []
        def fail_first(fd):
            calls.append(fd)
            if len(calls) == 1:
                raise OSError(errno.EIO, 'cache cleanup failed')
            return clear(fd)
        with patch.object(atomic_publish, '_clear_private_directory_fd', side_effect=fail_first):
            report = self.publish('demo')
        self.assertEqual(report['status'], 'executed-and-verified')
        self.assertIsNone(report['cleanup_diagnostic'])
        self.assertIn('cache cleanup failed', report['nested_cleanup_diagnostics']['cache'])
        self.assertNotIn('animation', report['nested_cleanup_diagnostics'])
        acceptance = json.loads((self.dest / 'acceptance.json').read_bytes())
        self.assertEqual(acceptance['nested_cleanup_diagnostics'], report['nested_cleanup_diagnostics'])
        self.assertEqual(physics.verify_cache(self.dest / 'cache')['status'], 'hash-and-contract-verified')

    def test_complete_results_and_moved_stage(self):
        rename = publication.rename_no_replace_at
        for kind in ('bake', 'demo'):
            with self.subTest(kind=kind):
                self.dest = self.root / kind
                def move(srcfd, src, dstfd, dst):
                    # Nested demo publishers also use this helper; intercept only the final result.
                    if dst == kind:
                        stage = next(p for p in self.root.glob('.physics-export-*') if (p / 'payload').exists())
                        stage.rename(stage.with_name(stage.name + '-moved'))
                        stage.mkdir()
                        (stage / 'foreign').write_text('keep')
                    return rename(srcfd, src, dstfd, dst)
                with patch.object(publication, 'rename_no_replace_at', side_effect=move):
                    report = self.publish(kind)
                self.assertEqual(report['status'], 'baked-and-verified' if kind == 'bake' else 'executed-and-verified')
                cache = self.dest if kind == 'bake' else self.dest / 'cache'
                self.assertEqual(physics.verify_cache(cache)['status'], 'hash-and-contract-verified')
                if kind == 'demo':
                    self.assertTrue((self.dest / 'animation/transforms.json').is_file())
                    self.assertTrue((self.dest / 'acceptance.json').is_file())
                self.assertTrue(any((p / 'foreign').is_file() for p in self.root.glob('.physics-export-*')))

    def test_race_tampering_and_write_failure(self):
        for kind in ('bake', 'demo'):
            for failure in ('destination', 'tamper', 'write'):
                with self.subTest(kind=kind, failure=failure):
                    self.dest = self.root / (kind + failure)
                    rename = publication.rename_no_replace_at
                    verify = publication._verify_payload
                    write = publication._write_file
                    def compete(srcfd, src, dstfd, dst):
                        if dst == self.dest.name:
                            self.dest.mkdir()
                            (self.dest / 'foreign').write_text('keep')
                        return rename(srcfd, src, dstfd, dst)
                    def mutate(fd, expected):
                        # Only alter final payload, not demo's nested publishers.
                        target = 'cache/states.json' if kind == 'demo' else 'states.json'
                        if target in expected and (kind != 'demo' or 'acceptance.json' in expected):
                            parts = target.split('/')
                            child = os.dup(fd)
                            try:
                                for part in parts[:-1]:
                                    nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY, dir_fd=child)
                                    os.close(child); child = nxt
                                with os.fdopen(os.open(parts[-1], os.O_WRONLY | os.O_TRUNC, dir_fd=child), 'wb') as stream:
                                    stream.write(b'tampered')
                            finally:
                                os.close(child)
                        return verify(fd, expected)
                    def fail_write(fd, name, data):
                        if name == ('acceptance.json' if kind == 'demo' else 'cache.json'):
                            raise OSError(errno.ENOSPC, 'disk full')
                        return write(fd, name, data)
                    with patch.object(publication, 'rename_no_replace_at', side_effect=compete if failure == 'destination' else rename), \
                         patch.object(publication, '_verify_payload', side_effect=mutate if failure == 'tamper' else verify), \
                         patch.object(publication, '_write_file', side_effect=fail_write if failure == 'write' else write):
                        with self.assertRaises(physics.BackendError) as error:
                            self.publish(kind)
                    if failure == 'destination':
                        self.assertEqual(error.exception.report['code'], 'PHYSICS_DESTINATION_EXISTS')
                        self.assertEqual((self.dest / 'foreign').read_text(), 'keep')
                    else:
                        self.assertFalse(self.dest.exists())
