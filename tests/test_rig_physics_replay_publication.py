"""Replay publication tests with a simulated worker, not renderer evidence."""
from io import BytesIO
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import atomic_publish
import physics_backends as p
import physics_publication as publication
import physics_rigid_render as replay
from PIL import Image

CACHE = Path(__file__).resolve().parent / 'results/physics-backends-20261024/pybullet-demo/cache'


class ReplayPublicationGuideTests(unittest.TestCase):
    def test_descriptor_staging_and_timeout_are_documented(self):
        guide = (Path(__file__).resolve().parents[1] / 'references/physics-backends.md').read_text(encoding='utf-8')
        paragraph = next(' '.join(part.split()) for part in guide.split('\n\n')
                         if '.physics-export-*' in part)
        for term in ('Animation export', 'DIRECT replay', 'pinned POSIX directory descriptors',
                     'empty', 'timeout'):
            with self.subTest(term=term):
                self.assertIn(term, paragraph)


@unittest.skipUnless(atomic_publish.private_stage_fd_supported(), 'descriptor staging unavailable')
class ReplayPublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = self.root / 'cache'
        shutil.copytree(CACHE, self.cache)
        self.out = self.root / 'out'
        self.native = dict(application_version='4.5.3 LTS', application_build=p.SUPPORTED_BLENDER_BUILD,
            solver_name='Blender Bullet rigid-body world', solver_version='not exposed separately by Blender',
            platform='linux', precision='mixed', device='cpu', physics_gpu_support='unsupported',
            render_gpu_execution='not-executed', render_device_discovery='not-available', render_devices=[])
        self.discovery = {k: self.native[k] for k in ('solver_name', 'solver_version', 'precision', 'device')}
        self.discovery.update(application_version='Blender 4.5.3 LTS', platform='Linux-test')
        image = BytesIO()
        Image.new('RGBA', (128, 128), (4, 5, 6, 255)).save(image, format='PNG')
        self.png = image.getvalue()

    def worker(self, command, root, **kwargs):
        job = p.parse((root / 'worker-job.json').read_bytes())
        runtime = kwargs['environment_root']
        self.assertNotEqual(runtime, root)
        cache = runtime / '.config/blender/4.5/extensions/.cache/compat.dat'
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(b'Blender runtime cache')
        for stream in ('stdout', 'stderr'):
            (root / (kwargs['label'] + '-' + stream + '.log')).write_bytes(
                (kwargs['label'] + ' ' + stream).encode() if stream == 'stdout' else b'')
        count = len(p.parse((root / 'source-cache/states.json').read_bytes())['samples'])
        scene = root / 'scene.blend'
        previews = []
        if job['mode'] == 'render-replay':
            scene.write_bytes(b'verified scene')
            for frame in sorted({0, count // 2, count - 1}):
                name = 'preview.png' if frame == 0 else 'preview-%04d.png' % frame
                (root / name).write_bytes(self.png)
                previews.append(dict(path=name, sha256=p.digest(self.png), engine='Cycles', device='CPU',
                    width=128, height=128, samples=4, scope='DIRECT solved-state replay; neutral diagnostic only',
                    visual_review='not-performed', frame=frame))
        report = dict(ok=True, operation=job['mode'], backend=self.native, verified_frames=count,
            maximum_replay_error=0, source_cache_sha256=job['replay']['cache_manifest_sha256'],
            states_sha256=job['replay']['states_sha256'], previews=previews, blend_sha256=p.digest(scene.read_bytes()),
            scope='DIRECT solved-state replay; Blender rendering only', artistic_review='not-performed',
            worker_sha256=job['worker_sha256'], world_sha256=job['world_sha256'], source_backend=job['replay']['source_backend'])
        (root / 'worker-report.json').write_bytes(p.canonical(report))

    def run_replay(self):
        with patch.object(p.BlenderBackend, '_discover', return_value=self.discovery), \
             patch.object(p.BlenderBackend, '_command', return_value=[]), \
             patch.object(p, '_run_process', side_effect=self.worker):
            return replay.render_direct_cache(self.cache, self.out)

    def test_outer_replaced_and_inventory_bound(self):
        rename = publication.rename_no_replace_at
        def swap(source_fd, source, dest_fd, dest):
            outer = next(self.root.glob('.physics-export-*'))
            outer.rename(self.root / 'held')
            outer.mkdir()
            (outer / 'foreign').write_bytes(b'keep')
            rename(source_fd, source, dest_fd, dest)
        with patch.object(publication, 'rename_no_replace_at', side_effect=swap):
            result = self.run_replay()
        self.assertEqual((self.out / 'scene.blend').read_bytes(), b'verified scene')
        self.assertEqual((next(self.root.glob('.physics-export-*')) / 'foreign').read_bytes(), b'keep')
        manifest = p.parse((self.out / 'replay.json').read_bytes())
        self.assertTrue(result['committed'])
        self.assertEqual(result['requested_destination'], str(self.out))
        self.assertEqual(result['destination'], str(self.out))
        self.assertIsNone(result['cleanup_diagnostic'])
        saved = p.parse((self.out / 'replay-report.json').read_bytes())
        for key in ('committed', 'requested_destination', 'destination', 'cleanup_diagnostic'):
            self.assertNotIn(key, saved)
            self.assertNotIn(key, manifest)
        self.assertEqual(manifest['reports'], result['reports'])
        names = {item['path'] for item in manifest['files']}
        self.assertEqual(names | {'replay.json'},
                         {path.relative_to(self.out).as_posix() for path in self.out.rglob('*') if path.is_file()})
        self.assertTrue({mode + '-' + stream + '.log' for mode in ('render-replay', 'reopen-replay')
                         for stream in ('stdout', 'stderr')} <= names)
        for item in manifest['files']:
            data = (self.out / item['path']).read_bytes()
            self.assertEqual((len(data), p.digest(data)), (item['bytes'], item['sha256']))

    def test_parent_replaced_before_commit(self):
        rename = publication.rename_no_replace_at
        for case in ('missing', 'foreign', 'link'):
            with self.subTest(case=case):
                parent = self.root / case
                parent.mkdir()
                moved = self.root / (case + '-moved')
                self.out = parent / 'out'

                def replace(source_fd, source, dest_fd, dest):
                    parent.rename(moved)
                    parent.mkdir()
                    if case == 'foreign':
                        self.out.mkdir()
                        (self.out / 'keep').write_bytes(b'unrelated')
                    elif case == 'link':
                        self.out.symlink_to(moved / 'out', target_is_directory=True)
                    rename(source_fd, source, dest_fd, dest)

                with patch.object(publication, 'rename_no_replace_at', side_effect=replace):
                    result = self.run_replay()
                self.assertEqual((moved / 'out/scene.blend').read_bytes(), b'verified scene')
                self.assertTrue(result['committed'])
                self.assertEqual(result['requested_destination'], str(self.out))
                self.assertIsNone(result['destination'])
                self.assertIsNone(result['cleanup_diagnostic'])
                if case == 'foreign':
                    self.assertEqual((self.out / 'keep').read_bytes(), b'unrelated')

    def test_temporary_cleanup_failure_prevents_publication(self):
        cleanup = tempfile.TemporaryDirectory.cleanup
        for prefix in ('hatch-physics-runtime-', 'hatch-physics-prepared-'):
            with self.subTest(prefix=prefix):
                self.out = self.root / prefix
                cleaned = []

                def fail_cleanup(directory):
                    cleanup(directory)
                    name = Path(directory.name).name
                    cleaned.append(name)
                    if name.startswith(prefix):
                        raise OSError('temporary cleanup failed')

                with patch.object(tempfile.TemporaryDirectory, 'cleanup', fail_cleanup):
                    with self.assertRaises(p.BackendError) as caught:
                        self.run_replay()
                self.assertEqual(caught.exception.report['code'], 'PHYSICS_PUBLICATION_UNAVAILABLE')
                self.assertIn('temporary cleanup failed', str(caught.exception))
                self.assertTrue(any(name.startswith('hatch-physics-runtime-') for name in cleaned))
                self.assertTrue(any(name.startswith('hatch-physics-prepared-') for name in cleaned))
                self.assertFalse(self.out.exists())

    def test_cleanup_failure_preserves_matching_destination(self):
        with patch.object(atomic_publish, '_clear_private_directory_fd',
                          side_effect=OSError('cleanup failed')):
            result = self.run_replay()
        self.assertTrue(result['committed'])
        self.assertEqual(result['destination'], str(self.out))
        self.assertIn('cleanup failed', result['cleanup_diagnostic'])

    def test_cleanup_failure_checks_requested_parent_alias(self):
        parent = self.root / 'original'
        parent.mkdir()
        alias = self.root / 'alias'
        alias.symlink_to(parent, target_is_directory=True)
        self.out = alias / 'out'

        def fail_cleanup(*args):
            alias.unlink()
            alias.mkdir()
            self.out.mkdir()
            raise OSError('cleanup failed')

        with patch.object(atomic_publish, '_clear_private_directory_fd', side_effect=fail_cleanup):
            result = self.run_replay()
        self.assertTrue((parent / 'out/replay.json').is_file())
        self.assertTrue(result['committed'])
        self.assertEqual(result['requested_destination'], str(self.out))
        self.assertIsNone(result['destination'])
        self.assertIn('cleanup failed', result['cleanup_diagnostic'])

    def test_workspace_changed_before_copy(self):
        publish = publication.publish_checked_directory
        for name in ('preview.png', 'scene.blend', 'source-cache/states.json', 'render-replay-stdout.log',
                     'reopen-replay-stderr.log', 'extra', 'link'):
            with self.subTest(name=name):
                def mutate(destination, build, **kwargs):
                    def changed():
                        root = Path(self.workspace)
                        if name == 'extra': (root / name).write_bytes(b'extra')
                        elif name == 'link': (root / name).symlink_to(root / 'scene.blend')
                        else: (root / name).write_bytes(b'changed')
                        return build()
                    return publish(destination, changed, **kwargs)
                def capture(command, root, **kwargs):
                    self.workspace = root
                    self.worker(command, root, **kwargs)
                with patch.object(publication, 'publish_checked_directory', side_effect=mutate), \
                     patch.object(p.BlenderBackend, '_discover', return_value=self.discovery), \
                     patch.object(p.BlenderBackend, '_command', return_value=[]), \
                     patch.object(p, '_run_process', side_effect=capture):
                    with self.assertRaises(p.BackendError): replay.render_direct_cache(self.cache, self.out)
                self.assertFalse(self.out.exists())

    def test_deadline_expires_after_staged_verification(self):
        verify = publication._verify_payload
        monotonic = time.monotonic
        elapsed = 0

        def verify_late(fd, expected):
            nonlocal elapsed
            verify(fd, expected)
            elapsed = 301

        with patch.object(publication, '_verify_payload', side_effect=verify_late), \
             patch.object(time, 'monotonic', side_effect=lambda: monotonic() + elapsed):
            with self.assertRaises(p.BackendError) as caught:
                self.run_replay()
        self.assertEqual(elapsed, 301)
        self.assertEqual(caught.exception.report['code'], 'PHYSICS_TIMEOUT')
        self.assertFalse(self.out.exists())
        wrappers = list(self.root.glob('.physics-export-*'))
        self.assertEqual(len(wrappers), 1)
        self.assertEqual(list(wrappers[0].iterdir()), [])

    def test_staged_changes_rejected_and_existing_destination_preserved(self):
        verify = publication._verify_payload
        for name in ('scene.blend', 'extra', 'link', 'removed'):
            with self.subTest(name=name):
                def mutate(fd, expected):
                    if name == 'link': os.symlink('scene.blend', 'link', dir_fd=fd)
                    elif name == 'removed': os.unlink('preview.png', dir_fd=fd)
                    else:
                        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
                        file = os.open(name, flags, 0o600, dir_fd=fd)
                        os.write(file, b'bad'); os.close(file)
                    verify(fd, expected)
                with patch.object(publication, '_verify_payload', side_effect=mutate):
                    with self.assertRaises(p.BackendError): self.run_replay()
                self.assertFalse(self.out.exists())
        self.out.mkdir(); (self.out / 'keep').write_bytes(b'original')
        with self.assertRaises(p.BackendError) as caught: self.run_replay()
        self.assertEqual(caught.exception.report['code'], 'PHYSICS_DESTINATION_EXISTS')
        self.assertEqual((self.out / 'keep').read_bytes(), b'original')

    def test_destination_appears_during_publication(self):
        rename = publication.rename_no_replace_at
        def compete(source_fd, source, dest_fd, dest):
            self.out.mkdir()
            (self.out / 'keep').write_bytes(b'other writer')
            rename(source_fd, source, dest_fd, dest)
        with patch.object(publication, 'rename_no_replace_at', side_effect=compete):
            with self.assertRaises(p.BackendError) as caught:
                self.run_replay()
        self.assertEqual(caught.exception.report['code'], 'PHYSICS_DESTINATION_EXISTS')
        self.assertEqual((self.out / 'keep').read_bytes(), b'other writer')
        self.assertEqual(sorted(path.name for path in self.out.iterdir()), ['keep'])
