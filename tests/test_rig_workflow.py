from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from contextlib import contextmanager
import inspect
import os
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch
from rig_test_helpers import fixture
import rig_package
import rig_jobs
import rig_models
import rig_source_snapshot
from rig_contracts import validate_contract
from rig_corrections import apply_rig_corrections
from rig_errors import RigError,atomic_json,job_lock,read_json,sha256,timestamp
from rig_jobs import create_run,run_step
from rig_models import load_rig,rig_signature
from rig_package import package_rig,restore_rig
from rig_review import apply_review
from rig_validation import REVIEW_DIMENSIONS,validate_rig
from rig_states import map_states
from test_rig_gate import GROUPS


class RigOperationsGateTests(unittest.TestCase):
    def test_operations_gate_includes_package_bridge_and_director_suites_once(self):
        operations = GROUPS['operations-archive']
        for suite in ('test_rig_package_portability.py', 'test_rig_restore_errors.py', 'test_rig_2d_bridge.py',
                      'test_rig_director_assets.py', 'test_rig_director_scene.py', 'test_rig_director_scene_binding.py'):
            self.assertEqual(operations.count(suite), 1, suite)


class RigWorkflowTests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.rig=fixture(self.temp.name)
    def test_load_rig_retains_explicit_directory_authority_after_root_replacement(self):
        from rig_errors import directory_capability
        if not Path('/proc/self/fd').is_dir():
            with self.assertRaises(RigError) as caught:
                with directory_capability(0):self.fail('Unsupported descriptor authority admitted')
            self.assertEqual(caught.exception.report['code'],'RIG_DIRECTORY_UNAVAILABLE')
            return
        original=self.rig.root
        fd=os.open(original,os.O_RDONLY|os.O_DIRECTORY)
        try:
            with directory_capability(fd) as cap:
                original.rename(original.with_name('retained'));original.mkdir()
                (original/'rig.json').write_text('{}')
                loaded=load_rig(cap.path)
                self.assertEqual(loaded.root,cap.path)
                self.assertEqual(rig_signature(loaded.manifest),rig_signature(self.rig.manifest))
                self.assertEqual((original/'rig.json').read_text(),'{}')
        finally:os.close(fd)

    def test_model_readers_retain_explicit_parent_authority(self):
        from rig_errors import directory_capability
        if not Path('/proc/self/fd').is_dir():
            with self.assertRaises(RigError) as caught:
                with directory_capability(0):self.fail('Unsupported descriptor authority admitted')
            self.assertEqual(caught.exception.report['code'],'RIG_DIRECTORY_UNAVAILABLE')
            return
        from rig_gltf import read_gltf
        from rig_obj import import_obj
        root=Path(self.temp.name)/'models';root.mkdir()
        (root/'model.gltf').write_text('{"asset":{"version":"2.0"}}')
        (root/'model.obj').write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
        fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
        try:
            with directory_capability(fd) as cap:
                root.rename(root.with_name('retained-models'));root.mkdir()
                (root/'model.gltf').write_text('{}');(root/'model.obj').write_text('foreign')
                gltf=read_gltf(cap.path/'model.gltf')
                obj=import_obj(cap.path/'model.obj')
                self.assertEqual(gltf.path,cap.path/'model.gltf')
                self.assertEqual(gltf.json['asset']['version'],'2.0')
                self.assertEqual(len(obj.geometry.meshes),1)
                self.assertEqual(obj.geometry.meshes[0].positions.tolist(),[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        finally:os.close(fd)

    def test_create_run_and_job_lock_retain_scoped_source_and_destination(self):
        from rig_errors import directory_capability
        if not Path('/proc/self/fd').is_dir():
            with self.assertRaises(RigError) as caught:
                with directory_capability(0):self.fail('Unsupported descriptor authority admitted')
            self.assertEqual(caught.exception.report['code'],'RIG_DIRECTORY_UNAVAILABLE')
            return
        import shutil
        root=Path(self.temp.name)/'stage';root.mkdir()
        source=self.rig.root/self.rig.manifest['source']['path']
        expected=source.read_bytes();shutil.copyfile(source,root/'model.glb')
        fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
        try:
            with directory_capability(fd) as cap:
                root.rename(root.with_name('retained-stage'));root.mkdir()
                (root/'model.glb').write_bytes(b'foreign')
                created=create_run(cap.path/'model.glb',cap.path/'imported',fixture=True)
                self.assertEqual(created.root,cap.path/'imported')
                self.assertEqual((created.root/created.manifest['source']['path']).read_bytes(),expected)
                self.assertFalse((root/'imported').exists())
                self.assertEqual((root/'model.glb').read_bytes(),b'foreign')
                with job_lock(created.root):
                    with self.assertRaises(RigError) as caught:
                        with job_lock(created.root):self.fail('concurrent writer admitted')
                self.assertEqual(caught.exception.report['code'],'RIG_BUSY')
                self.assertEqual(load_rig(created.root).manifest['id'],created.manifest['id'])
        finally:os.close(fd)

    def correction(self,edits):
        r=self.rig;return dict(schema_version=1,kind='hatch-3d-rig-correction',rig_id=r.manifest['id'],rig_version=r.manifest['version'],
            expected_sha256=rig_signature(r.manifest),author='unit fixture',reason='Explicit test correction',created_at=timestamp(),edits=edits)
    def test_source_bytes_identity_and_fixture_cannot_silently_drift(self):
        r=self.rig;self.assertTrue(r.manifest['source']['fixture']);self.assertEqual(sha256(r.root/r.manifest['source']['path']),r.manifest['source']['sha256'])
        (r.root/'identity.json').write_text('{}')
        with self.assertRaises(RigError):load_rig(r.root)
    def test_hash_consistent_malformed_identity_has_structured_diagnostics(self):
        original=read_json(self.rig.root/'identity.json')
        malformed=[{},[],None,dict(original,schema_version=2),dict(original,fixture=1),
                   dict(original,import_scale=False),dict(original,import_scale=-1),
                   dict(original,import_scale=10001),dict(original,import_scale='1'),
                   dict(original,coordinate_system={}),dict(original,attribution='')]
        for value in malformed:
            with self.subTest(value=value):
                atomic_json(self.rig.root/'identity.json',value)
                manifest=deepcopy(self.rig.manifest)
                manifest['character']['identity_sha256']=sha256(self.rig.root/'identity.json')
                atomic_json(self.rig.root/'rig.json',manifest)
                with self.assertRaises(RigError) as caught:load_rig(self.rig.root)
                self.assertEqual(caught.exception.report['code'],'RIG_IDENTITY_SCHEMA')
    def test_historical_unit_scale_remains_hash_bound(self):
        root = self.rig.root
        path = root/'identity.json'
        identity = read_json(path)
        identity['import_scale'] = True
        atomic_json(path, identity)
        original_bytes = path.read_bytes()
        with self.assertRaises(RigError) as caught:
            load_rig(root)
        self.assertEqual(caught.exception.report['code'], 'RIG_IDENTITY_CHANGED')

        manifest = deepcopy(self.rig.manifest)
        manifest['character']['identity_sha256'] = sha256(path)
        atomic_json(root/'rig.json', manifest)
        self.assertEqual(load_rig(root).manifest, manifest)
        self.assertEqual(path.read_bytes(), original_bytes)

    def test_writer_persists_numeric_unit_scale_for_true(self):
        source = self.rig.root/self.rig.manifest['source']['path']
        root = Path(self.temp.name)/'unit-scale'
        with self.assertRaises(RigError) as caught:
            create_run(source, root, scale=False)
        self.assertEqual(caught.exception.report['code'], 'RIG_SCALE')
        self.assertFalse(root.exists())

        created = create_run(source, root, scale=True)
        scale = read_json(root/'identity.json')['import_scale']
        self.assertIs(type(scale), int)
        self.assertEqual(scale, 1)
        self.assertEqual(load_rig(root).manifest, created.manifest)
    def test_strict_schema_rejects_unknown_and_nonfinite(self):
        for mutate in (lambda v:v.update(extra=True),lambda v:v['skeleton']['bones'][0]['head'].__setitem__(0,float('nan'))):
            value=deepcopy(self.rig.manifest);mutate(value)
            with self.assertRaises(RigError):validate_contract(value,'Rig')
    def test_structural_validation_requires_real_skin_and_motion(self):
        self.assertTrue(validate_rig(self.rig,require_animation=True)['ok']);self.rig.weights={}
        self.assertFalse(validate_rig(self.rig,require_animation=True)['ok'])
    def test_bone_correction_invalidates_dependents_and_retains_original(self):
        before=sha256(self.rig.root/self.rig.manifest['source']['path'])
        correction=self.correction([dict(operation='bone-update',target='b1',value={'head':[.1,1,0]})])
        updated,report=apply_rig_corrections(self.rig,correction)
        self.assertFalse(updated.weights);self.assertFalse(updated.clips);self.assertIn('skins',report['invalidated'])
        self.assertEqual(sha256(updated.root/updated.manifest['source']['path']),before);self.assertTrue(list((updated.root/'rig/revisions').glob('*.json')))
        with self.assertRaises(RigError):apply_rig_corrections(updated,correction)
    def test_rename_remaps_hierarchy_and_ik(self):
        correction=self.correction([dict(operation='bone-update',target='b1',value={'id':'elbow'})])
        updated,_=apply_rig_corrections(self.rig,correction,persist=False)
        self.assertIn('elbow',updated.manifest['controllers']['ik'][0]['bones']);self.assertEqual(updated.skeleton['bones'][-1]['parent'],'elbow')
    def test_bad_edit_is_transactional(self):
        before=sha256(self.rig.root/'rig.json')
        with self.assertRaises(RigError):apply_rig_corrections(self.rig,self.correction([dict(operation='bone-update',target='b1',value={'parent':'b2'})]))
        self.assertEqual(before,sha256(self.rig.root/'rig.json'))
    def test_weight_edit_locks_vertex_without_removing_clips(self):
        updated,_=apply_rig_corrections(self.rig,self.correction([dict(operation='weights',target='strip',value={'assignments':{'0':{'b1':1.}}})]))
        self.assertIn(0,updated.weights['strip'].locked);self.assertIn('bend',updated.clips)
    def test_job_signature_tracks_native_winding_check(self):
        source = Path(inspect.getfile(rig_models.preserves_face_winding))
        scripts = Path(self.temp.name) / 'scripts'
        scripts.mkdir()
        helper = scripts / source.name
        helper.write_bytes(source.read_bytes())
        with patch.object(rig_jobs, '__file__', str(scripts / 'rig_jobs.py')):
            before = rig_jobs.code_signature()
            helper.write_bytes(helper.read_bytes() + b'\n# revised winding check\n')
            self.assertNotEqual(before, rig_jobs.code_signature())

    def test_configure_limits_respects_another_writer_and_reuses_step_lock(self):
        from rig_operations import mutate

        root = self.rig.root
        limits = {'attempts': 2}
        with job_lock(root), self.assertRaises(RigError) as busy:
            rig_jobs.configure_limits(load_rig(root), limits)
        self.assertEqual(busy.exception.report['code'], 'RIG_BUSY')
        self.assertEqual(load_rig(root).manifest, self.rig.manifest)
        result = mutate(root, 'configure', {'limits': limits})
        self.assertEqual(result['status'], 'succeeded')
        self.assertEqual(load_rig(root).manifest['limits']['attempts'], 2)

    def test_configure_existing_run_in_read_only_parent(self):
        from rig_operations import mutate

        root = self.rig.root
        parent = root.parent
        lock = parent / ('.' + root.name + '.rig.lock')
        self.assertTrue(lock.is_file())
        if os.name == 'posix':
            self.addCleanup(parent.chmod, parent.stat().st_mode & 0o777)
            parent.chmod(0o555)
        simulate_denial = os.name != 'posix' or os.access(parent, os.W_OK)
        mkdir = tempfile.mkdtemp

        def mkdtemp(suffix=None, prefix=None, dir=None):
            # Exercise the same refusal on Windows and under a privileged user.
            if simulate_denial and dir is not None and Path(dir) == parent:
                raise PermissionError('Parent does not allow a new directory')
            return mkdir(suffix, prefix, dir)

        with patch('tempfile.mkdtemp', mkdtemp), \
             patch.object(rig_jobs, '_prepare_revision', wraps=rig_jobs._prepare_revision) as prepare:
            result = mutate(root, 'configure', {'limits': {'attempts': 2}})
        stage = prepare.call_args.args[1]
        self.assertFalse(stage.resolve().is_relative_to(root.resolve()))
        self.assertFalse(stage.exists())
        self.assertEqual(result['status'], 'succeeded')
        reopened = load_rig(root)
        self.assertEqual(reopened.manifest['revision'], self.rig.manifest['revision'] + 1)
        self.assertEqual(reopened.manifest['limits']['attempts'], 2)
        self.assertEqual(read_json(root / 'job.json')['rig_sha256'], rig_signature(reopened.manifest))

    def test_custom_step_saves_revision_and_caches_reopened_signature(self):
        root = self.rig.root

        def rename(rig):
            rig.geometry.meshes[0].name = 'edited strip'
            rig_jobs.save_rig(rig)
            return {}

        result = run_step(root, 'rename', {}, rename, status='animation-ready')
        self.assertEqual(result['status'], 'succeeded')
        reopened = load_rig(root)
        self.assertEqual(reopened.geometry.meshes[0].name, 'edited strip')
        self.assertEqual(reopened.manifest['revision'], self.rig.manifest['revision'] + 1)
        signature = rig_signature(reopened.manifest)
        job = read_json(root/'job.json')
        self.assertEqual(result['rig_sha256'], signature)
        self.assertEqual(job['rig_sha256'], signature)
        self.assertEqual(job['steps']['rename']['output_sha256'], signature)
        self.assertEqual(run_step(root, 'rename', {}, rename, status='animation-ready')['status'], 'cached')

    def test_custom_step_can_configure_limits(self):
        def configure(rig):
            rig_jobs.configure_limits(rig, {'attempts': 2})

        run_step(self.rig.root, 'limits', {}, configure, status='animation-ready')
        self.assertEqual(load_rig(self.rig.root).manifest['limits']['attempts'], 2)
        self.assertEqual(read_json(self.rig.root/'job.json')['limits']['attempts'], 2)

    def test_custom_step_can_persist_correction_of_its_rig(self):
        correction = self.correction([dict(operation='weights', target='strip',
                                           value={'assignments': {'0': {'b1': 1.}}})])

        def correct(rig):
            apply_rig_corrections(rig, correction)

        with patch('rig_corrections.load_rig', side_effect=AssertionError('The step already loaded the rig')):
            result = run_step(self.rig.root, 'edit', {}, correct, status='animation-ready')
        reopened = load_rig(self.rig.root)
        self.assertIn(0, reopened.weights['strip'].locked)
        self.assertEqual(result['rig_sha256'], rig_signature(reopened.manifest))

    def test_custom_step_lock_is_only_for_its_rig_root_and_writer(self):
        root = self.rig.root
        other = fixture(self.temp.name, name='other')
        retained = []

        def assert_busy(rig):
            with self.assertRaises(RigError) as busy:
                rig_jobs.save_rig(rig)
            self.assertEqual(busy.exception.report['code'], 'RIG_BUSY')

        def action(rig):
            retained.append(rig)
            assert_busy(load_rig(root))
            assert_busy(deepcopy(rig))
            with ThreadPoolExecutor(max_workers=1) as worker:
                worker.submit(assert_busy, rig).result()
            with job_lock(other.root), patch.object(rig, 'root', other.root):
                assert_busy(rig)
            rig_jobs.save_rig(rig)

        run_step(root, 'probe', {}, action, status='animation-ready')
        with job_lock(root):
            assert_busy(retained[0])

    def test_custom_step_cannot_borrow_lock_for_root_changed_during_admission(self):
        other = fixture(self.temp.name, name='other')

        def redirect(rig):
            rig.root = other.root

        def action(rig):
            with self.assertRaises(RigError) as busy:
                rig_jobs.save_rig(rig)
            self.assertEqual(busy.exception.report['code'], 'RIG_BUSY')

        with job_lock(other.root):
            run_step(self.rig.root, 'probe', {}, action, status='animation-ready', admit=redirect)

    def test_nested_custom_step_restores_outer_writer_and_excludes_overlapping_save(self):
        other = fixture(self.temp.name, name='other')

        def outer(rig):
            def inner(nested):
                with self.assertRaises(RigError) as busy:
                    rig_jobs.save_rig(rig)
                self.assertEqual(busy.exception.report['code'], 'RIG_BUSY')
                rig_jobs.save_rig(nested)

            run_step(other.root, 'inner', {}, inner, status='animation-ready')

            def publish(root, files, rollback):
                with self.assertRaises(RigError) as busy, patch.object(rig_jobs, '_publish_revision_files', original):
                    rig_jobs.save_rig(rig)
                self.assertEqual(busy.exception.report['code'], 'RIG_BUSY')
                original(root, files, rollback)

            original = rig_jobs._publish_revision_files
            with patch.object(rig_jobs, '_publish_revision_files', publish):
                rig_jobs.save_rig(rig)

        run_step(self.rig.root, 'outer', {}, outer, status='animation-ready')
        for rig in (self.rig, other):
            self.assertEqual(load_rig(rig.root).manifest['revision'], rig.manifest['revision'] + 1)

    def test_failed_custom_step_does_not_retain_writer_access(self):
        retained = []

        def fail(rig):
            retained.append(rig)
            raise RigError('TEST_FAILURE', 'Stop before saving')

        with self.assertRaises(RigError) as failed:
            run_step(self.rig.root, 'fail', {}, fail, status='animation-ready')
        self.assertEqual(failed.exception.report['code'], 'TEST_FAILURE')
        with job_lock(self.rig.root), self.assertRaises(RigError) as busy:
            rig_jobs.save_rig(retained[0])
        self.assertEqual(busy.exception.report['code'], 'RIG_BUSY')

    def test_job_cache_bound_to_artifacts_and_single_writer(self):
        root=self.rig.root;calls=[]
        def action(r):calls.append(1);atomic_json(r.root/'validation/check.json',{'ok':True});return {'artifact_paths':['validation/check.json']}
        self.assertEqual(run_step(root,'probe',{},action,status='structurally-valid')['status'],'succeeded')
        self.assertEqual(run_step(root,'probe',{},action,status='structurally-valid')['status'],'cached');self.assertEqual(len(calls),1)
        (root/'validation/check.json').write_text('{}');run_step(root,'probe',{},action,status='structurally-valid');self.assertEqual(len(calls),2)
        with job_lock(root):
            with self.assertRaises(RigError):run_step(root,'other',{},action,status='structurally-valid')
    def test_failed_attempts_are_bounded_and_error_preserved(self):
        def action(r):raise RigError('TEST_FAILURE','Retained failure')
        for _ in range(3):
            with self.assertRaises(RigError):run_step(self.rig.root,'failure',{},action,status='structurally-valid')
        with self.assertRaises(RigError) as error:run_step(self.rig.root,'failure',{},action,status='structurally-valid')
        self.assertEqual(error.exception.report['code'],'RIG_ATTEMPTS');self.assertEqual(read_json(self.rig.root/'job.json')['steps']['failure']['attempts'],3)
        self.assertTrue((self.rig.root/'rig.json').is_file())
    def test_archive_restore_relocates_and_rejects_traversal(self):
        path=Path(self.temp.name)/'rig.zip';package_rig(self.rig.root,path)
        out=Path(self.temp.name)/'relocated';restore_rig(path,out);self.assertEqual(rig_signature(load_rig(out).manifest),rig_signature(self.rig.manifest))
        with zipfile.ZipFile(Path(self.temp.name)/'bad.zip','w') as z:z.writestr('../escape','bad')
        with self.assertRaises(RigError):restore_rig(Path(self.temp.name)/'bad.zip',Path(self.temp.name)/'bad')
        self.assertFalse((Path(self.temp.name)/'escape').exists())
    def test_restore_null_destination_does_not_create_parents(self):
        root = Path(self.temp.name)
        archive = root / 'rig.zip'; package_rig(self.rig.root, archive)
        for destination in (root / 'missing' / 'out\0tail', root / 'missing\0tail' / 'out'):
            with self.subTest(destination=destination):
                with self.assertRaisesRegex(ValueError, 'null byte'):
                    restore_rig(archive, destination)
                self.assertFalse((root / 'missing').exists())
    def test_package_preserves_existing_destination(self):
        destination = Path(self.temp.name) / 'existing.zip'
        destination.write_bytes(b'user-owned archive')
        before = destination.stat()
        with self.assertRaises(RigError) as error:
            package_rig(self.rig.root, destination)
        self.assertEqual(error.exception.report['code'], 'RIG_ARCHIVE_EXISTS')
        self.assertEqual(destination.read_bytes(), b'user-owned archive')
        self.assertEqual(destination.stat().st_ino, before.st_ino)

    def test_package_exclusive_publication_preserves_racing_file(self):
        destination = Path(self.temp.name) / 'racing.zip'
        original = rig_package._rename_no_replace
        def race(stage, target):
            if Path(target) == destination:
                target.write_bytes(b'concurrent writer')
            return original(stage, target)
        with patch.object(rig_package, '_rename_no_replace', side_effect=race):
            with self.assertRaises(FileExistsError):
                package_rig(self.rig.root, destination)
        self.assertEqual(destination.read_bytes(), b'concurrent writer')
        self.assertFalse(list(Path(self.temp.name).glob('.rig-package-*')))

    def test_package_holds_run_writer_lock(self):
        with job_lock(self.rig.root):
            with self.assertRaises(RigError) as error:
                package_rig(self.rig.root, Path(self.temp.name) / 'busy.zip')
        self.assertEqual(error.exception.report['code'], 'RIG_BUSY')

    def test_package_rejects_source_change_after_inventory(self):
        extra = self.rig.root / 'extra.bin'
        extra.write_bytes(b'original')
        original = rig_package._write_package_entry
        def changed(archive, root, entry):
            if entry['path'] == 'extra.bin':
                extra.write_bytes(b'modified')
            return original(archive, root, entry)
        destination = Path(self.temp.name) / 'changed.zip'
        with patch.object(rig_package, '_write_package_entry', side_effect=changed):
            with self.assertRaises(RigError) as error:
                package_rig(self.rig.root, destination)
        self.assertEqual(error.exception.report['code'], 'RIG_ARCHIVE_CHANGED')
        self.assertFalse(destination.exists())
        self.assertFalse(list(Path(self.temp.name).glob('.rig-package-*')))

    def test_package_rejects_new_file_during_capture(self):
        original = rig_package._write_package_entry
        def changed(archive, root, entry):
            result = original(archive, root, entry)
            (root / 'racing-addition.bin').write_bytes(b'new')
            return result
        destination = Path(self.temp.name) / 'changed.zip'
        with patch.object(rig_package, '_write_package_entry', side_effect=changed):
            with self.assertRaises(RigError) as error:
                package_rig(self.rig.root, destination)
        self.assertEqual(error.exception.report['code'], 'RIG_ARCHIVE_CHANGED')
        self.assertFalse(destination.exists())

    def test_package_streams_payloads_and_is_deterministic(self):
        extra = self.rig.root / 'large.bin'
        extra.write_bytes(b'bounded streaming payload' * 100000)
        original = Path.read_bytes
        def read(path):
            self.assertNotEqual(path, extra, 'Archive payload must be streamed')
            return original(path)
        first, second = (Path(self.temp.name) / name for name in ('one.zip', 'two.zip'))
        with patch.object(Path, 'read_bytes', read):
            package_rig(self.rig.root, first)
            package_rig(self.rig.root, second)
        self.assertEqual(sha256(first), sha256(second))
        restored = Path(self.temp.name) / 'streamed'
        restore_rig(first, restored)
        self.assertEqual(sha256(extra), sha256(restored / 'large.bin'))

    def make_package_source_link(self, link):
        try:
            link.symlink_to('../rig.json')
        except OSError as error:
            if os.name == 'nt' and getattr(error, 'winerror', None) == 1314:
                self.skipTest('Creating symlinks requires Windows developer mode or privilege')
            raise

    def test_package_source_link_skips_only_windows_privilege_error(self):
        link = self.rig.root / 'source' / 'linked.bin'
        denied = OSError('symlink privilege denied')
        denied.winerror = 1314
        other = OSError('another error')
        for platform, failure, expected in (('nt', denied, unittest.SkipTest),
                                             ('posix', denied, OSError),
                                             ('nt', other, OSError)):
            with self.subTest(platform=platform, failure=failure):
                with patch.object(os, 'name', platform), patch.object(Path, 'symlink_to', side_effect=failure):
                    with self.assertRaises(expected):
                        self.make_package_source_link(link)

    def test_package_names_a_link_without_the_local_folder(self):
        self.make_package_source_link(self.rig.root / 'source' / 'linked.bin')
        with self.assertRaises(RigError) as error:
            package_rig(self.rig.root, Path(self.temp.name) / 'link.zip')
        self.assertEqual((error.exception.report['code'], error.exception.report['asset']),
                         ('RIG_ARCHIVE_SYMLINK', 'source/linked.bin'))

    def test_package_rejects_special_files_without_blocking(self):
        if not hasattr(os, 'mkfifo'):
            self.skipTest('POSIX named pipes are unavailable')
        os.mkfifo(self.rig.root / 'fifo')
        with self.assertRaises(RigError) as error:
            package_rig(self.rig.root, Path(self.temp.name) / 'pipe.zip')
        self.assertEqual(error.exception.report['code'], 'RIG_MISSING_ASSET')

    def test_restore_rejects_malformed_inventory_with_structured_error(self):
        values = [[], {'schema_version': True, 'kind': 'hatch-3d-rig-package',
                       'rig_sha256': '0' * 64, 'files': []},
                  {'schema_version': 1, 'kind': 'hatch-3d-rig-package',
                   'rig_sha256': '0' * 64, 'files': [None]},
                  {'schema_version': 1, 'kind': 'hatch-3d-rig-package',
                   'rig_sha256': '0' * 64, 'files': [{'path': 1, 'sha256': '0' * 64, 'bytes': 0}]}]
        for index, value in enumerate(values):
            archive = Path(self.temp.name) / ('bad-inventory-%s.zip' % index)
            with zipfile.ZipFile(archive, 'w') as output:
                output.writestr('inventory.json', json.dumps(value))
            with self.subTest(value=value), self.assertRaises(RigError) as error:
                restore_rig(archive, Path(self.temp.name) / ('bad-restore-%s' % index))
            self.assertEqual(error.exception.report['code'], 'RIG_ARCHIVE_INVENTORY')

    def test_package_directory_scan_stops_at_budget(self):
        root = Path(self.temp.name) / 'many-files'
        root.mkdir()
        for index in range(100):
            (root / str(index)).write_bytes(b'')
        original = os.scandir
        consumed = []
        @contextmanager
        def counted(path):
            with original(path) as entries:
                def iterate():
                    for entry in entries:
                        consumed.append(entry.name)
                        yield entry
                yield iterate()
        limits = dict(self.rig.manifest['limits'], archive_files=2)
        with patch.object(rig_package.os, 'scandir', counted):
            with self.assertRaises(RigError) as error:
                rig_package._package_entries(root, limits)
        self.assertEqual(error.exception.report['code'], 'RIG_ARCHIVE_LIMIT')
        self.assertLessEqual(len(consumed), 3)

    def test_restore_rejects_aliased_inventory_name(self):
        archive = Path(self.temp.name) / 'aliased-inventory.zip'
        with zipfile.ZipFile(archive, 'w') as output:
            output.writestr('INVENTORY.JSON', '{}')
        with self.assertRaises(RigError) as error:
            restore_rig(archive, Path(self.temp.name) / 'aliased-restore')
        self.assertEqual(error.exception.report['code'], 'RIG_ARCHIVE_INVENTORY')

    def test_restore_bounds_inventory_before_decompression(self):
        archive = Path(self.temp.name) / 'oversized-inventory.zip'
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as output:
            output.writestr('inventory.json', b' ' * 65)
        with patch.object(rig_package, 'MAX_JSON_BYTES', 64):
            with self.assertRaises(RigError) as error:
                restore_rig(archive, Path(self.temp.name) / 'too-large')
        self.assertEqual(error.exception.report['code'], 'RIG_ARCHIVE_INVENTORY')

    def test_demo_browser_reverification_uses_fresh_viewer_and_keeps_evidence(self):
        import verify_rig_demos
        rig = self.rig
        retained = rig.root/'review-ui'
        retained.mkdir()
        (retained/'character.glb').write_bytes(b'old baked motion')
        evidence = rig.root/'validation/threejs.json'
        evidence.parent.mkdir(parents=True, exist_ok=True)
        evidence.write_text('old evidence')
        def build(asset, destination):
            destination.mkdir()
            (destination/'character.glb').write_bytes(b'fresh baked motion')
        def compare(asset, destination, *, screenshot):
            self.assertNotEqual(destination, retained)
            self.assertEqual((destination/'character.glb').read_bytes(), b'fresh baked motion')
            screenshot.write_bytes(b'first screenshot')
            return {'ok': True, 'max_vertex_error_m': 0., 'screenshot_sha256': sha256(screenshot)}
        with patch('rig_viewer.create_review_ui', side_effect=build), patch('rig_browser.verify_browser', side_effect=compare):
            report, report_path = verify_rig_demos.verify_demo_browser(rig)
        self.assertTrue(report['ok'])
        self.assertEqual((retained/'character.glb').read_bytes(), b'old baked motion')
        self.assertEqual(evidence.read_text(), 'old evidence')
        self.assertEqual(read_json(report_path), report)
        screenshot = report_path.parent/'browser.png'
        self.assertEqual(sha256(screenshot), report['screenshot_sha256'])
        def fail_after_screenshot(asset, destination, *, screenshot):
            screenshot.write_bytes(b'different screenshot')
            raise RuntimeError('page error')
        with patch('rig_viewer.create_review_ui', side_effect=build), patch('rig_browser.verify_browser', side_effect=fail_after_screenshot):
            with self.assertRaises(RuntimeError):
                verify_rig_demos.verify_demo_browser(rig)
        self.assertEqual(read_json(report_path), report)
        self.assertEqual(sha256(screenshot), report['screenshot_sha256'])

    def test_demo_browser_saves_failed_comparisons(self):
        from verify_rig_demos import verify_demo_browser
        rig = self.rig
        shots = []
        def compare(asset, destination, *, screenshot):
            screenshot.parent.mkdir(parents=True, exist_ok=True)
            screenshot.write_bytes(bytes([len(shots)]))
            shots.append(screenshot)
            return dict(ok=False, max_vertex_error_m=.02, clips=[dict(id='walk', time=.5)],
                        screenshot_sha256=sha256(screenshot))
        with patch('rig_viewer.create_review_ui', side_effect=lambda asset, path: path.mkdir()), \
             patch('rig_browser.verify_browser', side_effect=compare):
            for _ in range(3):
                with self.assertRaises(RigError) as caught:
                    verify_demo_browser(rig)
                self.assertEqual(caught.exception.report['code'], 'RIG_DEMO_BROWSER')
        self.assertEqual(shots[0], rig.root/'preview/browser.png')
        self.assertEqual(len(set(shots)), 3)
        for index, shot in enumerate(shots):
            folder = shot.parent if index else rig.root/'validation'
            report = read_json(folder/'threejs.json')
            self.assertFalse(report['ok'])
            self.assertEqual(report['clips'], [dict(id='walk', time=.5)])
            self.assertEqual(report['screenshot_sha256'], sha256(shot))

    def test_demo_browser_rebuild_preserves_previous_evidence(self):
        from verify_rig_demos import verify_demo_browser
        rig = self.rig
        original = rig.root/'preview/browser.png'
        evidence = rig.root/'validation/threejs.json'
        original.parent.mkdir(parents=True, exist_ok=True)
        original.write_bytes(b'passing')
        report = dict(ok=True, screenshot_sha256=sha256(original))
        atomic_json(evidence, report)
        def fail(asset, destination, *, screenshot):
            screenshot.write_bytes(b'failed')
            raise RuntimeError('page error')
        with patch('rig_viewer.create_review_ui', side_effect=lambda asset, path: path.mkdir()), \
             patch('rig_browser.verify_browser', side_effect=fail):
            with self.assertRaises(RuntimeError):
                verify_demo_browser(rig)
        self.assertEqual(read_json(evidence), report)
        self.assertEqual(sha256(original), report['screenshot_sha256'])

    def test_retained_viewer_before_comparison_support_is_complete(self):
        from rig_viewer import review_ui_complete
        retained = Path(__file__).resolve().parents[1]/'examples/rig-3d/humanoid/review-ui'
        self.assertTrue(review_ui_complete(retained))

    def test_retained_viewer_requires_picking_only_when_imported(self):
        from rig_viewer import create_review_ui, review_ui_complete
        retained = self.rig.root/'review-ui'
        create_review_ui(self.rig, retained)
        (retained/'viewer-picking.js').unlink()
        self.assertTrue(review_ui_complete(retained))
        with (retained/'viewer.js').open('a', encoding='utf-8') as entry:
            entry.write("\nimport './viewer-picking.js'\n")
        self.assertFalse(review_ui_complete(retained))

    def test_demo_verification_links_only_complete_retained_viewers(self):
        import verify_rig_demos
        from rig_viewer import create_review_ui
        rig = self.rig
        retained = rig.root/'review-ui'
        create_review_ui(rig, retained)
        # Simulate a bundle generated before the standalone analysis modules shipped.
        (retained/'viewer-picking.js').unlink()
        (retained/'viewer-pose-deltas.js').unlink()
        (retained/'viewer-boundaries.js').unlink()
        rig.clips.update({str(i): rig.clips['bend'] for i in range(6)})
        def build(asset, destination):
            destination.mkdir()
        def compare(asset, destination, *, screenshot):
            screenshot.write_bytes(b'fresh')
            return dict(ok=True, version='test', browser='test', max_vertex_error_m=0.,
                        screenshot_sha256=sha256(screenshot))
        with patch.object(verify_rig_demos, 'ARCHETYPES', ('robotic',)), \
             patch.object(verify_rig_demos, 'load_rig', return_value=rig), \
             patch('rig_validation.validate_rig', return_value={'ok': True, 'metrics': {}}), \
             patch('rig_validation.test_motion_ranges', return_value={'report': {'ok': True}}), \
             patch('rig_gltf.export_gltf', return_value={}), \
             patch('rig_import.load_character_model'), \
             patch('rig_interop.compare_imported', return_value={'ok': True}), \
             patch('rig_viewer.create_review_ui', side_effect=build), \
             patch('rig_browser.verify_browser', side_effect=compare):
            for missing in ('index.html', 'character.glb', 'review.json', 'viewer.js',
                            'viewer-comparison.js', 'viewer-ik.js', 'vendor/build/three.core.min.js', None):
                with self.subTest(missing=missing):
                    if missing:
                        path = retained/missing
                        original = path.read_bytes()
                        path.unlink()
                    try:
                        result = verify_rig_demos.verify(Path(self.temp.name), browser=True)
                        entry = result['fixtures'][0]
                        self.assertNotIn('viewer', entry['artifacts'])
                        if missing:
                            self.assertNotIn('retained_viewer', entry['artifacts'])
                            self.assertFalse(path.exists())
                        else:
                            self.assertEqual(entry['artifacts']['retained_viewer'], 'robotic/review-ui/index.html')
                        self.assertEqual(entry['threejs']['comparison_viewer'], 'fresh temporary viewer')
                        # The fixture stands in for the named demo, so resolve paths under its root.
                        report_path = rig.root/Path(*Path(entry['threejs']['report']).parts[1:])
                        screenshot_path = rig.root/Path(*Path(entry['threejs']['screenshot']).parts[1:])
                        self.assertEqual(read_json(report_path)['screenshot_sha256'], sha256(screenshot_path))
                    finally:
                        if missing:
                            path.write_bytes(original)

    def test_repeated_demo_verification_preserves_retained_archives(self):
        import verify_rig_demos
        root = Path(self.temp.name) / 'demo-verification'
        root.mkdir()
        for name in ('humanoid-retarget', 'quadruped-retarget'):
            fixture(root, name=name)
        packages = root / 'packages'
        packages.mkdir()
        retained = packages / 'humanoid-retarget.zip'
        retained.write_bytes(b'previous retained archive')
        with patch.object(verify_rig_demos, 'ARCHETYPES', ()):
            first = verify_rig_demos.verify(root, archives=True)
            second = verify_rig_demos.verify(root, archives=True)
        self.assertEqual(retained.read_bytes(), b'previous retained archive')
        first_paths = [item['archive']['path'] for item in first['fixtures']]
        second_paths = [item['archive']['path'] for item in second['fixtures']]
        self.assertTrue(set(first_paths).isdisjoint(second_paths))
        for report in (first, second):
            for item in report['fixtures']:
                path = root / item['archive']['path']
                self.assertEqual(sha256(path), item['archive']['sha256'])
                self.assertTrue(item['archive']['restored_and_evaluated'])

    def test_restore_rejects_dangling_destination_symlink_before_extraction(self):
        home = Path(self.temp.name)
        archive = home / 'rig.zip'
        package_rig(self.rig.root, archive)
        destination = home / 'restored'
        target = home / 'missing-target'
        try:
            destination.symlink_to(target, target_is_directory=True)
        except OSError as error:
            if os.name == 'nt' and getattr(error, 'winerror', None) == 1314:
                self.skipTest('Windows symlink creation privilege is unavailable: ' + str(error))
            raise
        before = destination.lstat()
        linked_target = destination.readlink()

        with patch.object(rig_package.tempfile, 'mkdtemp', wraps=tempfile.mkdtemp) as create_stage:
            with self.assertRaises(RigError) as error:
                restore_rig(archive, destination)
        self.assertEqual(error.exception.report['code'], 'RIG_RESTORE_EXISTS')
        create_stage.assert_not_called()
        self.assertTrue(destination.is_symlink())
        after = destination.lstat()
        self.assertEqual((after.st_dev, after.st_ino), (before.st_dev, before.st_ino))
        self.assertEqual(destination.readlink(), linked_target)
        self.assertFalse(target.exists())
        self.assertFalse(list(home.glob('.rig-restore-*')))
    def test_restore_preserves_empty_destination_racing_publication(self):
        home = Path(self.temp.name)
        archive = home / 'rig.zip'
        package_rig(self.rig.root, archive)
        destination = home / 'restored'
        unrelated = home / '.rig-restore-unrelated'
        unrelated.mkdir()
        (unrelated / 'keep.txt').write_bytes(b'Independent staging directory')
        original_publish = rig_package._rename_no_replace
        staged, created = [], []

        def race(stage, target):
            staged.append(stage)
            target.mkdir()
            status = target.stat()
            created.append((status.st_dev, status.st_ino))
            return original_publish(stage, target)

        with patch.object(rig_package, '_rename_no_replace', side_effect=race):
            with self.assertRaises(FileExistsError):
                restore_rig(archive, destination)
        self.assertEqual(len(created), 1)
        status = destination.stat()
        self.assertEqual((status.st_dev, status.st_ino), created[0])
        self.assertEqual(list(destination.iterdir()), [])
        self.assertFalse(staged[0].exists())
        self.assertEqual(list(home.glob('.rig-restore-*')), [unrelated])
        self.assertEqual((unrelated / 'keep.txt').read_bytes(), b'Independent staging directory')
    def test_duplicate_archive_names_and_tamper_are_rejected(self):
        path=Path(self.temp.name)/'rig.zip';package_rig(self.rig.root,path)
        with zipfile.ZipFile(path,'a') as z:z.writestr('extra.txt','not in inventory')
        with self.assertRaises(RigError):restore_rig(path,Path(self.temp.name)/'bad')
    def test_synthetic_receipt_cannot_approve_and_stale_evidence_fails(self):
        r=self.rig;atomic_json(r.root/'validation/evidence.json',{'rendered':False})
        receipt=dict(schema_version=1,kind='hatch-3d-rig-review',rig_id=r.manifest['id'],rig_version=r.manifest['version'],expected_sha256=rig_signature(r.manifest),
            author='synthetic fixture',reviewer_kind='synthetic-test',created_at=timestamp(),fixture=True,
            evidence=[dict(path='validation/evidence.json',sha256=sha256(r.root/'validation/evidence.json'))],
            dimensions={k:dict(verdict='approved',note='Synthetic test, not a real visual review.') for k in REVIEW_DIMENSIONS})
        with self.assertRaises(RigError):apply_review(r,receipt)
        receipt['dimensions']={k:dict(verdict='unreviewed',note='Pending human inspection.') for k in REVIEW_DIMENSIONS}
        self.assertEqual(apply_review(r,receipt)['status'],'pending')
        (r.root/'validation/evidence.json').write_text('{}')
        with self.assertRaises(RigError):apply_review(r,receipt)
    def test_state_catalog_is_selective_and_missing_capability_is_explicit(self):
        result=map_states(self.rig,recipes={'waving':'bend','static-neutral':'bend'},selected=['waving','static-neutral','flying'])
        self.assertEqual(result['total_catalog_states'],416);self.assertFalse(result['all_416_animated'])
        self.assertEqual(result['mapping']['waving']['status'],'requires-rig-capability')
        self.assertEqual(result['mapping']['static-neutral']['status'],'needs-review')


class RigImportTransactionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.home=Path(self.temp.name)
        self.rig=fixture(self.home)
        self.source=self.rig.root/self.rig.manifest['source']['path']
        self.destination=self.home/'new-import'

    def test_source_changed_after_capture_cannot_change_published_provenance(self):
        expected=self.source.read_bytes();original=rig_source_snapshot.import_snapshot
        def captured(*args, **kwargs):
            result=original(*args, **kwargs)
            self.source.write_bytes(b'changed original after decoding')
            return result
        with patch.object(rig_source_snapshot,'import_snapshot',side_effect=captured):
            created=create_run(self.source,self.destination)
        retained=created.root/created.manifest['source']['path']
        self.assertEqual(retained.read_bytes(),expected)
        self.assertEqual(created.manifest['source']['sha256'],sha256(retained))
        self.assertEqual(created.geometry.vertex_count,self.rig.geometry.vertex_count)
        load_rig(self.destination)

    def test_failed_staging_does_not_leave_partial_run(self):
        original=rig_jobs.atomic_json
        def failing(path, value):
            if Path(path).name=='import.json':raise OSError('injected disk failure')
            return original(path,value)
        with patch.object(rig_jobs,'atomic_json',side_effect=failing):
            with self.assertRaises(OSError):create_run(self.source,self.destination)
        self.assertFalse(self.destination.exists())
        self.assertFalse(list(self.home.glob('.rig-import-*')))
        load_rig(self.rig.root)

    def test_existing_empty_destination_is_preserved(self):
        self.destination.mkdir();before=self.destination.stat()
        with self.assertRaises(RigError) as caught:create_run(self.source,self.destination)
        self.assertEqual(caught.exception.report['code'],'RIG_RUN_EXISTS')
        after=self.destination.stat()
        self.assertEqual((before.st_dev,before.st_ino),(after.st_dev,after.st_ino))
        self.assertEqual(list(self.destination.iterdir()),[])

    def test_racing_destination_is_preserved_and_stage_removed(self):
        original=rig_jobs._rename_no_replace
        def racing(stage,target):
            target.mkdir();(target/'keep').write_bytes(b'other writer')
            return original(stage,target)
        with patch.object(rig_jobs,'_rename_no_replace',side_effect=racing):
            with self.assertRaises(RigError) as caught:create_run(self.source,self.destination)
        self.assertEqual(caught.exception.report['code'],'RIG_RUN_EXISTS')
        self.assertEqual((self.destination/'keep').read_bytes(),b'other writer')
        self.assertFalse(list(self.home.glob('.rig-import-*')))
