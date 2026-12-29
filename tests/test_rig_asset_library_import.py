"""Offline native import with real Khronos validation and canonical reopening."""
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import shutil
import tempfile
from threading import Event
from types import SimpleNamespace
import traceback
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import asset_import_blender
from asset_library import AssetLibrary
from asset_library_import import ImportPipeline, resolve_import
from rig_errors import RigError
from rig_gltf import GltfBuilder, read_gltf
from rig_import import load_character_model

ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = Path(os.environ.get('HATCH_GLTF_VALIDATOR_ROOT',
                               ROOT / 'tools/rig/node_modules/gltf-validator'))
IDENTITY = dict(id='triangle', namespace='fixtures', library='test-library',
                slug='triangle', name='Triangle', kind='prop', subtype='mesh',
                created_at='2026-10-23T00:00:00Z', attribution='Test author', owner='Test author')
METADATA = dict(description='Authored test geometry', category='geometry',
                author='Test author', publisher='Test author', source_url='local:test-fixture',
                license='CC0-1.0', allowed_uses=['test'], keywords=[], style_refs=[],
                capabilities=[], review_status='unreviewed')
STATIC_OBJ = (b'# exact source with CRLF and tab indentation\r\n'
              b"o Baker's Panel\r\n"
              b'\tv\t0 0 0\r\nv 2 0 0\r\nv 2 1 0\r\nv 0 1 0\r\n'
              b'vt 0 0\r\nvt 1 0\r\nvt 1 1\r\nvt 0 1\r\nvt 0.25 0.5\r\n'
              b'vn 0 0 1\r\ns off\r\n'
              b'f 1/1/1 2/2/1 3/3/1\r\nf -4/5/1 -2/3/1 -1/4/1\r\n')


class BlenderDeadlineTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.clock = self.enterContext(patch.object(asset_import_blender, 'time'))
        self.clock.monotonic.return_value = 9.95
        self.system = self.enterContext(patch.object(asset_import_blender, 'os'))
        self.signal = self.enterContext(patch.object(asset_import_blender, 'signal'))
        self.system.wait4.return_value = (0, 0, None)
        self.launch = self.enterContext(patch.object(asset_import_blender.subprocess, 'Popen'))

    def assert_timeout(self, check_cancelled):
        limits = dict(memory_bytes=512 * 1024**2, timeout_seconds=10)
        with self.assertRaises(RigError) as error:
            asset_import_blender._run('blender', 'reopen', self.root, limits, 4096, 10, check_cancelled)
        self.assertEqual(error.exception.report['code'], 'ASSET_BLENDER_TIMEOUT')

    def test_slow_prelaunch_check_exhausts_shared_deadline(self):
        def slow_check():
            self.clock.monotonic.return_value = 10.05
            return False

        self.assert_timeout(slow_check)
        self.launch.assert_not_called()

    def test_expired_live_child_is_reaped_before_another_check(self):
        def still_running(pid, flags):
            self.clock.monotonic.return_value = 10
            return 0, 0, None

        self.system.wait4.side_effect = still_running
        checks = []

        def check():
            checks.append(self.clock.monotonic())
            return False

        self.assert_timeout(check)
        self.assertEqual(checks, [9.95])
        self.system.killpg.assert_called_once_with(self.launch.return_value.pid, self.signal.SIGKILL)
        self.launch.return_value.wait.assert_called_once_with()

    def test_slow_live_check_times_out_without_sleeping(self):
        def check():
            if self.system.wait4.called:
                self.clock.monotonic.return_value = 10.05
            return False

        self.assert_timeout(check)
        self.clock.sleep.assert_not_called()
        self.system.killpg.assert_called_once_with(self.launch.return_value.pid, self.signal.SIGKILL)
        self.launch.return_value.wait.assert_called_once_with()


class ObjTriangulationTests(unittest.TestCase):
    def test_rejects_collinear_final_ear(self):
        from rig_obj import triangulate_polygon

        # Clipping vertex 1 leaves vertex 2 on the edge from 3 to 4.
        points = np.array([[0, 0, 0], [1, 0, 0], [2, -1, 0], [0, 1, 0]], dtype=float)
        with self.assertRaises(RigError) as error:
            triangulate_polygon(points)
        self.assertEqual(error.exception.report['code'], 'RIG_OBJ_POLYGON')


class ProbeCleanupTests(unittest.TestCase):
    def test_cleanup_failure_preserves_cancellation_and_reports_success_cleanup(self):
        original = RigError('CALLER_DEADLINE', 'Caller deadline expired.', correction='Retry later.')
        cleanup = tempfile.TemporaryDirectory.cleanup

        def cleanup_error(directory):
            cleanup(directory)
            raise OSError('synthetic temporary cleanup failure')

        checks = iter((False, original))

        def cancel_at_second_check():
            answer = next(checks)
            if isinstance(answer, RigError):
                raise answer
            return answer

        pipeline = ImportPipeline.__new__(ImportPipeline)
        pipeline.cancelled = cancel_at_second_check
        pipeline.limits = {}
        snapshot = dict(path=Path('triangle.glb'), original_filename='triangle.glb')
        with patch.object(pipeline, '_snapshot', return_value=snapshot), \
             patch('asset_library_import._inspect', return_value=(None, None, [], [], {})), \
             patch.object(tempfile.TemporaryDirectory, 'cleanup', autospec=True, side_effect=cleanup_error):
            with self.assertRaises(RigError) as error:
                pipeline.probe('triangle.glb')
            self.assertIs(error.exception, original)
            pipeline.cancelled = None
            with self.assertRaises(RigError) as error:
                pipeline.probe('triangle.glb')
            self.assertEqual(error.exception.report['code'], 'ASSET_IMPORT_IO')


class ImportGuideTests(unittest.TestCase):
    def test_fixture_marking_documents_replacement_and_source_preservation(self):
        guide = (ROOT / 'references/asset-library/import.md').read_text(encoding='utf-8')
        guide = ' '.join(guide.split())
        self.assertIn('Fixture marking replaces a non-object value at either '
                      '`asset.extras` or `asset.extras.hatchSource` in `normalized.glb`.', guide)
        self.assertIn('The retained source preserves the original bytes.', guide)


@unittest.skipUnless(shutil.which('node') and (VALIDATOR / 'package.json').is_file(),
                     'Requires the pinned offline Khronos glTF validator')
class NativeImportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.library_path = self.root / 'library'
        self.library = AssetLibrary(self.library_path, create=True)
        self.library.upgrade_storage()
        self.pipeline = ImportPipeline(self.library)
        self.license = self.root / 'license.txt'
        self.license.write_bytes(b'Engineering test fixture. CC0-1.0.\n')

    def import_source(self, path, *, version='1.0.0', **kwargs):
        return self.pipeline.import_asset(path, identity=IDENTITY, version=version,
                                          metadata=METADATA, license_file=self.license, **kwargs)

    def triangle_glb(self):
        source = self.root / 'triangle.glb'
        builder = GltfBuilder()
        positions = builder.accessor([[0, 0, 0], [1, 0, 0], [0, 1, 0]], 'VEC3', bounds=True, target=34962)
        builder.json.update(scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
                            meshes=[dict(primitives=[dict(attributes=dict(POSITION=positions))])])
        builder.write(source)
        return source

    def test_pre_cancelled_probe_and_import_stop_before_acquisition(self):
        source = self.triangle_glb()
        self.pipeline = ImportPipeline(self.library, cancelled=lambda: True)
        with patch.object(self.pipeline, '_snapshot') as snapshot, \
             patch('asset_library_import.read_source_bytes') as license_read:
            for operation in (self.pipeline.probe, self.import_source):
                with self.assertRaises(RigError) as error:
                    operation(source)
                self.assertEqual(error.exception.report['code'], 'LIBRARY_IMPORT_CANCELLED')
        snapshot.assert_not_called()
        license_read.assert_not_called()
        self.assertEqual(self.library.list_references(), [])

    def test_cancellation_check_errors_are_not_blame_on_the_asset(self):
        source = self.triangle_glb()
        original = RigError('CALLER_DEADLINE', 'Caller deadline expired.', correction='Retry later.')

        class Unreadable:
            def __bool__(self):
                raise ValueError('unreadable answer')

        for answer in (original, ValueError('callback failed'), Unreadable(), True):
            for operation in ('probe', 'import'):
                for checkpoint in (1, 2):
                    with self.subTest(answer=type(answer).__name__, operation=operation, checkpoint=checkpoint):
                        calls = []

                        def check():
                            calls.append(None)
                            if len(calls) < checkpoint:
                                return False
                            if isinstance(answer, Exception):
                                raise answer
                            return answer

                        self.pipeline = ImportPipeline(self.library, cancelled=check)
                        with self.assertRaises(RigError) as error:
                            if operation == 'probe':
                                self.pipeline.probe(source)
                            else:
                                self.import_source(source, fixture=True)
                        if answer is original:
                            self.assertIs(error.exception, original)
                            self.assertEqual(error.exception.report['correction'], 'Retry later.')
                        else:
                            expected = 'LIBRARY_IMPORT_CANCELLED' if answer is True else 'ASSET_IMPORT_CANCEL_CHECK'
                            self.assertEqual(error.exception.report['code'], expected)
                            self.assertNotIn('Cannot process', error.exception.report['message'])
        self.assertEqual(self.library.list_references(), [])

    def test_cancel_verified_native_glb_before_registration(self):
        source = self.triangle_glb()
        original = source.read_bytes()
        reports = {}

        def cancel_when_verified():
            for report in self.root.glob('asset-gltf-import-*/import-report.json'):
                reports['import'] = json.loads(report.read_bytes())
                for name in ('source', 'normalized'):
                    reports[name] = json.loads(report.with_name(name + '-khronos.json').read_bytes())
            return bool(reports)

        self.pipeline = ImportPipeline(self.library, cancelled=cancel_when_verified)
        with patch.object(tempfile, 'tempdir', str(self.root)), \
             patch.object(self.library, 'register', wraps=self.library.register) as register:
            with self.assertRaises(RigError) as error:
                self.import_source(source, fixture=True)
        self.assertEqual(error.exception.report['code'], 'LIBRARY_IMPORT_CANCELLED')
        register.assert_not_called()
        self.assertEqual(reports['import']['native_observation']['triangles'], 1)
        self.assertEqual(reports['source']['asset_sha256'], hashlib.sha256(original).hexdigest())
        self.assertTrue(reports['source']['ok'])
        self.assertTrue(reports['normalized']['ok'])
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual(list(self.root.glob('asset-gltf-import-*')), [])
        self.assertEqual(AssetLibrary(self.library_path).list_references(), [])

    def test_cancel_while_registration_waits_for_writer_leaves_no_durable_content(self):
        source = self.triangle_glb()
        cancelled, waiting = Event(), Event()
        self.pipeline = ImportPipeline(self.library, cancelled=cancelled.is_set)
        begin_writer = self.library._begin_writer

        def observe_writer(db):
            # SQLite invokes this trace before its actual BEGIN competes for the lock.
            db.set_trace_callback(lambda sql: waiting.set() if sql == 'BEGIN IMMEDIATE' else None)
            begin_writer(db)

        store = self.library.storage.root
        before = {name: set((store / name).iterdir()) for name in ('commits', 'blobs')}
        with patch.object(self.library, '_begin_writer', observe_writer), ThreadPoolExecutor(1) as pool:
            with self.library._connect() as blocker:
                blocker.execute('BEGIN IMMEDIATE')
                result = pool.submit(self.import_source, source, fixture=True)
                self.assertTrue(waiting.wait(15), 'Native import did not attempt registration')
                self.assertFalse(result.done())
                cancelled.set()
            with self.assertRaises(RigError) as error:
                result.result(timeout=10)
        self.assertEqual(error.exception.report['code'], 'LIBRARY_IMPORT_CANCELLED')
        for name in before:
            self.assertEqual(set((store / name).iterdir()), before[name])
        reopened = AssetLibrary(self.library_path)
        self.assertEqual(reopened.list_references(), [])
        with reopened._connect() as db:
            for table in ('versions', 'blobs', 'annotations'):
                self.assertEqual(db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0], 0)

    @unittest.skipUnless(
        os.environ.get('HATCH_BLENDER') and hasattr(os, 'wait4') and Path('/usr/bin/prlimit').is_file(),
        'Requires pinned Blender 4.5.3 on Linux with prlimit and wait4',
    )
    def test_cancel_in_flight_blender_child_is_reaped(self):
        system_wait4 = os.wait4
        live = []

        def observe_child(pid, flags):
            result = system_wait4(pid, flags)
            if result[0] == 0:
                live.append(pid)
            return result

        self.pipeline = ImportPipeline(self.library, cancelled=lambda: bool(live))
        with patch('asset_import_blender.os.wait4', side_effect=observe_child):
            with self.assertRaises(RigError) as error:
                self.pipeline.import_blender_fixture(
                    identity=IDENTITY, version='1.0.0', metadata=METADATA, license_file=self.license)
        self.assertEqual(error.exception.report['code'], 'LIBRARY_IMPORT_CANCELLED')
        self.assertEqual(len(set(live)), 1)
        with self.assertRaises(ChildProcessError):
            system_wait4(live[0], os.WNOHANG)
        self.assertEqual(AssetLibrary(self.library_path).list_references(), [])

    def external_source(self):
        source = self.root / 'fixture.gltf'
        (self.root / 'resources').mkdir()
        buffer = struct.pack('<9f', 0, 0, 0, 1, 0, 0, 0, 1, 0)
        (self.root / 'resources/triangle.bin').write_bytes(buffer)
        image = BytesIO()
        Image.new('RGB', (2, 2), 'red').save(image, format='PNG')
        (self.root / 'resources/paint.png').write_bytes(image.getvalue())
        value = dict(asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=[0])],
                     nodes=[dict(mesh=0)], meshes=[dict(primitives=[
                         dict(attributes=dict(POSITION=0, TEXCOORD_0=1), material=0)])],
                     buffers=[dict(byteLength=len(buffer), uri='resources/triangle.bin')],
                     bufferViews=[dict(buffer=0, byteLength=len(buffer), target=34962)],
                     accessors=[dict(bufferView=0, componentType=5126, count=3, type='VEC3',
                                     min=[0, 0, 0], max=[1, 1, 0]),
                                dict(componentType=5126, count=3, type='VEC2')],
                     images=[dict(uri='resources/paint.png')], textures=[dict(source=0)],
                     materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)))])
        source.write_text(json.dumps(value), encoding='utf-8')
        return source

    def test_external_gltf_is_normalized_and_reopens_with_exact_sources(self):
        path = self.external_source()
        probe = self.pipeline.probe(path)
        self.assertFalse(probe['geometry_validated'])
        self.assertEqual({entry['path']: entry['roles'] for entry in probe['files']},
                         {'model.gltf': ['source'], 'resources/paint.png': ['texture'],
                          'resources/triangle.bin': ['buffer']})
        sources = {'source/model.gltf': path.read_bytes(), 'license.txt': self.license.read_bytes()}
        for name in ('resources/paint.png', 'resources/triangle.bin'):
            sources['source/' + name] = (self.root / name).read_bytes()
        scale = 1.000000001
        reference = self.import_source(path, fixture=True, unit_scale=scale)
        path.unlink()
        shutil.rmtree(self.root / 'resources')
        self.license.unlink()
        reopened = AssetLibrary(self.library_path)
        manifest = reopened.resolve(reference)
        self.assertEqual(len(manifest['provenance']['sources']), 3)
        self.assertEqual(manifest['previews'], [])
        self.assertTrue(manifest['provenance']['fixture'])
        for logical_path, original in sources.items():
            self.assertEqual(reopened.read_file(reference, logical_path), original)
        report = resolve_import(reopened, reference)
        self.assertEqual(report['source_sha256'], hashlib.sha256(sources['source/model.gltf']).hexdigest())
        output = reopened.read_file(reference, 'normalized.glb')
        self.assertEqual(report['normalized_sha256'], hashlib.sha256(output).hexdigest())
        self.assertEqual(manifest['provenance']['conversions'][0]['outputs'][0]['sha256'],
                         report['normalized_sha256'])
        self.assertFalse(report['diagnostic']['visual_approval'])
        self.assertEqual(report['diagnostic']['geometry'], 'base-mesh-before-morphs-and-skinning')
        self.assertIn('punctual light range', report['unchanged_metadata_lengths'])
        with Image.open(BytesIO(reopened.read_file(reference, 'diagnostic.png'))) as preview:
            self.assertEqual(preview.size, (256, 256))
        normalized = self.root / 'normalized.glb'
        normalized.write_bytes(output)
        doc = read_gltf(normalized).json
        self.assertEqual(doc['nodes'][1]['matrix'][0], scale)
        self.assertEqual(doc['images'][0]['bufferView'], 1)
        self.assertEqual(doc['textures'], [dict(source=0)])
        self.assertEqual(doc['buffers'][0].keys(), {'byteLength'})
        self.assertTrue(load_character_model(normalized).report['fixture'])

    def test_cancel_after_obj_parse_stops_probe_and_skips_glb_validation(self):
        from rig_obj import import_obj

        source = self.root / 'panel.obj'
        source.write_bytes(STATIC_OBJ)
        for operation in (self.pipeline.probe, self.import_source):
            with self.subTest(operation=operation.__name__), \
                 patch('rig_obj.import_obj', wraps=import_obj) as parse, \
                 patch('asset_library_import._checked') as validate:
                self.pipeline.cancelled = lambda: parse.called
                with self.assertRaises(RigError) as error:
                    operation(source)
                self.assertEqual(error.exception.report['code'], 'LIBRARY_IMPORT_CANCELLED')
                validate.assert_not_called()
        self.assertEqual(self.library.list_references(), [])

    def test_static_obj_retains_exact_bytes_and_mesh_attributes(self):
        source = self.root / 'authored.OBJ'
        payload = STATIC_OBJ
        source.write_bytes(payload)
        probe = self.pipeline.probe(source)
        self.assertEqual(probe['format'], 'obj')
        self.assertTrue(probe['geometry_validated'])
        self.assertEqual(probe['files'], [dict(path='model.obj', roles=['source'],
                         sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))])
        preflight = probe['preflight']
        self.assertEqual(preflight['obj_source_bytes'], len(payload))
        self.assertEqual(preflight['generated_binary_bytes'], 4 * (5 * (3 + 2 + 3) + 6))
        generated_json = preflight['generated_json_bytes']
        self.assertGreater(generated_json, len(payload))
        self.assertEqual(preflight['encoded_bytes'], 28 + generated_json + (-generated_json % 4)
                         + preflight['generated_binary_bytes'])
        reference = self.import_source(source, unit_scale=2, fixture=True)
        source.unlink()
        reopened = AssetLibrary(self.library_path)
        manifest = reopened.resolve(reference)
        self.assertEqual(manifest['compatibility']['formats'], ['glb', 'obj'])
        self.assertEqual(manifest['provenance']['sources'][0]['format'], 'obj')
        self.assertEqual(manifest['provenance']['source_records'][0]['original_filename'], 'authored.OBJ')
        self.assertEqual(reopened.read_file(reference, 'source/model.obj'), payload)
        self.assertNotIn('source-khronos.json', manifest['publication']['inventory'])
        report = resolve_import(reopened, reference)
        self.assertEqual(report['source_validation'], 'native-geometry')
        self.assertEqual(report['preflight'], preflight)
        self.assertEqual(report['source_sha256'], hashlib.sha256(payload).hexdigest())
        output = reopened.read_file(reference, 'normalized.glb')
        validation = json.loads(reopened.read_file(reference, 'normalized-khronos.json'))
        self.assertEqual(validation['validator'], '2.0.0-dev.3.10')
        self.assertTrue(validation['ok'])
        self.assertEqual(validation['issues']['numErrors'], 0)
        self.assertEqual(validation['asset_sha256'], hashlib.sha256(output).hexdigest())
        normalized = self.root / 'obj.glb'
        normalized.write_bytes(output)
        document = read_gltf(normalized)
        mesh = document.json['meshes'][0]
        self.assertEqual(mesh['name'], "Baker's Panel")
        primitive = mesh['primitives'][0]
        self.assertEqual(document.accessor(primitive['indices']).ravel().tolist(), [0, 1, 2, 3, 2, 4])
        self.assertEqual(set(primitive['attributes']), {'POSITION', 'TEXCOORD_0', 'NORMAL'})
        accessors = {name: document.accessor(index).tolist()
                     for name, index in primitive['attributes'].items()}
        self.assertEqual(accessors['POSITION'], [[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 0, 0], [0, 1, 0]])
        self.assertEqual(accessors['TEXCOORD_0'], [[0, 1], [1, 1], [1, 0], [0.25, 0.5], [0, 0]])
        self.assertEqual(accessors['NORMAL'], [[0, 0, 1]] * 5)
        model = load_character_model(normalized)
        self.assertEqual(model.geometry.meshes[0].positions.max(axis=0).tolist(), [4, 2, 0])
        self.assertEqual(model.geometry.triangle_count, 2)
        self.assertFalse(model.clips)

    def test_static_obj_keeps_objects_distinct_when_they_share_a_group(self):
        source = self.root / 'objects.obj'
        source.write_bytes(b'o Top\ng panel visible\n'
                           b'v 0 0 5\nv 1 0 5\nv 0 1 5\nf 1 2 3\n'
                           b'o Bottom\ng panel visible\n'
                           b'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 4 5 6\n'
                           b'o Top\ng panel visible\nf 4 5 6\n')
        reference = self.import_source(source)
        normalized = self.root / 'objects.glb'
        normalized.write_bytes(self.library.read_file(reference, 'normalized.glb'))
        document = read_gltf(normalized)
        self.assertEqual(self.library.read_file(reference, 'source/model.obj'), source.read_bytes())
        self.assertEqual(len(document.json['nodes']), 3)
        meshes = document.json['meshes']
        self.assertEqual([mesh['name'] for mesh in meshes], ['Top', 'Bottom', 'Top'])
        self.assertEqual([mesh['extras']['hatchObj'] for mesh in meshes], [
            dict(object='Top', object_index=1, groups=['panel', 'visible']),
            dict(object='Bottom', object_index=2, groups=['panel', 'visible']),
            dict(object='Top', object_index=3, groups=['panel', 'visible']),
        ])
        for mesh, height in zip(meshes, (5., 0., 0.), strict=True):
            primitive, = mesh['primitives']
            positions = document.accessor(primitive['attributes']['POSITION'])
            self.assertEqual(positions[:, 2].tolist(), [height, height, height])
            self.assertEqual(document.accessor(primitive['indices']).ravel().tolist(), [0, 1, 2])

    def test_static_obj_preserves_internal_whitespace_in_object_labels(self):
        source = self.root / 'labels.obj'
        source.write_bytes(b'v 0 0 0\nv 1 0 0\nv 0 1 0\ng panel  visible\n'
                           b'  o\t Panel  A  # comment\nf 1 2 3\n'
                           b'o Panel A\nf 1 2 3\n'
                           b'o Panel\tA\nf 1 2 3\n')
        reference = self.import_source(source)
        normalized = self.root / 'labels.glb'
        normalized.write_bytes(self.library.read_file(reference, 'normalized.glb'))
        meshes = read_gltf(normalized).json['meshes']
        labels = ['Panel  A', 'Panel A', 'Panel\tA']
        self.assertEqual([mesh['name'] for mesh in meshes], labels)
        self.assertEqual([mesh['extras']['hatchObj'] for mesh in meshes], [
            dict(object=label, object_index=index, groups=['panel', 'visible'])
            for index, label in enumerate(labels, start=1)
        ])

    def test_static_obj_keeps_unnamed_declarations_distinct(self):
        source = self.root / 'unnamed.obj'
        source.write_bytes(b'v 0 0 0\nv 1 0 0\nv 0 1 0\ng panel\nf 1 2 3\n'
                           b'o\nf 1 2 3\no\nf 1 2 3\n')
        reference = self.import_source(source)
        normalized = self.root / 'unnamed.glb'
        normalized.write_bytes(self.library.read_file(reference, 'normalized.glb'))
        document = read_gltf(normalized)
        self.assertEqual(len(document.json['nodes']), 3)
        self.assertEqual([mesh['extras']['hatchObj'] for mesh in document.json['meshes']], [
            dict(groups=['panel']),
            dict(object='', object_index=1, groups=['panel']),
            dict(object='', object_index=2, groups=['panel']),
        ])

    def test_static_obj_quad_omits_unsupplied_attributes(self):
        source = self.root / 'quad.obj'
        source.write_bytes(b'v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n')
        reference = self.import_source(source)
        normalized = self.root / 'quad.glb'
        normalized.write_bytes(self.library.read_file(reference, 'normalized.glb'))
        document = read_gltf(normalized)
        primitive = document.json['meshes'][0]['primitives'][0]
        self.assertEqual(set(primitive['attributes']), {'POSITION'})
        self.assertNotIn('materials', document.json)
        self.assertNotIn('material', primitive)
        self.assertEqual(document.accessor(primitive['attributes']['POSITION']).shape, (4, 3))
        self.assertEqual(document.accessor(primitive['indices']).size, 6)

    def test_static_obj_rejects_thin_crossing_before_publication(self):
        source = self.root / 'thin.obj'
        source.write_bytes(b'v 0 0 0\nv 8388608 1 0\nv 0 1 0\nv 4194304 0 0\nf 1 2 3 4\n')

        def stored_files():
            return {p.relative_to(self.library_path): p.read_bytes()
                    for p in self.library_path.rglob('*') if p.is_file()}

        before = stored_files()
        for operation in (self.pipeline.probe, self.import_source):
            with self.subTest(operation=operation.__name__):
                with self.assertRaises(RigError) as error:
                    operation(source)
                self.assertEqual(error.exception.report['code'], 'RIG_OBJ_POLYGON')
                self.assertEqual(stored_files(), before)

    def test_static_obj_accepts_thin_rectangle(self):
        source = self.root / 'rectangle.obj'
        source.write_bytes(b'v 0 0 0\nv 8388608 0 0\nv 8388608 1 0\nv 0 1 0\nf 1 2 3 4\n')
        self.assertEqual(self.pipeline.probe(source)['preflight']['triangles'], 2)
        reference = self.import_source(source)
        self.assertEqual(self.library.read_file(reference, 'source/model.obj'), source.read_bytes())

    def test_static_obj_small_quad_matches_explicit_triangles(self):
        vertices = b'v 0 0 0\nv 1e-7 0 0\nv 1e-7 1e-7 0\nv 0 1e-7 0\n'
        triangles = self.root / 'small-triangles.obj'
        triangles.write_bytes(vertices + b'f 1 2 3\nf 1 3 4\n')
        quad = self.root / 'small-quad.obj'
        quad.write_bytes(vertices + b'f 1 2 3 4\n')
        for source in (triangles, quad):
            with self.subTest(probe=source.name):
                probe = self.pipeline.probe(source)
                self.assertTrue(probe['geometry_validated'])
                self.assertEqual(probe['preflight']['triangles'], 2)
        for version, source in enumerate((triangles, quad), 1):
            with self.subTest(imported=source.name):
                reference = self.import_source(source, version=f'{version}.0.0', unit_scale=1000)
                normalized = source.with_suffix('.glb')
                normalized.write_bytes(self.library.read_file(reference, 'normalized.glb'))
                mesh, = load_character_model(normalized).geometry.meshes
                self.assertEqual(mesh.positions.min(axis=0).tolist(), [0, 0, 0])
                np.testing.assert_allclose(mesh.positions.max(axis=0), [1e-4, 1e-4, 0])
                corners = mesh.positions[mesh.triangles]
                edges = corners[:, 1:] - corners[:, :1]
                signed_areas = np.cross(edges[:, 0], edges[:, 1])[:, 2] / 2
                np.testing.assert_allclose(signed_areas, [5e-9, 5e-9], atol=0)

    def test_static_obj_rejects_materials_and_over_budget_geometry_before_publication(self):
        source = self.root / 'mesh.obj'
        geometry = b'v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n'
        for statement in (b'mtllib palette.mtl\n', b'usemtl default\n'):
            with self.subTest(statement=statement):
                source.write_bytes(geometry + statement)
                for operation in (self.pipeline.probe, self.import_source):
                    with self.assertRaises(RigError) as error:
                        operation(source)
                    self.assertEqual(error.exception.report['code'], 'RIG_OBJ_MATERIAL')
        source.write_bytes(geometry)
        self.pipeline = ImportPipeline(self.library, limits={'triangles': 1})
        with self.assertRaises(RigError) as error:
            self.import_source(source)
        self.assertEqual(error.exception.report['code'], 'RIG_LIMIT_TRIANGLES')
        self.assertEqual(self.library.list_references(), [])

    def test_static_obj_admits_generated_graph_before_builder_allocation(self):
        source = self.root / 'groups.obj'
        groups = ''.join(f'g panel-{index}\nf 1 2 3\n' for index in range(140))
        source.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\n' + groups, encoding='utf-8')
        self.pipeline = ImportPipeline(self.library, limits={'memory_bytes': 2 * 1024**2})
        with patch('asset_library_import.build_static_gltf') as build:
            with self.assertRaises(RigError) as error:
                self.import_source(source)
        self.assertEqual(error.exception.report['code'], 'RIG_LIMIT_MEMORY')
        self.assertGreater(error.exception.report['observed'], error.exception.report['expected'])
        build.assert_not_called()
        self.assertEqual(self.library.list_references(), [])

    def test_static_obj_rejects_quoted_directives(self):
        source = self.root / 'quoted.obj'
        source.write_bytes(STATIC_OBJ.replace(b'f ', b'"f" '))
        with self.assertRaises(RigError) as error:
            self.pipeline.probe(source)
        self.assertEqual(error.exception.report['code'], 'RIG_OBJ_RECORD')

    def test_static_obj_rejects_triangles_collapsed_by_glb_position_precision(self):
        source = self.root / 'precision.obj'
        cases = [
            b'v 16777216 0 0\nv 16777217 0 0\nv 16777216 1 0\n',
            b'v 16777216 0 0\nv 16777217 1 0\nv 16777216 2 0\n',
            b'v 0 0 0\nv 1e-200 0 0\nv 0 1e-200 0\n',
        ]
        with patch('asset_library_import.build_static_gltf') as build:
            for vertices in cases:
                with self.subTest(vertices=vertices):
                    source.write_bytes(vertices + b'f 1 2 3\n')
                    for operation in (self.pipeline.probe, self.import_source):
                        with self.assertRaises(RigError) as error:
                            operation(source)
                        self.assertEqual(error.exception.report['code'], 'RIG_OBJ_PRECISION')
            build.assert_not_called()
        self.assertEqual(self.library.list_references(), [])

    def test_static_obj_keeps_preexisting_degeneracy(self):
        source = self.root / 'collinear.obj'
        source.write_bytes(b'v 16777216 0 0\nv 16777217 0 0\nv 16777218 0 0\nf 1 2 3\n')
        self.assertTrue(self.pipeline.probe(source)['geometry_validated'])
        reference = self.import_source(source)
        self.assertEqual(resolve_import(self.library, reference)['native_observation']['triangles'], 1)

    def test_static_obj_rejects_face_created_from_collinear_source(self):
        source = self.root / 'expanded-line.obj'
        # The source steps are both (1, 1, 0). The middle x coordinate
        # rounds down in a float32 accessor, turning the line into a face.
        source.write_bytes(b'v 16777216 0 0\nv 16777217 1 0\nv 16777218 2 0\nf 1 2 3\n')
        before = {p.relative_to(self.library_path): p.read_bytes()
                  for p in self.library_path.rglob('*') if p.is_file()}
        for operation in (self.pipeline.probe, self.import_source):
            with self.subTest(operation=operation.__name__):
                with self.assertRaises(RigError) as error:
                    operation(source)
                self.assertEqual(error.exception.report['code'], 'RIG_OBJ_PRECISION')
                after = {p.relative_to(self.library_path): p.read_bytes()
                         for p in self.library_path.rglob('*') if p.is_file()}
                self.assertEqual(after, before)

    def test_static_obj_rejects_winding_loss_before_publication(self):
        source = self.root / 'winding.obj'

        def stored_files():
            return {p.relative_to(self.library_path): p.read_bytes()
                    for p in self.library_path.rglob('*') if p.is_file()}

        before = stored_files()
        # The planar face goes from +1 to -2 in XY. The two tilted faces
        # have respectively zero and slightly negative exact normal dots.
        for third in ('3 0', '2.5 1', '2.5000000000000004 1'):
            source.write_text(f'v 16777216 0 0\nv 16777217 1 0\nv 16777218 {third}\nf 1 2 3\n')
            for operation in (self.pipeline.probe, self.import_source):
                with self.subTest(third=third, operation=operation.__name__):
                    with self.assertRaises(RigError) as error:
                        operation(source)
                    self.assertEqual(error.exception.report['code'], 'RIG_OBJ_PRECISION')
                    self.assertEqual(stored_files(), before)

    def test_static_obj_preserves_acute_winding_near_right_angle(self):
        source = self.root / 'tilted.obj'
        # Moving one binary64 step below 2.5 makes the 3D normal dot
        # positive, even though the XY projection still reverses.
        source.write_text('v 16777216 0 0\nv 16777217 1 0\nv 16777218 2.4999999999999996 1\nf 1 2 3\n')
        self.assertTrue(self.pipeline.probe(source)['geometry_validated'])
        reference = self.import_source(source)
        normalized = self.root / 'tilted.glb'
        normalized.write_bytes(self.library.read_file(reference, 'normalized.glb'))
        document = read_gltf(normalized)
        primitive = document.json['meshes'][0]['primitives'][0]
        points = document.accessor(primitive['attributes']['POSITION'])
        self.assertEqual(points[document.accessor(primitive['indices']).ravel()].tolist(),
                         [[16777216, 0, 0], [16777216, 1, 0], [16777218, 2.5, 1]])

    def test_static_obj_normalizes_finite_large_normals(self):
        source = self.root / 'large-normal.obj'
        source.write_bytes(STATIC_OBJ.replace(b'vn 0 0 1', b'vn 0 0 1e300'))
        self.assertTrue(self.pipeline.probe(source)['geometry_validated'])
        reference = self.import_source(source)
        normalized = self.root / 'normal.glb'
        normalized.write_bytes(self.library.read_file(reference, 'normalized.glb'))
        document = read_gltf(normalized)
        attributes = document.json['meshes'][0]['primitives'][0]['attributes']
        self.assertEqual(document.accessor(attributes['NORMAL']).tolist(), [[0, 0, 1]] * 5)

    def test_static_obj_checks_caller_deadline_after_triangulation(self):
        from rig_obj import triangulate_polygon

        source = self.root / 'timed.obj'
        source.write_bytes(b'v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n')
        self.pipeline = ImportPipeline(self.library, limits={'timeout_seconds': 1})
        clock = 10

        def advance_on_triangulation(points):
            nonlocal clock
            clock = 11
            return triangulate_polygon(points)

        with patch('rig_obj.monotonic', side_effect=lambda: clock), patch(
                'rig_obj.triangulate_polygon', side_effect=advance_on_triangulation) as triangulate:
            with self.assertRaises(RigError) as error:
                self.pipeline.probe(source)
        triangulate.assert_called_once()
        self.assertEqual(error.exception.report['code'], 'RIG_OBJ_TIMEOUT')

    def test_real_animated_glb_keeps_skin_morph_material_and_animation_records(self):
        path = ROOT / 'examples/rig-3d/humanoid/exports/character.glb'
        reference = self.import_source(path, unit_scale=2.0)
        original = read_gltf(path).json
        normalized = self.root / 'normalized.glb'
        normalized.write_bytes(self.library.read_file(reference, 'normalized.glb'))
        output = read_gltf(normalized).json
        for category in ('skins', 'animations', 'materials', 'textures', 'meshes'):
            self.assertEqual(original.get(category), output.get(category))
        self.assertTrue(original['skins'])
        self.assertTrue(original['animations'])
        self.assertTrue(any('targets' in primitive for mesh in original['meshes']
                            for primitive in mesh['primitives']))
        report = resolve_import(self.library, reference)
        self.assertGreater(report['native_observation']['morph_targets'], 0)
        self.assertTrue(report['native_observation']['clips'])

    def test_missing_resource_and_invalid_units_leave_library_empty(self):
        path = self.external_source()
        (self.root / 'resources/paint.png').unlink()
        with self.assertRaises(RigError) as error:
            self.import_source(path)
        self.assertEqual(error.exception.report['code'], 'LIBRARY_SOURCE')
        with self.assertRaises(RigError) as error:
            self.import_source(path, unit_scale=10**400)
        self.assertEqual(error.exception.report['code'], 'ASSET_IMPORT_SCALE')
        self.assertEqual(self.library.list_references(), [])

    def test_unavailable_independent_validator_leaves_library_empty(self):
        path = self.external_source()
        with patch.dict(os.environ, HATCH_GLTF_VALIDATOR_ROOT=str(self.root / 'missing')):
            with self.assertRaises(RigError) as error:
                self.import_source(path)
        self.assertEqual(error.exception.report['code'], 'RIG_VALIDATOR_MISSING')
        self.assertEqual(self.library.list_references(), [])

    def test_required_unavailable_extension_and_malformed_record_are_typed(self):
        path = self.external_source()
        value = json.loads(path.read_bytes())
        value['extensionsUsed'] = value['extensionsRequired'] = ['EXT_meshopt_compression']
        path.write_text(json.dumps(value), encoding='utf-8')
        with self.assertRaises(RigError) as error:
            self.pipeline.probe(path)
        self.assertEqual(error.exception.report['code'], 'RIG_GLTF_EXTENSION')
        del value['extensionsUsed'], value['extensionsRequired']
        value['asset'] = []
        path.write_text(json.dumps(value), encoding='utf-8')
        with self.assertRaises(RigError) as error:
            self.pipeline.probe(path)
        self.assertEqual(error.exception.report['code'], 'ASSET_IMPORT_FORMAT')
        self.assertEqual(self.library.list_references(), [])

    def test_cancel_and_retry_fixture_with_non_object_extras(self):
        source = self.external_source()
        document = json.loads(source.read_bytes())
        document['asset']['extras'] = ['original notes']
        source.write_text(json.dumps(document), encoding='utf-8')
        cancelled = Event()
        self.pipeline = ImportPipeline(self.library, cancelled=cancelled.is_set)
        register = self.library.register

        def cancel_on_registration(*args, **kwargs):
            cancelled.set()
            return register(*args, **kwargs)

        with patch.object(self.library, 'register', cancel_on_registration):
            with self.assertRaises(RigError) as error:
                self.import_source(source, fixture=True)
        self.assertEqual(error.exception.report['code'], 'LIBRARY_IMPORT_CANCELLED')
        self.assertEqual(AssetLibrary(self.library_path).list_references(), [])

        cancelled.clear()
        reference = self.import_source(source, fixture=True)
        self.assertTrue(resolve_import(self.library, reference)['fixture'])
        self.assertEqual(self.library.read_file(reference, 'source/model.gltf'), source.read_bytes())

    def test_any_json_in_asset_extras_imports_and_can_still_be_marked(self):
        path = self.external_source()
        value = json.loads(path.read_bytes())
        cases = [(extras, {}) for extras in ('made by hand', ['notes'], None, 7)]
        cases += [({'author': 'A', 'hatchSource': record}, {'author': 'A'}) for record in ('text', ['notes'], None)]
        cases.append(({'hatchSource': {'tool': 'T'}, 'hatchRig': None}, {'hatchRig': None}))
        # A record that says it is no fixture must not win over the caller's word.
        cases.append(({'hatchSource': {'tool': 'T', 'fixture': False}}, {}))
        for index, (extras, kept) in enumerate(cases):
            value['asset']['extras'] = extras
            path.write_text(json.dumps(value), encoding='utf-8')
            for fixture in (False, True):
                with self.subTest(extras=extras, fixture=fixture):
                    reference = self.pipeline.import_asset(
                        path, identity=IDENTITY, version=f'1.{index}.{int(fixture)}', metadata=METADATA,
                        license_file=self.license, fixture=fixture)
                    self.assertIs(self.library.resolve(reference)['provenance']['fixture'], fixture)
                    self.assertIs(resolve_import(self.library, reference)['fixture'], fixture)
                    self.assertEqual(self.library.read_file(reference, 'source/model.gltf'), path.read_bytes())
                    normalized = self.root / 'normalized.glb'
                    normalized.write_bytes(self.library.read_file(reference, 'normalized.glb'))
                    self.assertIs(load_character_model(normalized).report['fixture'], fixture)
                    record = extras.get('hatchSource') if isinstance(extras, dict) else None
                    marked = {**kept, 'hatchSource': {**(record if isinstance(record, dict) else {}), 'fixture': True}}
                    self.assertEqual(read_gltf(normalized).json['asset']['extras'], marked if fixture else extras)

    def test_a_marked_file_stays_a_fixture_beside_other_extras(self):
        path = self.external_source()
        value = json.loads(path.read_bytes())
        for index, extras in enumerate(({'hatchSource': {'fixture': True}, 'hatchRig': None},
                                        {'hatchSource': 'text', 'hatchRig': {'fixture': True}})):
            with self.subTest(extras=extras):
                value['asset']['extras'] = extras
                path.write_text(json.dumps(value), encoding='utf-8')
                reference = self.pipeline.import_asset(path, identity=IDENTITY, version=f'1.0.{index}',
                                                       metadata=METADATA, license_file=self.license)
                self.assertTrue(self.library.resolve(reference)['provenance']['fixture'])

    def test_unit_conversion_accepts_any_json_in_node_extras(self):
        path = self.external_source()
        value = json.loads(path.read_bytes())
        for index, extras in enumerate(('made by hand', ['notes'], None, {'hatchBone': None},
                                        {'hatchBone': {'tail': [0, 1, 0]}})):
            with self.subTest(extras=extras):
                value['nodes'][0]['extras'] = extras
                path.write_text(json.dumps(value), encoding='utf-8')
                reference = self.pipeline.import_asset(path, identity=IDENTITY, version=f'1.0.{index}',
                                                       metadata=METADATA, license_file=self.license, unit_scale=2.0)
                normalized = self.root / 'normalized.glb'
                normalized.write_bytes(self.library.read_file(reference, 'normalized.glb'))
                scaled = {'hatchBone': {'tail': [0, 2, 0]}} if index == 4 else extras
                self.assertEqual(read_gltf(normalized).json['nodes'][0]['extras'], scaled)

    def test_projected_output_and_combined_memory_fail_before_writing_or_validation(self):
        source = self.external_source()
        closure_bytes = sum(entry['bytes'] for entry in self.pipeline.probe(source)['files'])
        cases = (
            (dict(source_bytes=source.stat().st_size), 'ASSET_IMPORT_LIMIT'),
            (dict(dependency_bytes=closure_bytes), 'ASSET_IMPORT_LIMIT'),
            (dict(memory_bytes=2 * 1024**2 + 100_000), 'RIG_LIMIT_MEMORY'),
        )
        for limits, code in cases:
            with self.subTest(limits=limits):
                self.pipeline = ImportPipeline(self.library, limits=limits)
                with patch('asset_library_import._write_glb') as write, \
                     patch('asset_library_import.validate_gltf') as validator:
                    with self.assertRaises(RigError) as error:
                        self.import_source(source, unit_scale=2.0, fixture=True)
                self.assertEqual(error.exception.report['code'], code)
                write.assert_not_called()
                validator.assert_not_called()
        self.assertEqual(self.library.list_references(), [])

    def test_postcommit_cleanup_does_not_fail_import_after_canonical_registration(self):
        source = self.external_source()
        cleanup = tempfile.TemporaryDirectory.cleanup

        def cleanup_error(directory):
            cleanup(directory)
            raise OSError('synthetic temporary cleanup failure')

        with patch.object(tempfile.TemporaryDirectory, 'cleanup', autospec=True, side_effect=cleanup_error):
            with patch.object(self.library, 'resolve', side_effect=OSError('synthetic resolution failure')) as resolve:
                reference = self.import_source(source)
                resolve.assert_not_called()
        reopened = AssetLibrary(self.library_path)
        self.assertEqual(reopened.list_references(), [reference])
        self.assertTrue(reopened.read_file(reference, 'normalized.glb').startswith(b'glTF'))

    def test_source_license_and_validator_failures_do_not_disclose_private_paths(self):
        source = self.external_source()
        marker = 'private-path-marker'
        missing_path = self.root / marker / 'missing.gltf'
        try:
            self.pipeline.probe(missing_path)
        except RigError as error:
            self.assertEqual(error.report['code'], 'LIBRARY_SOURCE')
            self.assertNotIn(marker, traceback.format_exc())
            self.assertNotIn(str(self.root), json.dumps(error.report))
        else:
            self.fail('Missing private source must fail')

        license = self.license
        self.license = self.root / marker / 'license.txt'
        with self.assertRaises(RigError) as error:
            self.import_source(source)
        self.assertEqual(error.exception.report['code'], 'LIBRARY_SOURCE')
        self.assertEqual(error.exception.report['asset'], 'license evidence')
        self.assertNotIn(marker, json.dumps(error.exception.report))
        self.license = license

        synthetic = RigError('RIG_VALIDATOR_MISSING', f'Cannot open {missing_path}',
                             asset=str(missing_path), observed=f'Module stack: {missing_path}')
        with patch('asset_library_import.validate_gltf', side_effect=synthetic):
            with self.assertRaises(RigError) as error:
                self.import_source(source)
        self.assertEqual(error.exception.report['code'], 'RIG_VALIDATOR_MISSING')
        self.assertNotIn(marker, json.dumps(error.exception.report))
        self.assertTrue(error.exception.__suppress_context__)
        self.assertEqual(self.library.list_references(), [])

    @unittest.skipUnless(
        os.environ.get('HATCH_BLENDER') and hasattr(os, 'wait4') and Path('/usr/bin/prlimit').is_file(),
        'Requires pinned Blender 4.5.3 on Linux with prlimit',
    )
    def test_blender_fixture_retains_original_and_two_verified_derivatives(self):
        with patch('asset_import_blender.os.killpg', wraps=os.killpg) as signal_group:
            reference = self.pipeline.import_blender_fixture(
                identity=IDENTITY, version='1.0.0', metadata=METADATA, license_file=self.license)
        signal_group.assert_not_called()
        reopened = AssetLibrary(self.library_path)
        manifest = reopened.resolve(reference)
        provenance = manifest['provenance']
        report = resolve_import(reopened, reference)
        original = provenance['sources'][0]
        blender, normalization = provenance['conversions']
        self.assertTrue(provenance['fixture'])
        self.assertEqual(original['path'], 'source/fixture.blend')
        self.assertEqual(original['role'], 'source')
        self.assertEqual(original['format'], 'binary')
        self.assertEqual(blender['inputs'], [original])
        self.assertEqual(normalization['inputs'], blender['outputs'])
        self.assertEqual(report['blender']['inspection']['build'], '67807e1800cc')
        self.assertEqual(report['blender']['inspection']['external_dependencies'], 0)
        for stage in ('create', 'reopen'):
            process = report['blender'][stage]
            self.assertEqual(process['peak_rss_source'], 'linux-wait4')
            self.assertGreater(process['peak_rss_bytes'], 0)
            self.assertLessEqual(process['peak_rss_bytes'], process['resident_budget_bytes'])
            self.assertEqual(process['status'], 'completed')
            self.assertEqual(process['exit_code'], 0)
            self.assertEqual(process['argv'][-4:], ['--python', '<worker>', '--', stage])
            self.assertIn('<blender>', process['argv'])
            self.assertEqual(process['cwd'], '<workspace>')
        self.assertNotIn(b'asset-gltf-import-', reopened.read_file(reference, original['path']))
        self.assertEqual(report['native_observation']['triangles'], 1)
        self.assertEqual(report['native_observation']['vertices'], 3)
        for record, digest, magic in (
            (original, report['blender']['source_sha256'], b'BLENDER'),
            (blender['outputs'][0], report['blender']['derivative_sha256'], b'glTF'),
            (normalization['outputs'][0], report['normalized_sha256'], b'glTF'),
        ):
            payload = reopened.read_file(reference, record['path'])
            self.assertTrue(payload.startswith(magic))
            self.assertEqual(hashlib.sha256(payload).hexdigest(), record['sha256'])
            self.assertEqual(record['sha256'], digest)
        for name in ('source-khronos.json', 'normalized-khronos.json'):
            validation = json.loads(reopened.read_file(reference, name))
            self.assertEqual(validation['validator'], '2.0.0-dev.3.10')
            self.assertTrue(validation['ok'])

    def test_regular_import_rejects_blender_paths_without_worker(self):
        with patch('asset_import_blender.create_fixture') as worker:
            with self.assertRaises(RigError) as error:
                self.import_source(self.root / 'unknown.blend', fixture=True)
            self.assertEqual(error.exception.report['code'], 'SCENE3D_IMPORT_FORMAT')
            worker.assert_not_called()
        self.assertEqual(self.library.list_references(), [])

    @unittest.skipUnless(
        os.environ.get('HATCH_BLENDER') and hasattr(os, 'wait4') and Path('/usr/bin/prlimit').is_file(),
        'Requires pinned Blender 4.5.3 on Linux with prlimit and wait4',
    )
    def test_blender_final_peak_rss_is_admitted_before_publication(self):
        system_wait4 = os.wait4
        budget = self.pipeline.limits['memory_bytes']

        def excessive_peak(pid, flags):
            child, status, usage = system_wait4(pid, flags)
            if child == pid:
                usage = SimpleNamespace(ru_maxrss=budget // 1024 + 1)
            return child, status, usage

        with patch('asset_import_blender.os.wait4', side_effect=excessive_peak):
            with self.assertRaises(RigError) as error:
                self.pipeline.import_blender_fixture(
                    identity=IDENTITY, version='1.0.0', metadata=METADATA, license_file=self.license)
        self.assertEqual(error.exception.report['code'], 'RIG_LIMIT_MEMORY')
        self.assertEqual(error.exception.report['observed'], budget + 1024)
        self.assertEqual(self.library.list_references(), [])

    @unittest.skipUnless(
        os.environ.get('HATCH_BLENDER') and hasattr(os, 'wait4') and Path('/usr/bin/prlimit').is_file(),
        'Requires pinned Blender 4.5.3 on Linux with prlimit and wait4',
    )
    def test_blender_already_reaped_child_is_never_signaled(self):
        system_wait4 = os.wait4

        def child_reaped_elsewhere(pid, flags):
            result = system_wait4(pid, flags)
            if result[0] == pid:
                raise ChildProcessError('Child already reaped')
            return result

        with (patch('asset_import_blender.os.wait4', side_effect=child_reaped_elsewhere),
              patch('asset_import_blender.os.killpg', wraps=os.killpg) as signal_group):
            with self.assertRaises(RigError) as error:
                self.pipeline.import_blender_fixture(
                    identity=IDENTITY, version='1.0.0', metadata=METADATA, license_file=self.license)
        self.assertEqual(error.exception.report['code'], 'ASSET_BLENDER_RSS')
        signal_group.assert_not_called()
        self.assertEqual(self.library.list_references(), [])
