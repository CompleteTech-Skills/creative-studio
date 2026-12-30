"""The test fixture mark follows a mesh through every step, and never reaches real work."""
from contextlib import redirect_stdout
from copy import deepcopy
import errno
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import model3d_mesh
from atomic_publish import _rename_no_replace
from model3d_coordinates import conversion_matrix, transform_geometry
from model3d_interchange import export_mesh
from model3d_mesh_asset import build_asset
from model3d_mesh_import import import_canonical, import_mesh
from model3d_primitives import primitive
from model3d_topology import clean_mesh, shade_mesh, subdivide_mesh
from rig_corrections import apply_rig_corrections
from rig_errors import RigError, atomic_json, job_lock, object_hash, read_json, sha256, timestamp
from rig_gltf import export_geometry, export_gltf
from rig_import import load_character_model
from rig_jobs import create_run, save_rig
from rig_models import Geometry, load_geometry, load_rig, rig_signature, save_geometry
from rig_obj import FIXTURE_COMMENT, import_obj
from rig_package import package_rig
from rig_retarget import retarget_animation
from test_model3d_mesh_asset import provenance, record, source

FORMATS = ('glb', 'gltf', 'obj')
TRIANGLE = 'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n'


def run_files(root):
    return {p.relative_to(root).as_posix(): sha256(p) for p in root.rglob('*') if p.is_file()}


def marked(path):
    model = load_character_model(path)
    # The report and the meshes must agree, because exports read the meshes.
    assert model.report['fixture'] is model.geometry.fixture
    return model.report['fixture']


def combine(*geometries):
    """Join geometries that use only material slots, as a caller would."""
    meshes, materials = [], []
    for geometry in geometries:
        for mesh in deepcopy(geometry.meshes):
            mesh.material += len(materials)
            meshes.append(mesh)
        materials += [{**material, 'name': f'{material["name"]}-{len(materials) + i}'}
                      for i, material in enumerate(geometry.materials)]
    return Geometry(meshes, materials)


class FixtureProvenanceRegression(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def source(self, name, *, fixture, kind='box'):
        path = self.root / name
        geometry = primitive(kind, name=kind).geometry()
        export_geometry(geometry, path, provenance={'fixture': True, 'origin': 'kept'} if fixture else None)
        return path

    def library(self):
        from asset_library import AssetLibrary
        folder = Path(__file__).resolve().parents[1] / 'examples/asset-library-foundation'
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        library = AssetLibrary(self.root / 'library', create=True)
        return library, manifest, library.register(manifest, {f['path']: folder / f['path'] for f in manifest['files']})

    def test_import_export_and_rig_keep_the_mark_in_every_format(self):
        original = self.source('original.glb', fixture=True)
        before = original.read_bytes()
        for first in FORMATS:
            with import_mesh(original) as captured:
                manifest = export_mesh(captured.model.geometry, self.root / first, format=first, source_snapshot=captured)
            self.assertTrue(any('fixture' in text for text in manifest['limitations']))
            path = self.root / first / f'model.{first}'
            self.assertTrue(marked(path))
            if first == 'obj':
                # Saved files hold these bytes, so the line can never change.
                self.assertIn(b'\n# hatchSource {"fixture":true}\n', path.read_bytes())
            self.assertEqual((self.root / first / 'source/original.glb').read_bytes(), before)
            rig = create_run(path, self.root / f'rig-{first}')
            self.assertIs(rig.manifest['source']['fixture'], True)
            self.assertEqual(rig.manifest['source']['origin'], 'procedural-fixture')
            for second in FORMATS:
                with self.subTest(first=first, second=second), import_mesh(path) as captured:
                    target = self.root / f'{first}-{second}'
                    export_mesh(captured.model.geometry, target, format=second, source_snapshot=captured)
                    self.assertTrue(marked(target / f'model.{second}'))

    def test_real_work_stays_unmarked_in_every_format(self):
        original = self.source('original.glb', fixture=False)
        for name in FORMATS:
            with self.subTest(format=name):
                with import_mesh(original) as captured:
                    manifest = export_mesh(captured.model.geometry, self.root / name, format=name, source_snapshot=captured)
                path = self.root / name / f'model.{name}'
                self.assertFalse(marked(path))
                self.assertNotIn(b'hatchSource', path.read_bytes())
                self.assertFalse(any('fixture' in text for text in manifest['limitations']))
                self.assertIs(create_run(path, self.root / f'rig-{name}').manifest['source']['fixture'], False)

    def test_native_geometry_preserves_each_mesh_and_exports_its_mark(self):
        real = load_character_model(self.source('native-real.glb', fixture=False, kind='torus')).geometry
        test = load_character_model(self.source('native-test.glb', fixture=True)).geometry
        for geometries, expected in (((real, test), [False, True]), ((test, real), [True, False])):
            with self.subTest(expected=expected):
                native = save_geometry(self.root, combine(*geometries))
                restored = load_geometry(self.root, native)
                self.assertEqual([mesh.fixture for mesh in restored.meshes], expected)
                for extension in FORMATS:
                    folder = self.root / f'native-{expected[0]}-{extension}'
                    export_mesh(restored, folder, format=extension)
                    path = folder / f'model.{extension}'
                    self.assertTrue(marked(path))
                restored.meshes = [mesh for mesh in restored.meshes if not mesh.fixture]
                path = self.root / f'native-real-{expected[0]}.glb'
                export_geometry(restored, path)
                self.assertFalse(marked(path))

    def test_unmarked_native_bundle_omits_mark_and_loads_as_legacy(self):
        geometry = load_character_model(self.source('legacy.glb', fixture=False)).geometry
        native = save_geometry(self.root, geometry)
        with zipfile.ZipFile(self.root / native['data']['path']) as archive:
            metadata = json.loads(archive.read('metadata.json'))
        self.assertTrue(all('fixture' not in mesh for mesh in metadata['meshes']))
        restored = load_geometry(self.root, native)
        self.assertFalse(restored.fixture)
        self.assertEqual(save_geometry(self.root, restored), native)

    def test_editing_the_import_record_neither_removes_nor_adds_the_mark(self):
        plain, fixture = self.source('plain.glb', fixture=False), self.source('fixture.glb', fixture=True)
        for path, expected in ((plain, False), (fixture, True)):
            with import_mesh(path) as captured:
                captured.model.report['fixture'] = not expected
                captured.provenance['fixture'] = not expected
                export_mesh(captured.model.geometry, self.root / path.stem, source_snapshot=captured)
            self.assertIs(marked(self.root / path.stem / 'model.glb'), expected)

    def test_a_fixture_record_does_not_mark_an_unrelated_import(self):
        _, manifest, ref = self.library()
        self.assertTrue(manifest['provenance']['fixture'])
        with import_mesh(self.source('plain.glb', fixture=False)) as captured:
            captured.provenance.update(manifest=manifest, canonical_ref=ref)
            export_mesh(captured.model.geometry, self.root / 'out', source_snapshot=captured)
        self.assertFalse(marked(self.root / 'out/model.glb'))

    def test_registered_fixture_without_a_mark_in_its_file(self):
        library, manifest, ref = self.library()
        with import_canonical(library, ref) as captured:
            self.assertNotIn(FIXTURE_COMMENT, (captured.root / captured.provenance['source_entry']).read_text(encoding='utf-8'))
            self.assertIs(captured.model.report['fixture'], True)
            for name in ('glb', 'gltf'):
                export_mesh(captured.model.geometry, self.root / name, format=name, source_snapshot=captured)
                self.assertTrue(marked(self.root / name / f'model.{name}'))
                for item in manifest['files']:
                    self.assertEqual((self.root / name / 'source' / item['path']).read_bytes(),
                                     library.read_file(ref, item['path']))
        from asset_library_contracts import seal
        manifest['version'] = '2.0.0'
        manifest['provenance'].update(fixture=False, method='import')
        folder = Path(__file__).resolve().parents[1] / 'examples/asset-library-foundation'
        real = library.register(seal(manifest), {f['path']: folder / f['path'] for f in manifest['files']})
        with import_canonical(library, real) as captured:
            self.assertFalse(captured.model.report['fixture'] or captured.model.geometry.fixture)

    def test_asset_document_refuses_to_call_a_marked_file_real(self):
        for name, media in (('model.glb', 'model/gltf-binary'), ('model.obj', 'model/obj')):
            with self.subTest(name=name):
                root = self.root / name.replace('.', '-')
                geometry = primitive('box').geometry()
                geometry.mark_fixture()
                export_mesh(geometry, root, format=name.split('.')[1])
                files = [record(root, name, media)]
                if name.endswith('.obj'):
                    files.append(record(root, 'materials.mtl', 'text/plain'))
                claim = {**provenance(), 'fixture': False, 'origin': 'imported'}
                item = {**source(files[0]), 'provenance': claim, 'evidence_class': 'observed'}
                with patch.object(Path, 'home', return_value=self.root), self.assertRaisesRegex(RigError, 'fixture'):
                    build_asset(root, files[0], asset_id='probe', version='1.0.0', category='prop',
                                sources=[item], provenance=claim, files=files)

    def test_demonstration_files_are_marked_like_its_report(self):
        from demonstrate_model3d_mesh import demonstrate
        report = demonstrate(self.root / 'demo')
        self.assertTrue(report['fixture'])
        models = sorted((self.root / 'demo').glob('*/model.*'))
        self.assertEqual(len(models), len(report['records']) + 1)
        for path in models:
            with self.subTest(path=path.parent.name):
                self.assertTrue(marked(path))

    def test_edits_and_copies_keep_the_mark(self):
        for fixture in (True, False):
            geometry = load_character_model(self.source(f'{fixture}.glb', fixture=fixture)).geometry
            mesh = geometry.meshes[0]
            matrix = conversion_matrix(source_basis='right-handed-z-up', unit_scale=.01)
            edited = [transform_geometry(geometry, matrix), deepcopy(geometry), *(
                Geometry([value], geometry.materials) for value in (
                    shade_mesh(mesh, mode='flat'), subdivide_mesh(mesh), clean_mesh(mesh)))]
            for i, value in enumerate(edited):
                with self.subTest(fixture=fixture, edit=i):
                    export_mesh(value, self.root / f'{fixture}-{i}')
                    self.assertIs(marked(self.root / f'{fixture}-{i}/model.glb'), fixture)

    def test_one_marked_mesh_marks_the_combined_file_but_not_the_real_mesh(self):
        real = load_character_model(self.source('real.glb', fixture=False, kind='torus')).geometry
        test = load_character_model(self.source('test.glb', fixture=True)).geometry
        for order, parts in (('real-first', (real, test)), ('test-first', (test, real))):
            both = combine(*parts)
            for name in FORMATS:
                with self.subTest(order=order, format=name):
                    export_mesh(both, self.root / f'{order}-{name}', format=name)
                    path = self.root / f'{order}-{name}/model.{name}'
                    self.assertTrue(marked(path))
                    # Every mesh, or taking the combined file apart would lose the mark.
                    self.assertEqual([mesh.fixture for mesh in load_character_model(path).geometry.meshes], [True, True])
            both.meshes = [mesh for mesh in both.meshes if not mesh.fixture]
            export_mesh(both, self.root / order)
            self.assertFalse(marked(self.root / order / 'model.glb'))
        self.assertFalse(real.fixture)

    def test_joined_obj_files_keep_the_mark(self):
        for name, lines, expected in (
                ('first', FIXTURE_COMMENT + '\n# another comment\n\n' + TRIANGLE, True),
                ('second', TRIANGLE + FIXTURE_COMMENT + '\n' + TRIANGLE, True),
                ('cr', (FIXTURE_COMMENT + '\n' + TRIANGLE).replace('\n', '\r'), True),
                ('windows', (FIXTURE_COMMENT + '\n' + TRIANGLE).replace('\n', '\r\n'), True),
                ('after-byte-order-mark', '\ufeff# exported\n' + FIXTURE_COMMENT + '\n' + TRIANGLE, True),
                ('first-after-byte-order-mark', '\ufeff' + FIXTURE_COMMENT + '\n' + TRIANGLE, True),
                ('plain', '# hatchSource\n# a fixture\n' + TRIANGLE, False),
                ('unicode-quote', '# example:\u2028' + FIXTURE_COMMENT + '\n' + TRIANGLE, False),
                ('quoted', '# not a fixture: ' + FIXTURE_COMMENT + '\n' + TRIANGLE, False),
                ('false', '# hatchSource {"fixture":false}\n' + TRIANGLE, False),
                ('name', TRIANGLE.replace('f ', 'o "' + FIXTURE_COMMENT + '"\nf '), False),
                ('behind-data', TRIANGLE.replace('v 0 0 0', 'v 0 0 0 ' + FIXTURE_COMMENT), False)):
            with self.subTest(name=name):
                path = self.root / f'{name}.obj'
                path.write_bytes(lines.encode())
                self.assertIs(marked(path), expected)

    def test_obj_marker_requires_an_exact_line_in_both_modes(self):
        path = self.root / 'triangle.obj'
        marker = '# hatchSource {"fixture":true}'
        for line in (marker, '\u00a0' + marker, ' ' + marker, marker + '\t', marker + '\u2028'):
            path.write_bytes(('\ufeff' + line + '\r\n' + TRIANGLE).encode())
            for geometry_only in (False, True):
                with self.subTest(line=line, geometry_only=geometry_only):
                    imported = import_obj(path, geometry_only=geometry_only)
                    self.assertIs(imported.report['fixture'], line == marker)
                    self.assertIs(imported.geometry.fixture, line == marker)

    def test_asset_library_obj_conversion_preserves_the_file_mark(self):
        from asset_library_import import ImportPipeline, _inspect_source
        pipeline = ImportPipeline(self.library()[0])
        for label, comment, expected in (
                ('marked', FIXTURE_COMMENT, True),
                ('quoted', '# example:\u2028' + FIXTURE_COMMENT, False)):
            with self.subTest(label=label):
                path = self.root / f'{label}.obj'
                text = "o Baker's  Panel\n" + TRIANGLE + comment + "\no Back\nf 3 2 1\n"
                path.write_bytes(text.replace('\n', '\r\n').encode())
                model = import_obj(path, geometry_only=True)
                self.assertIs(model.report['fixture'], expected)
                self.assertEqual([m.fixture for m in model.geometry.meshes], [expected, expected])
                snapshot = pipeline._snapshot(path, self.root / label)
                document, *_ = _inspect_source(snapshot, pipeline.limits)
                asset = document.json['asset']
                if expected:
                    self.assertIs(asset['extras']['hatchSource']['fixture'], True)
                else:
                    self.assertNotIn('hatchSource', asset.get('extras', {}))
                self.assertEqual(document.json['meshes'][0]['extras']['hatchObj']['object'],
                                 "Baker's  Panel")

    def test_direct_obj_import_preserves_every_mesh_on_glb_export(self):
        geometry = combine(primitive('box').geometry(), primitive('torus').geometry())
        geometry.mark_fixture()
        export_mesh(geometry, self.root / 'obj', format='obj')
        imported = import_obj(self.root / 'obj/model.obj')
        self.assertTrue(imported.report['fixture'])
        self.assertGreater(len(imported.geometry.meshes), 1)
        self.assertTrue(all(mesh.fixture for mesh in imported.geometry.meshes))
        export_geometry(imported.geometry, self.root / 'direct.glb')
        self.assertTrue(marked(self.root / 'direct.glb'))

    def test_gltf_fixture_metadata_requires_json_true(self):
        source = self.source('input.gltf', fixture=False)
        original = json.loads(source.read_text(encoding='utf-8'))
        for key in ('hatchSource', 'hatchRig'):
            for value in (True, False, 'false', 1, None, [], {}):
                with self.subTest(key=key, value=value):
                    document = deepcopy(original)
                    document['asset']['extras'] = {key: {'fixture': value}}
                    source.write_text(json.dumps(document), encoding='utf-8')
                    imported = load_character_model(source)
                    self.assertIs(imported.report['fixture'], value is True)
                    self.assertIs(imported.geometry.fixture, value is True)
                    output = self.root / 'metadata.glb'
                    export_geometry(imported.geometry, output)
                    self.assertIs(marked(output), value is True)
            for value in (None, 'invalid', [], 1):
                with self.subTest(key=key, container=value):
                    document = deepcopy(original)
                    document['asset']['extras'] = {key: value}
                    source.write_text(json.dumps(document), encoding='utf-8')
                    self.assertFalse(load_character_model(source).geometry.fixture)

    def test_a_mesh_name_cannot_mark_real_work(self):
        for i, separator in enumerate(('\u2028', '\u2029', '\x85')):
            geometry = primitive('box').geometry()
            geometry.meshes[0].name = 'a' + separator + FIXTURE_COMMENT + separator + 'b'
            try:
                export_mesh(geometry, self.root / str(i), format='obj')
            except (RigError, ValueError):
                self.assertFalse((self.root / str(i)).exists())
            else:
                self.assertFalse(marked(self.root / str(i) / 'model.obj'))

    def test_the_mark_must_be_a_boolean(self):
        for value in (1, 'false', None, np.True_):
            geometry = primitive('box').geometry()
            geometry.meshes[0].fixture = value
            with self.subTest(value=value), self.assertRaises(RigError) as caught:
                export_mesh(geometry, self.root / 'out')
            self.assertEqual(caught.exception.report['code'], 'RIG_FIXTURE')
            self.assertFalse((self.root / 'out').exists())

    def test_explicit_provenance_cannot_contradict_a_marked_mesh(self):
        geometry = primitive('box').geometry()
        geometry.mark_fixture()
        given = {'fixture': False, 'operation': 'edit'}
        export_geometry(geometry, self.root / 'out.gltf', provenance=given)
        extras = json.loads((self.root / 'out.gltf').read_text(encoding='utf-8'))['asset']['extras']
        self.assertEqual(extras, {'hatchSource': {'fixture': True, 'operation': 'edit'}})
        self.assertEqual(given['fixture'], False)

    def test_rig_export_and_retarget_keep_the_mark_with_its_own_model(self):
        from rig_test_helpers import fixture
        test = fixture(self.root, name='test')
        # The same skeleton and motion on a model that nobody marked.
        geometry = deepcopy(test.geometry)
        for mesh in geometry.meshes:
            mesh.fixture = False
        export_geometry(geometry, self.root / 'plain.glb')
        real = create_run(self.root / 'plain.glb', self.root / 'real', identifier='real')
        real.manifest.update(skeleton=deepcopy(test.skeleton), controllers=deepcopy(test.manifest['controllers']))
        real.weights = deepcopy(test.weights)
        save_rig(real)
        for origin, target, clip in ((test, real, 'bend'), (real, test, 'bend-retargeted')):
            name, expected = f'to-{target.manifest["id"]}', target is test
            result = retarget_animation(origin, target, clip)
            # The motion can cross over, so the report says where it came from.
            self.assertIs(result['report']['source_fixture'], not expected)
            target.clips[result['clip']['id']] = result['clip']
            save_rig(target)
            reopened = load_rig(target.root)
            self.assertIs(reopened.manifest['source']['fixture'], expected)
            export_gltf(reopened, self.root / f'{name}.glb')
            export_geometry(reopened.geometry, self.root / f'{name}-static.glb')
            for path in (f'{name}.glb', f'{name}-static.glb'):
                with self.subTest(path=path):
                    self.assertIs(marked(self.root / path), expected)
                    again = create_run(self.root / path, self.root / Path(path).stem)
                    self.assertIs(again.manifest['source']['fixture'], expected)

    def test_rig_export_reads_the_mark_from_the_run_and_from_its_meshes(self):
        from rig_test_helpers import fixture
        rig = fixture(self.root)
        for in_run, in_mesh in ((True, False), (False, True), (False, False)):
            rig.manifest['source']['fixture'] = in_run
            for mesh in rig.geometry.meshes:
                mesh.fixture = in_mesh
            path = self.root / f'{in_run}-{in_mesh}.glb'
            export_gltf(rig, path)
            self.assertIs(marked(path), in_run or in_mesh)

    def test_export_fails_when_the_file_does_not_hold_the_mark(self):
        import rig_gltf
        real_export = rig_gltf.export_geometry
        for fixture in (True, False):
            geometry = primitive('box').geometry()
            geometry.meshes[0].fixture = fixture

            def wrong(value, destination, **options):
                changed = deepcopy(value)
                changed.meshes[0].fixture = not fixture
                return real_export(changed, destination, **options)

            with self.subTest(fixture=fixture), patch.object(rig_gltf, 'export_geometry', wrong):
                with self.assertRaisesRegex(RigError, 'test fixture mark'):
                    export_mesh(geometry, self.root / 'out')
                self.assertFalse((self.root / 'out').exists())

    def test_a_real_rig_refuses_a_marked_mesh_and_a_declared_fixture_marks_its_meshes(self):
        path = self.source('plain.glb', fixture=False)
        rig = create_run(path, self.root / 'real')
        before = (rig.root / 'rig.json').read_bytes()
        rig.geometry.mark_fixture()
        with self.assertRaises(RigError) as caught:
            save_rig(rig)
        self.assertEqual(caught.exception.report['code'], 'RIG_FIXTURE')
        self.assertEqual((rig.root / 'rig.json').read_bytes(), before)
        self.assertFalse(load_rig(rig.root).geometry.fixture)
        declared = create_run(path, self.root / 'declared', fixture=True)
        self.assertTrue(declared.geometry.fixture)
        # Read the first bundle without load_rig restoring marks from the manifest.
        saved = load_geometry(declared.root, declared.manifest['geometry'])
        self.assertTrue(all(mesh.fixture for mesh in saved.meshes))
        export_geometry(saved, self.root / 'declared.glb')
        self.assertTrue(marked(self.root / 'declared.glb'))

    def test_save_refuses_fixture_reclassification_before_writing(self):
        path = self.source('plain.glb', fixture=False)
        for fixture in (False, True):
            with self.subTest(fixture=fixture):
                rig = create_run(path, self.root / f'run-{fixture}', fixture=fixture)

                before = run_files(rig.root)
                rig.manifest['source']['fixture'] = not fixture
                for mesh in rig.geometry.meshes:
                    mesh.fixture = not fixture
                with self.assertRaises(RigError) as caught:
                    save_rig(rig)
                self.assertEqual(caught.exception.report['code'], 'RIG_IDENTITY_CHANGED')
                self.assertEqual(run_files(rig.root), before)
                reopened = load_rig(rig.root)
                self.assertIs(reopened.manifest['source']['fixture'], fixture)
                self.assertIs(reopened.geometry.fixture, fixture)

    def test_save_cannot_replace_the_saved_identity_with_a_fixture_identity(self):
        path = self.source('plain.glb', fixture=False)
        real = create_run(path, self.root / 'real')
        fixture = create_run(path, self.root / 'fixture', fixture=True)
        before = (real.root / 'rig.json').read_bytes()
        (real.root / 'identity.json').write_bytes((fixture.root / 'identity.json').read_bytes())
        fixture.root = real.root
        with self.assertRaises(RigError) as caught:
            save_rig(fixture, bump=False)
        self.assertEqual(caught.exception.report['code'], 'RIG_IDENTITY_CHANGED')
        self.assertEqual((real.root / 'rig.json').read_bytes(), before)

    def test_real_run_rejects_a_valid_marked_bundle(self):
        rig = create_run(self.source('plain.glb', fixture=False), self.root / 'real')
        rig.geometry.mark_fixture()
        rig.manifest['geometry'] = save_geometry(rig.root, rig.geometry)
        atomic_json(rig.root / 'rig.json', rig.manifest)
        with self.assertRaises(RigError) as caught:
            load_rig(rig.root)
        self.assertEqual(caught.exception.report['code'], 'RIG_FIXTURE')

    def legacy_fixture_at_archive_limit(self):
        def expanded_bytes(descriptor):
            with zipfile.ZipFile(rig.root / descriptor['data']['path']) as archive:
                return sum(member.file_size for member in archive.infolist())

        rig = create_run(self.source('plain.glb', fixture=False), self.root / 'legacy', fixture=True)
        marked_bytes = expanded_bytes(rig.manifest['geometry'])
        # A legacy run has never stored the marked bundle.
        (rig.root / rig.manifest['geometry']['data']['path']).unlink()
        for mesh in rig.geometry.meshes:
            mesh.fixture = False
        rig.manifest['geometry'] = save_geometry(rig.root, rig.geometry)
        rig.manifest['limits']['archive_bytes'] = expanded_bytes(rig.manifest['geometry'])
        atomic_json(rig.root / 'rig.json', rig.manifest)
        job = json.loads((rig.root / 'job.json').read_bytes())
        job.update(limits=rig.manifest['limits'], rig_sha256=rig_signature(rig.manifest))
        job['history'][-1]['signature'] = job['rig_sha256']
        atomic_json(rig.root / 'job.json', job)
        return load_rig(rig.root), marked_bytes

    def test_legacy_fixture_run_restores_marks_on_unmarked_bundle(self):
        rig, _ = self.legacy_fixture_at_archive_limit()
        self.assertFalse(load_geometry(rig.root, rig.manifest['geometry']).fixture)
        self.assertTrue(all(mesh.fixture for mesh in rig.geometry.meshes))

    def test_save_legacy_fixture_at_expanded_archive_limit(self):
        rig, marked_bytes = self.legacy_fixture_at_archive_limit()
        before = run_files(rig.root)
        for bump in (True, False):
            with self.subTest(bump=bump):
                with self.assertRaises(RigError) as caught:
                    save_rig(rig, bump=bump)
                report = caught.exception.report
                self.assertEqual(report['code'], 'RIG_LIMIT_BINARY')
                self.assertEqual(report['expected'], rig.manifest['limits']['archive_bytes'])
                self.assertEqual(report['observed'], marked_bytes)
                self.assertEqual(run_files(rig.root), before)
                reopened = load_rig(rig.root)
                self.assertEqual(reopened.manifest, rig.manifest)
                self.assertTrue(reopened.geometry.fixture)

        rig.manifest['limits']['archive_bytes'] = marked_bytes
        save_rig(rig)
        updated = load_rig(rig.root)
        self.assertTrue(load_geometry(rig.root, updated.manifest['geometry']).fixture)

    def test_save_counts_new_manifest_in_aggregate_input_limit(self):
        rig = create_run(self.source('plain.glb', fixture=False), self.root / 'plain')
        before = (rig.root / 'rig.json').read_bytes()
        rig.manifest['limits']['dependency_bytes'] = rig.resource_usage['input_bytes']
        # Only the new revision's manifest grows. The active one would still fit.
        with self.assertRaises(RigError) as caught:
            save_rig(rig)
        self.assertEqual(caught.exception.report['code'], 'RIG_LIMIT_BINARY')
        self.assertEqual((rig.root / 'rig.json').read_bytes(), before)
        rig.manifest['limits']['dependency_bytes'] = caught.exception.report['observed']
        save_rig(rig)
        updated = load_rig(rig.root)
        self.assertEqual(updated.resource_usage['input_bytes'], rig.manifest['limits']['dependency_bytes'])

    def approved_fixture(self, *, legacy=False):
        from rig_review import apply_review
        from rig_test_helpers import fixture
        from rig_validation import REVIEW_DIMENSIONS

        rig = fixture(self.root)
        if legacy:
            # Older runs classified the source but stored no per-mesh marks.
            for mesh in rig.geometry.meshes:
                mesh.fixture = False
            rig.manifest['geometry'] = save_geometry(rig.root, rig.geometry)
            atomic_json(rig.root / 'rig.json', rig.manifest)
        rig = load_rig(rig.root)
        evidence = 'validation/test-evidence.json'
        atomic_json(rig.root / evidence, {'fixture': True})
        receipt = dict(schema_version=1, kind='hatch-3d-rig-review', rig_id=rig.manifest['id'],
                       rig_version=rig.manifest['version'], expected_sha256=rig_signature(rig.manifest),
                       author='test fixture', reviewer_kind='human', created_at=timestamp(), fixture=True,
                       evidence=[dict(path=evidence, sha256=sha256(rig.root / evidence))],
                       dimensions={key: dict(verdict='approved', note='Fixture regression test')
                                   for key in REVIEW_DIMENSIONS})
        self.assertEqual(apply_review(rig, receipt)['status'], 'approved')
        return load_rig(rig.root)

    def test_no_bump_save_preserves_approved_legacy_fixture(self):
        rig = self.approved_fixture(legacy=True)
        self.assertFalse(load_geometry(rig.root, rig.manifest['geometry']).fixture)
        self.assertTrue(all(mesh.fixture for mesh in rig.geometry.meshes))
        before = (rig.root / 'rig.json').read_bytes()
        job = (rig.root / 'job.json').read_bytes()
        with self.assertRaises(RigError) as caught:
            save_rig(rig, bump=False)
        self.assertEqual(caught.exception.report['code'], 'RIG_STALE_REVIEW')
        self.assertEqual((rig.root / 'rig.json').read_bytes(), before)
        self.assertEqual((rig.root / 'job.json').read_bytes(), job)
        reopened = load_rig(rig.root)
        self.assertEqual(reopened.manifest['review']['status'], 'approved')
        self.assertTrue(reopened.geometry.fixture)

        save_rig(reopened)
        updated = load_rig(rig.root)
        self.assertEqual(updated.manifest['revision'], rig.manifest['revision'] + 1)
        self.assertEqual(updated.manifest['review'], dict(status='pending', receipts=[]))
        self.assertTrue(load_geometry(rig.root, updated.manifest['geometry']).fixture)

    def test_no_bump_save_checks_approved_animation_after_serialization(self):
        rig = self.approved_fixture()
        save_rig(rig, bump=False)
        reopened = load_rig(rig.root)
        self.assertEqual(reopened.manifest['review']['status'], 'approved')
        before = run_files(rig.root)
        reopened.clips['bend']['fps'] += 1
        with self.assertRaises(RigError) as caught:
            save_rig(reopened, bump=False)
        self.assertEqual(caught.exception.report['code'], 'RIG_STALE_REVIEW')
        self.assertEqual(load_rig(rig.root).manifest, rig.manifest)
        package = self.root / 'approved.zip'
        package_rig(rig.root, package)
        with zipfile.ZipFile(package) as archive:
            self.assertCountEqual(archive.namelist(), [*before, 'inventory.json'])
            bend = next(clip for clip in rig.manifest['animations'] if clip['id'] == 'bend')
            self.assertEqual(json.loads(archive.read(bend['path'])), rig.clips['bend'])
        self.assertEqual(run_files(rig.root), before)

    def assert_run_and_package(self, root, expected):
        self.assertEqual(run_files(root), expected)
        package = self.root / 'run.zip'
        package_rig(root, package)
        with zipfile.ZipFile(package) as archive:
            self.assertCountEqual(archive.namelist(), [*expected, 'inventory.json'])
            inventory = json.loads(archive.read('inventory.json'))
            self.assertEqual({f['path']: f['sha256'] for f in inventory['files']}, expected)

    def proposed_correction(self):
        rig = self.approved_fixture()
        correction = dict(schema_version=1, kind='hatch-3d-rig-correction', rig_id=rig.manifest['id'],
                          rig_version=rig.manifest['version'], expected_sha256=rig_signature(rig.manifest),
                          author='unit fixture', reason='Adjust elbow', created_at=timestamp(),
                          edits=[dict(operation='bone-update', target='b1', value={'head': [.1, 1, 0]})])
        return rig, correction, rig.root / 'rig/corrections' / (object_hash(correction) + '.json')

    def test_busy_correction_stays_out_of_approved_package(self):
        rig, correction, record = self.proposed_correction()
        before = run_files(rig.root)
        with job_lock(rig.root), self.assertRaises(RigError) as busy:
            apply_rig_corrections(rig, correction)
        self.assertEqual(busy.exception.report['code'], 'RIG_BUSY')
        self.assert_run_and_package(rig.root, before)
        self.assertFalse(record.exists())

    def check_correction_rollback(self, *, existing):
        rig, correction, record = self.proposed_correction()
        if existing:
            record.parent.mkdir(parents=True, exist_ok=True)
            record.write_bytes(json.dumps(correction, sort_keys=True).encode())
        before = run_files(rig.root)
        replace = os.replace

        def fail_manifest(source, target):
            if target == rig.root / 'rig.json':
                self.assertEqual(read_json(record), correction)
                raise OSError('manifest failed')
            replace(source, target)

        with patch('os.replace', fail_manifest), self.assertRaisesRegex(OSError, 'manifest failed'):
            apply_rig_corrections(rig, correction)
        self.assert_run_and_package(rig.root, before)
        updated, _ = apply_rig_corrections(rig, correction)
        self.assertEqual(load_rig(rig.root).manifest, updated.manifest)
        self.assertEqual(updated.manifest['review']['status'], 'pending')
        self.assertEqual(updated.manifest['revision'], rig.manifest['revision'] + 1)
        self.assertEqual(read_json(record), correction)
        if existing:
            self.assertEqual(sha256(record), before[record.relative_to(rig.root).as_posix()])

    def test_correction_rolls_back_with_failed_manifest_and_retries(self):
        self.check_correction_rollback(existing=False)

    def test_correction_preserves_matching_record_on_failure_and_retry(self):
        self.check_correction_rollback(existing=True)

    def test_correction_refuses_mismatched_record(self):
        rig, correction, record = self.proposed_correction()
        atomic_json(record, dict(correction, reason='Different edit'))
        before = run_files(rig.root)
        with self.assertRaises(RigError) as caught:
            apply_rig_corrections(rig, correction)
        self.assertEqual(caught.exception.report['code'], 'RIG_HASH')
        self.assert_run_and_package(rig.root, before)

    def test_correction_rechecks_active_revision_under_lock(self):
        rig, correction, _ = self.proposed_correction()
        newer = load_rig(rig.root)
        newer.clips['bend']['fps'] += 1
        save_rig(newer)
        before = run_files(rig.root)
        with self.assertRaises(RigError) as caught:
            apply_rig_corrections(rig, correction)
        self.assertEqual(caught.exception.report['code'], 'RIG_STALE_CORRECTION')
        self.assert_run_and_package(rig.root, before)

    def test_save_across_mounts_publishes_beside_each_destination(self):
        rig = self.approved_fixture()
        before = run_files(rig.root)
        rig.clips['bend']['fps'] += 1
        published = []

        def separate_mounts(source, target):
            if source.parent != target.parent:
                raise OSError(errno.EXDEV, 'Cross-device rename')
            _rename_no_replace(source, target)
            published.append(target.relative_to(rig.root).as_posix())

        with patch('rig_jobs._rename_no_replace', separate_mounts):
            save_rig(rig)
        updated = load_rig(rig.root)
        self.assertEqual(updated.clips['bend'], rig.clips['bend'])
        self.assertCountEqual([Path(name).parent.as_posix() for name in published],
                              ['animations', 'rig/revisions'])
        after = run_files(rig.root)
        self.assertEqual(after.keys() - before.keys(), set(published))
        self.assert_run_and_package(rig.root, after)

    def test_save_rolls_back_on_revision_publication_failure(self):
        rig = self.approved_fixture()
        before = run_files(rig.root)
        rig.geometry.meshes[0].name = 'edited strip'
        rig.weights['strip'].locked = np.array([0], dtype=np.uint32)
        rig.clips['bend']['fps'] += 1

        def fail_snapshot(source, target):
            if target.parent == rig.root / 'rig/revisions':
                raise OSError('snapshot failed')
            _rename_no_replace(source, target)

        with patch('rig_jobs._rename_no_replace', fail_snapshot), self.assertRaisesRegex(OSError, 'snapshot failed'):
            save_rig(rig)
        self.assert_run_and_package(rig.root, before)
        save_rig(rig)
        self.assertEqual(load_rig(rig.root).clips['bend'], rig.clips['bend'])

    def test_save_rolls_back_on_manifest_replacement_failure(self):
        rig = self.approved_fixture()
        before = run_files(rig.root)
        rig.clips['bend']['fps'] += 1
        replace = os.replace

        def fail_manifest(source, target):
            if target == rig.root / 'rig.json':
                raise OSError('manifest failed')
            replace(source, target)

        from rig_jobs import _remove_if_owned

        def rollback(path, original):
            with self.assertRaises(RigError) as busy, job_lock(rig.root):
                self.fail('Another writer entered during rollback')
            self.assertEqual(busy.exception.report['code'], 'RIG_BUSY')
            _remove_if_owned(path, original)

        with patch('os.replace', fail_manifest), patch('rig_jobs._remove_if_owned', rollback):
            with self.assertRaisesRegex(OSError, 'manifest failed'):
                save_rig(rig)
        self.assert_run_and_package(rig.root, before)

    def test_interrupt_after_manifest_replacement_keeps_revision_readable(self):
        rig = self.approved_fixture()
        old = rig.manifest
        rig.geometry.meshes[0].name = 'edited strip'
        rig.weights['strip'].locked = np.array([0], dtype=np.uint32)
        rig.clips['bend']['fps'] += 1
        replace = os.replace

        def interrupt_after_replace(source, target):
            replace(source, target)
            if target == rig.root / 'rig.json':
                raise KeyboardInterrupt

        with patch('os.replace', interrupt_after_replace), self.assertRaises(KeyboardInterrupt):
            save_rig(rig)
        reopened = load_rig(rig.root)
        self.assertEqual(reopened.manifest['revision'], old['revision'] + 1)
        self.assertEqual(reopened.geometry.meshes[0].name, 'edited strip')
        self.assertEqual(reopened.weights['strip'].locked.tolist(), [0])
        self.assertEqual(reopened.clips['bend'], rig.clips['bend'])
        snapshot = rig.root / 'rig/revisions' / f'{old["revision"]:06d}-{rig_signature(old)}.json'
        self.assertEqual(read_json(snapshot), old)

    def test_save_preserves_published_files_when_commit_outcome_is_unknown(self):
        rig = self.approved_fixture()
        before = run_files(rig.root)
        rig.clips['bend']['fps'] += 1
        manifest_path = rig.root / 'rig.json'
        stat = Path.stat
        replace = os.replace
        attempted = False

        def fail_manifest(source, target):
            nonlocal attempted
            if target == manifest_path:
                attempted = True
                raise OSError('manifest replacement failed')
            replace(source, target)

        def check_manifest(path, *args, **kwargs):
            if attempted and path == manifest_path:
                raise PermissionError('Cannot confirm active manifest')
            return stat(path, *args, **kwargs)

        with patch('os.replace', fail_manifest), patch.object(Path, 'stat', check_manifest):
            with self.assertRaisesRegex(OSError, 'manifest replacement failed'):
                save_rig(rig)
        self.assertEqual(load_rig(rig.root).manifest, rig.manifest)
        after = run_files(rig.root)
        self.assertCountEqual([Path(name).parent.as_posix() for name in after.keys() - before.keys()],
                              ['animations', 'rig/revisions'])

    def test_interrupt_after_blob_rename_rolls_back_uncommitted_files(self):
        rig = self.approved_fixture()
        before = run_files(rig.root)
        rig.clips['bend']['fps'] += 1

        def interrupt_after_rename(source, target):
            _rename_no_replace(source, target)
            if target.parent == rig.root / 'animations':
                raise KeyboardInterrupt

        with patch('rig_jobs._rename_no_replace', interrupt_after_rename), self.assertRaises(KeyboardInterrupt):
            save_rig(rig)
        self.assert_run_and_package(rig.root, before)

    def test_overlapping_saves_cannot_reuse_uncommitted_fixture_geometry(self):
        first, marked_bytes = self.legacy_fixture_at_archive_limit()
        second = load_rig(first.root)
        for rig in (first, second):
            rig.manifest['limits']['archive_bytes'] = marked_bytes

        refusals = []

        def overlap(source, target):
            if target.parent == first.root / 'rig/revisions':
                # The marked NPZ is visible, but the first save can still roll it back.
                with patch('rig_jobs._rename_no_replace', _rename_no_replace):
                    try:
                        save_rig(second)
                    except RigError as exc:
                        refusals.append(exc.report['code'])
            _rename_no_replace(source, target)

        with patch('rig_jobs._rename_no_replace', overlap):
            save_rig(first)
        self.assertEqual(refusals, ['RIG_BUSY'])
        reopened = load_rig(first.root)
        self.assertEqual(reopened.manifest, first.manifest)
        self.assertEqual(reopened.manifest['revision'], second.manifest['revision'] + 1)
        self.assertTrue(load_geometry(first.root, reopened.manifest['geometry']).fixture)
        self.assertEqual(read_json(first.root / 'job.json')['rig_sha256'], rig_signature(reopened.manifest))

    def test_save_holds_run_lock_from_manifest_read_through_job_update(self):
        rig = self.approved_fixture()
        checked = []

        def check_locked(path):
            with self.assertRaises(RigError) as busy, job_lock(rig.root):
                self.fail('Another writer entered during save')
            self.assertEqual(busy.exception.report['code'], 'RIG_BUSY')
            checked.append(path.name)

        def read_manifest(path):
            if path == rig.root / 'rig.json':
                check_locked(path)
            return read_json(path)

        def update_job(path, data):
            if path == rig.root / 'job.json':
                check_locked(path)
            atomic_json(path, data)

        with patch('rig_jobs.read_json', read_manifest), patch('rig_jobs.atomic_json', update_job):
            save_rig(rig)
        self.assertEqual(checked, ['rig.json', 'job.json'])

    def test_save_collision_preserves_competing_files_during_rollback(self):
        rig = self.approved_fixture()
        before = run_files(rig.root)
        rig.geometry.meshes[0].name = 'edited strip'
        rig.clips['bend']['fps'] += 1
        competing = {}

        def compete(path):
            atomic_json(path, {'owner': 'another writer'})
            competing[path.relative_to(rig.root).as_posix()] = sha256(path)

        def race(source, target):
            if target.parent == rig.root / 'rig/revisions':
                compete(target)
            _rename_no_replace(source, target)
            if target.parent == rig.root / 'animations':
                # Another writer reuses the vacated temporary name and replaces our clip.
                if source.parent == target.parent:
                    compete(source)
                compete(target)

        with patch('rig_jobs._rename_no_replace', race), self.assertRaises(FileExistsError):
            save_rig(rig)
        self.assertEqual(run_files(rig.root), before | competing)

    def test_clip_limit_rejection_leaves_no_new_geometry_weights_or_animations(self):
        rig = self.approved_fixture()
        before = run_files(rig.root)
        rig.geometry.meshes[0].name = 'edited strip'
        rig.weights['strip'].locked = np.array([0], dtype=np.uint32)
        rig.manifest['limits']['fps'] = 12
        rig.clips['bend']['fps'] = 13
        with self.assertRaises(RigError) as caught:
            save_rig(rig)
        self.assertEqual(caught.exception.report['code'], 'RIG_LIMIT_ANIMATION')
        self.assertEqual(run_files(rig.root), before)

        rig.manifest['limits']['fps'] = 13
        save_rig(rig)
        updated = load_rig(rig.root)
        self.assertEqual(updated.geometry.meshes[0].name, 'edited strip')
        self.assertEqual(updated.weights['strip'].locked.tolist(), [0])
        self.assertEqual(updated.clips['bend']['fps'], 13)

    def test_marked_glb_export_keeps_fixture_mark_and_size_warnings(self):
        from rig_contracts import DEFAULT_LIMITS
        geometry = primitive('box').geometry()
        geometry.mark_fixture()
        baseline = self.root / 'baseline.glb'
        given = {'fixture': False, 'operation': 'edit'}
        export_geometry(geometry, baseline, provenance=given)
        size = baseline.stat().st_size
        target = self.root / 'warned.glb'
        with patch.dict(DEFAULT_LIMITS, source_bytes=size - 1):
            receipt = export_geometry(geometry, target, provenance=given)
        warning, = receipt['warnings']
        self.assertEqual((warning['code'], warning['expected'], warning['observed']),
                         ('RIG_LIMIT_SOURCE', size - 1, size))
        self.assertEqual(receipt['sha256'], sha256(target))
        self.assertEqual(given['fixture'], False)
        reloaded = load_character_model(target, limits={**DEFAULT_LIMITS, 'source_bytes': size})
        self.assertIs(reloaded.report['fixture'], True)
        self.assertIs(reloaded.geometry.fixture, True)

    def test_native_geometry_load_combines_fixture_marks_partial_limits_and_budget_rollback(self):
        import hashlib
        from rig_contracts import DEFAULT_LIMITS
        from rig_load_limits import LoadBudget
        real = load_character_model(self.source('budget-real.glb', fixture=False, kind='torus')).geometry
        test = load_character_model(self.source('budget-test.glb', fixture=True)).geometry
        descriptor = save_geometry(self.root, combine(real, test))
        budget = LoadBudget(DEFAULT_LIMITS)
        restored = load_geometry(self.root, descriptor, {'fps': 24}, budget=budget)
        self.assertEqual([mesh.fixture for mesh in restored.meshes], [False, True])
        usage, files = budget.report(), dict(budget.files)
        bad_path = self.root / 'geometry' / 'bad-fixture.npz'
        with zipfile.ZipFile(self.root / descriptor['data']['path']) as src, zipfile.ZipFile(bad_path, 'w') as dst:
            for item in src.infolist():
                payload = src.read(item.filename)
                if item.filename == 'metadata.json':
                    meta = json.loads(payload)
                    meta['meshes'][0]['fixture'] = 'yes'
                    payload = json.dumps(meta).encode('utf-8')
                dst.writestr(item, payload)
        bad_descriptor = deepcopy(descriptor)
        bad_descriptor['data'] = dict(path='geometry/bad-fixture.npz',
                                      sha256=hashlib.sha256(bad_path.read_bytes()).hexdigest())
        with self.assertRaises(RigError) as caught:
            load_geometry(self.root, bad_descriptor, {'fps': 24}, budget=budget)
        self.assertEqual(caught.exception.report['code'], 'RIG_FIXTURE')
        self.assertEqual(budget.report(), usage)
        self.assertEqual(budget.files, files)

    def test_command_line_import_keeps_the_mark(self):
        path = self.source('original.glb', fixture=True)
        for name in FORMATS:
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(model3d_mesh.main(['import', '--file', str(path), '--format', name,
                                                    '--destination', str(self.root / name)]), 0)
            self.assertTrue(any('fixture' in text for text in json.loads(output.getvalue())['export']['limitations']))
            path = self.root / name / f'model.{name}'
            self.assertTrue(marked(path))


if __name__ == '__main__':
    unittest.main()
