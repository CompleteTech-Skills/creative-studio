"""Camera catalog: record rules, files behind it, versions, shot overrides and export."""
from copy import deepcopy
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
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'tests')]
import camera3d_catalog
from camera3d_catalog import export_document, load_catalog, resolve_camera, revise_camera, update_catalog
from camera3d_contracts import MAX_FILES, MAX_TOTAL_BYTES, canonical_bytes, load_registry, schemas, validate
from test_rig_camera3d_contracts import fixtures, pointer, save_native_closure

RIG_GATE = 'schema-math'


def camera_pointer(name, version='1.0.0', **changes):
    return dict(pointer('camera', name), version=version, path=f'{name}-{version}.json', **changes)


def catalog_of(cameras, enabled=(), active=None, **changes):
    return dict(fixtures()['catalog'], cameras=list(cameras), enabled=list(enabled), active=active, **changes)


class Refusals(unittest.TestCase):
    def refuse(self, pattern, call, *args, **kwargs):
        with self.assertRaisesRegex(ValueError, pattern) as caught:
            call(*args, **kwargs)
        return str(caught.exception)


class CatalogRecord(Refusals):
    def test_several_versions_and_an_empty_catalog_are_valid(self):
        old, new, other = camera_pointer('main', '1.9.0'), camera_pointer('main', '1.10.0'), camera_pointer('other')
        validate(catalog_of([old, new, other], [new, old], old))
        validate(catalog_of([old, new, other], [new]))
        validate(catalog_of([]))

    def test_repeated_versions_and_paths_are_refused_with_their_place(self):
        main, other = camera_pointer('main'), camera_pointer('other')
        self.refuse(r'cameras\[2\] repeats the ID and version of cameras\[0\]', validate,
                    catalog_of([main, other, dict(main, path='elsewhere.json', sha256='1' * 64)]))
        self.refuse(r'enabled\[1\] repeats the ID and version of enabled\[0\]', validate,
                    catalog_of([main], [main, main]))
        for first, second in (('a.json', 'a.json'), ('Cams/A.json', 'cams/a.JSON'), ('\u00e9.json', '\u00c9.json')):
            with self.subTest(first=first, second=second):
                self.refuse(r'cameras\[1\] repeats the path of cameras\[0\]', validate,
                            catalog_of([dict(main, path=first), dict(other, path=second)]))

    def test_enabled_and_active_are_exact_copies(self):
        main, other = camera_pointer('main'), camera_pointer('other')
        for change in (dict(path='moved.json'), dict(sha256='1' * 64), dict(version='1.0.1'), dict(id='mein')):
            with self.subTest(change=change):
                self.refuse(r'enabled\[1\] is not an exact copy', validate,
                            catalog_of([main, other], [other, dict(main, **change)]))
                self.refuse('active camera is not an exact copy', validate,
                            catalog_of([main, other], [main, other], dict(main, **change)))
        self.refuse('active camera is not an exact copy', validate, catalog_of([main, other], [other], main))

    def test_only_references_that_a_camera_document_can_have(self):
        import jsonschema
        schema = jsonschema.Draft202012Validator(schemas()['camera3d-catalog.schema.json'])
        for change in (dict(kind='camera3d-optics'), dict(id='Main'), dict(id='main.cam'), dict(id='m' * 65),
                       dict(version='01.0.0'), dict(version='1.0'), dict(path='../main.json'),
                       dict(path='/main.json'), dict(sha256='A' * 64), dict(extra=1)):
            bad = dict(camera_pointer('main'), **change)
            for value in (catalog_of([bad]), catalog_of([bad], [bad], bad)):
                with self.subTest(change=change):
                    self.assertFalse(schema.is_valid(value))
                    self.refuse('camera3d schema', validate, value)
        validate(catalog_of([camera_pointer('m' * 64)]))

    def test_every_field_is_required_and_typed(self):
        for field in fixtures()['catalog']:
            value = fixtures()['catalog']
            del value[field]
            with self.subTest(missing=field):
                self.refuse('camera3d', validate, value, 'catalog')
        for change in (dict(cameras=None), dict(enabled=None), dict(cameras={}), dict(active=[]), dict(active=False),
                       dict(cameras=[None]), dict(schema_version=True), dict(kind='camera3d-registry')):
            with self.subTest(change=change):
                self.refuse('camera3d schema', validate, dict(fixtures()['catalog'], **change), 'catalog')

    def test_the_limit_is_4096_cameras(self):
        cameras = [camera_pointer(f'cam{index}') for index in range(4097)]
        validate(catalog_of(cameras[:4096], cameras[:4096], cameras[4095]))
        self.refuse('camera3d schema', validate, catalog_of(cameras))


class CatalogFiles(Refusals):
    """Real files, written with real hashes."""
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def store(self, documents):
        """Write the documents and return {id: reference}."""
        return {item['id']: item for item in save_native_closure(self.root, documents)['resources']}

    def linked(self):
        """A camera that leads to all kinds of files, and the catalog of it."""
        values = fixtures()
        scene = values['target']['scene']
        values['camera'].update(animation=pointer('animation'), constraints=[pointer('constraint')],
                                parent=dict(scene=deepcopy(scene), node='mount'))
        saved = self.store([values[name] for name in
                            ('optics', 'path', 'animation', 'target', 'constraint', 'camera')])
        return catalog_of([saved['camera']], [saved['camera']], saved['camera'])

    def test_follows_every_file_through_other_documents(self):
        loaded = load_catalog(self.root, self.linked())
        self.assertEqual({kind for kind, _, _ in loaded['documents']},
                         {'camera3d-' + name for name in
                          ('optics', 'path', 'animation', 'target', 'constraint', 'camera')})
        self.assertEqual((loaded['files_checked'], loaded['files_hashed_only']), (7, 1))
        self.assertEqual(loaded['documents'][('camera3d-optics', 'optics', '1.0.0')], fixtures()['optics'])

    def test_any_changed_or_missing_file_is_named(self):
        catalog = self.linked()
        for name in ('camera', 'optics', 'path', 'animation', 'target', 'constraint', 'scene'):
            path = self.root / (name + '.json')
            payload = path.read_bytes()
            with self.subTest(name=name):
                path.write_bytes(payload + b' ')
                self.refuse(f'hash mismatch: {name}.json', load_catalog, self.root, catalog)
                path.unlink()
                self.refuse(f'missing or outside root: {name}.json', load_catalog, self.root, catalog)
                path.write_bytes(payload)
        load_catalog(self.root, catalog)

    def test_links_and_folders_are_not_files(self):
        catalog = self.linked()
        path = self.root / 'optics.json'
        path.rename(self.root / 'real.json')
        path.mkdir()
        self.refuse('missing or outside root: optics.json', load_catalog, self.root, catalog)
        path.rmdir()
        try:
            path.symlink_to(self.root / 'real.json')
        except (OSError, NotImplementedError):
            return  # Windows may not grant the right to make links.
        self.refuse('symlink resources: optics.json', load_catalog, self.root, catalog)

    def test_a_file_that_cannot_be_read_gives_its_name_and_no_local_path(self):
        catalog = self.linked()
        denied = PermissionError(13, 'Permission denied', str(self.root / 'camera.json'))
        with mock.patch('camera3d_contracts.os.open', side_effect=denied):
            message = self.refuse('cannot read resource camera.json: Permission denied',
                                  load_catalog, self.root, catalog)
        self.assertNotIn(str(self.root), message)

    def test_a_wrong_document_behind_a_right_hash_is_refused(self):
        def reference(value, **changes):
            payload = value if isinstance(value, bytes) else canonical_bytes(value)
            (self.root / 'camera.json').write_bytes(payload)
            return dict(pointer('camera'), sha256=hashlib.sha256(payload).hexdigest(), **changes)
        optics = self.store([fixtures()['optics']])['optics']
        camera = dict(fixtures()['camera'], optics=optics)
        self.assertEqual(load_catalog(self.root, catalog_of([reference(camera)]))['files_checked'], 2)
        for value, pattern in ((dict(camera, id='other'), 'identity differs from reference: camera.json'),
                               (dict(camera, version='1.0.1'), 'identity differs from reference: camera.json'),
                               (fixtures()['optics'], 'identity differs from reference: camera.json'),
                               (dict(camera, extra=1), r'schema.*\(in camera.json\)'),
                               (b'{"id":1,"id":2}', r'Duplicate JSON key: id \(in camera.json\)'),
                               (b'\xff', r'\(in camera.json\)')):
            with self.subTest(value=value):
                self.refuse(pattern, load_catalog, self.root, catalog_of([reference(value)]))

    def test_two_cameras_share_optics_but_not_two_files_for_one_version(self):
        values = fixtures()
        second = dict(values['camera'], id='second')
        saved = self.store([values['optics'], values['camera'], second])
        catalog = catalog_of([saved['camera'], saved['second']])
        self.assertEqual(load_catalog(self.root, catalog)['files_checked'], 3)
        payload = (self.root / 'optics.json').read_bytes()
        (self.root / 'copy.json').write_bytes(payload)
        second['optics'] = dict(saved['optics'], path='copy.json')
        payload = canonical_bytes(second)
        (self.root / 'second.json').write_bytes(payload)
        catalog['cameras'][1]['sha256'] = hashlib.sha256(payload).hexdigest()
        self.refuse('two paths or hashes for one version of optics', load_catalog, self.root, catalog)

    def test_provenance_files_count_and_an_empty_catalog_has_none(self):
        self.assertEqual(load_catalog(self.root, catalog_of([])),
                         dict(documents={}, files_checked=0, files_hashed_only=0))
        (self.root / 'notes.txt').write_bytes(b'notes')
        catalog = catalog_of([])
        catalog['metadata']['provenance']['inputs'] = [dict(
            id='notes', version='1.0.0', kind='text', path='notes.txt', sha256=hashlib.sha256(b'notes').hexdigest())]
        self.assertEqual(load_catalog(self.root, catalog), dict(documents={}, files_checked=1, files_hashed_only=1))

        # Two IDs for one file, also when the paths differ in letter case only.
        for path in ('notes.txt', 'Notes.txt'):
            both = deepcopy(catalog)
            both['metadata']['provenance']['inputs'].append(
                dict(catalog['metadata']['provenance']['inputs'][0], id='more', path=path))
            self.refuse('duplicates resource or portable path: ' + path, load_catalog, self.root, both)

    def test_a_legacy_shot_is_opened(self):
        from test_production_render import fixture_project
        legacy = fixture_project(self.root / 'project')['shots']['first']
        payload = canonical_bytes(legacy)
        (self.root / 'legacy.json').write_bytes(payload)
        catalog = catalog_of([])
        catalog['metadata']['provenance']['inputs'] = [dict(
            id=legacy['id'], version='1.0.0', kind='hatch-production-shot', path='legacy.json',
            sha256=hashlib.sha256(payload).hexdigest())]
        self.assertEqual(load_catalog(self.root, catalog), dict(documents={}, files_checked=1, files_hashed_only=0))

    def test_the_record_itself_is_checked_first(self):
        for bad in (None, {}, dict(fixtures()['catalog'], extra=1), fixtures()['registry']):
            with self.subTest(value=bad):
                self.refuse('camera3d', load_catalog, self.root, bad)
        for bad in (None, {}, fixtures()['catalog']):
            with self.subTest(value=bad):
                self.refuse('camera3d', load_registry, self.root, bad)

    def test_file_and_size_limits(self):
        catalog = self.linked()
        with mock.patch('camera3d_contracts.MAX_FILES', 7):
            load_catalog(self.root, catalog)
        with mock.patch('camera3d_contracts.MAX_FILES', 6):
            self.refuse('more than 6 files', load_catalog, self.root, catalog)
        size = sum(path.stat().st_size for path in self.root.iterdir()
                   if path.stem in ('camera', 'optics', 'path', 'animation', 'target', 'constraint', 'scene'))
        with mock.patch('camera3d_contracts.MAX_TOTAL_BYTES', size):
            load_catalog(self.root, catalog)
        with mock.patch('camera3d_contracts.MAX_TOTAL_BYTES', size - 1):
            self.refuse('byte budget', load_catalog, self.root, catalog)
        self.assertEqual((MAX_FILES, MAX_TOTAL_BYTES), (4096, 256 * 1024 ** 2))
        with (self.root / 'scene.json').open('wb') as stream:
            stream.truncate(8 * 1024 * 1024 + 1)
        self.refuse('exceeds 8 MiB: scene.json', load_catalog, self.root, catalog)

    def test_a_registry_can_hold_a_catalog(self):
        values = fixtures()
        registry = save_native_closure(self.root, [values['optics'], values['camera'], values['catalog']])
        self.assertIn(('camera3d-catalog', 'catalog', '1.0.0'), load_registry(self.root, registry))
        registry['resources'] = [item for item in registry['resources'] if item['id'] != 'camera']
        self.refuse('unresolved exact reference: camera.json', load_registry, self.root, registry)

    def test_real_cameras(self):
        # Published gate sizes and lenses in millimeters, from film formats to a phone.
        cameras = dict(full_frame=(50, 36, 24), super35=(32, 24.89, 18.66), imax70=(50, 70.41, 52.63),
                       super8=(8, 5.79, 4.01), medium645=(80, 56, 41.5), phone=(4.25, 4.8, 3.6),
                       fisheye=(8, 36, 24), telephoto=(1200, 36, 24))
        documents = []
        for name, (lens, width, height) in cameras.items():
            optics, camera = fixtures()['optics'], fixtures()['camera']
            optics['id'] = name + '-lens'
            optics['projection'].update(focal_length_mm=lens, sensor_width_mm=width, sensor_height_mm=height)
            camera.update(id=name, optics=pointer('optics', optics['id']))
            documents += [optics, camera]
        saved = self.store(documents)
        references = [saved[name] for name in cameras]
        loaded = load_catalog(self.root, catalog_of(references, references, references[0]))
        self.assertEqual(loaded['files_checked'], 16)

    def test_the_command_checks_the_files_next_to_the_catalog(self):
        def run(path):
            done = subprocess.run([sys.executable, str(ROOT / 'scripts/camera3d_contracts.py'), '--validate', str(path)],
                                  capture_output=True, text=True, cwd=self.root.parent)
            self.assertEqual(done.stderr, '')
            return done.returncode, json.loads(done.stdout)
        code, report = run(ROOT / 'examples/camera3d/catalog.json')
        self.assertEqual((code, report['ok'], report['references_verified']), (0, True, True))
        self.assertEqual((report['files_checked'], report['files_hashed_only']), (2, 0))
        (self.root / 'list.json').write_bytes(canonical_bytes(self.linked()))
        code, report = run(self.root / 'list.json')
        self.assertEqual((code, report['files_checked'], report['files_hashed_only'],
                          report['native_camera_documents']), (0, 7, 1, 6))
        (self.root / 'scene.json').write_bytes(b'changed')
        code, report = run(self.root / 'list.json')
        self.assertEqual((code, report), (2, dict(ok=False, error='camera3d resource hash mismatch: scene.json')))


class CatalogUpdates(Refusals):
    def setUp(self):
        self.main, self.other = camera_pointer('main'), camera_pointer('other')
        self.catalog = catalog_of([self.main, self.other], [self.main, self.other], self.main)
        self.before = deepcopy(self.catalog)
        self.addCleanup(lambda: self.assertEqual(self.catalog, self.before))

    def test_add_enable_and_activate(self):
        new = camera_pointer('main', '1.0.1')
        added = update_catalog(self.catalog, '1.0.1', add=new)
        self.assertEqual(added, dict(self.before, version='1.0.1', cameras=[self.main, self.other, new]))
        changed = update_catalog(self.catalog, '1.0.1', add=new, enabled=[new], active=new)
        self.assertEqual((changed['enabled'], changed['active']), ([new], new))
        for reference in (changed['cameras'][2], changed['enabled'][0], changed['active']):
            reference['path'] = changed['metadata']['name'] = 'changed'
        self.assertEqual(new, camera_pointer('main', '1.0.1'))
        self.refuse(r'cameras\[2\] repeats the ID and version', update_catalog, self.catalog, '1.0.1',
                    add=dict(self.main, path='new.json'))

    def test_the_active_camera_is_never_replaced_silently(self):
        self.refuse('active camera', update_catalog, self.catalog, '1.0.1', enabled=[self.other])
        self.refuse('active camera', update_catalog, self.catalog, '1.0.1', enabled=[])
        cleared = update_catalog(self.catalog, '1.0.1', enabled=[], active=None)
        self.assertEqual((cleared['enabled'], cleared['active']), ([], None))
        self.assertEqual(update_catalog(self.catalog, '1.0.1')['active'], self.main)

    def test_remove(self):
        removed = update_catalog(self.catalog, '1.0.1', remove=self.main, referenced=[self.other])
        self.assertEqual(removed, dict(self.before, version='1.0.1', cameras=[self.other], enabled=[self.other],
                                       active=None))
        removed = update_catalog(self.catalog, '1.0.1', remove=self.other, referenced=())
        self.assertEqual((removed['enabled'], removed['active']), ([self.main], self.main))
        # Same ID, other version or kind: not this camera.
        update_catalog(self.catalog, '1.0.1', remove=self.main,
                       referenced=[camera_pointer('main', '1.0.1'), pointer('optics', 'main')])

    def test_remove_refuses_a_used_or_unknown_camera(self):
        for used in (self.main, dict(self.main, path='moved.json', sha256='1' * 64),
                     dict(kind='camera3d-camera', id='main', version='1.0.0')):
            with self.subTest(used=used):
                self.refuse('a shot or rig uses', update_catalog, self.catalog, '1.0.1', remove=self.main,
                            referenced=[self.other, used])
        for unknown in (dict(self.main, sha256='1' * 64), camera_pointer('main', '1.0.1'), 'main', {}, []):
            with self.subTest(unknown=unknown):
                self.refuse('not in the catalog', update_catalog, self.catalog, '1.0.1', remove=unknown, referenced=[])
        for referenced in (None, {}, 'main', self.main):
            with self.subTest(referenced=referenced):
                self.refuse('requires a list', update_catalog, self.catalog, '1.0.1', remove=self.main,
                            referenced=referenced)
        for reference in (None, 'main', {}, dict(self.other, id=1), dict(self.other, version=None),
                          dict(id='main', version='1.0.0')):
            with self.subTest(reference=reference):
                self.refuse('malformed project reference', update_catalog, self.catalog, '1.0.1', remove=self.main,
                            referenced=[reference])

    def test_a_large_project_can_remove_a_camera(self):
        many = [camera_pointer(f'cam{index}') for index in range(5000)]
        self.assertEqual(update_catalog(self.catalog, '1.0.1', remove=self.main, referenced=many)['active'], None)

    def test_versions_increase_number_by_number(self):
        big = '9' * 5000  # Python refuses to convert a number of this length.
        for old, new in (('1.9.0', '1.10.0'), ('1.0.9', '1.1.0'), ('9.9.9', '10.0.0'), ('0.0.0', '0.0.1'),
                         (f'1.0.{big}', '1.1.0'), ('1.0.0', f'1.0.{big}'), (f'1.0.{big[1:]}8', f'1.0.{big}')):
            catalog = dict(self.before, version=old)
            with self.subTest(old=old[:9], new=new[:9]):
                self.assertEqual(update_catalog(catalog, new)['version'], new)
                self.refuse('^camera3d revision version must increase$', update_catalog,
                            dict(self.before, version=new), old)
                self.refuse('version must increase', update_catalog, catalog, old)
        for bad in ('1.0', '1.0.0.1', '01.0.1', '1.0.1\n', ' 1.0.1', '1.0.1-beta', '1.0.\u0661', '', None, True, 2, []):
            with self.subTest(bad=bad):
                self.refuse('exact semantic version', update_catalog, self.catalog, bad)

    def test_values_that_are_not_json_are_refused(self):
        self.refuse('camera3d', update_catalog, None, '1.0.1')
        self.refuse('camera3d', update_catalog, fixtures()['camera'], '1.0.1')
        for value in ((item for item in [self.main]), {1, 2}, object(), float('nan'), 'main', 7, (self.main,)):
            for field in ('add', 'enabled', 'active'):
                with self.subTest(field=field, value=str(value)):
                    self.refuse('.', update_catalog, self.catalog, '1.0.1', **{field: value})


class CameraChanges(Refusals):
    def setUp(self):
        values = fixtures()
        self.camera, self.optics = values['camera'], values['optics']
        self.wide = deepcopy(self.optics)
        self.wide.update(id='wide', version='2.0.0')
        self.wide['projection']['focal_length_mm'] = 24
        self.wide_reference = dict(pointer('optics', 'wide'), version='2.0.0')
        self.moved = dict(translation=[1, 2, 3], rotation=[0, 1, 0, 0], scale=[1, 1, 1])

    def test_revise_and_duplicate(self):
        before = deepcopy(self.camera)
        revised = revise_camera(self.camera, '1.0.1', name='Renamed', transform=self.moved, optics=self.wide_reference)
        expected = dict(before, version='1.0.1', transform=self.moved, optics=self.wide_reference,
                        metadata=dict(before['metadata'], name='Renamed'))
        self.assertEqual(revised, expected)
        copied = revise_camera(self.camera, '0.0.1', new_id='second')
        self.assertEqual(copied, dict(before, id='second', version='0.0.1'))
        for result in (revised, copied):
            result['transform']['translation'][0] = result['optics']['id'] = 'x'
            result['metadata']['provenance']['license'] = 'x'
        self.assertEqual(self.camera, before)
        self.assertEqual((self.moved['translation'], self.wide_reference['id']), ([1, 2, 3], 'wide'))

    def test_revise_refuses_bad_values(self):
        self.refuse('must increase', revise_camera, self.camera, '1.0.0', name='Same version')
        self.refuse('new stable ID', revise_camera, self.camera, '1.0.1', new_id='camera')
        for changes in (dict(name=''), dict(name=5), dict(new_id='Second'), dict(new_id=''), dict(new_id=['x']),
                        dict(transform={}), dict(transform=dict(self.moved, scale=[2, 1, 1])),
                        dict(transform=dict(self.moved, rotation=[0, 0, 0, 2])), dict(transform=object()),
                        dict(optics=pointer('camera')), dict(optics='wide'), dict(optics={})):
            with self.subTest(changes=changes):
                self.refuse('camera3d', revise_camera, self.camera, '1.0.1', **changes)
        self.refuse('camera3d', revise_camera, self.camera, 'latest', new_id='second')
        self.refuse('camera3d', revise_camera, self.optics, '1.0.1')

    def test_resolve_without_overrides(self):
        for overrides in (None, {}):
            result = resolve_camera(self.camera, self.optics, overrides=overrides)
            self.assertEqual((result['camera'], result['optics']), (self.camera, self.optics))
            self.assertEqual(result['source_identity'], dict(id='camera', version='1.0.0'))
            self.assertEqual(result['evaluation_sha256'], hashlib.sha256(canonical_bytes(
                dict(camera=self.camera, optics=self.optics))).hexdigest())

    def test_resolve_applies_each_override_and_changes_no_input(self):
        given = [self.camera, self.optics, dict(transform=self.moved, optics=self.wide_reference), self.wide]
        before = deepcopy(given)
        both = resolve_camera(given[0], given[1], overrides=given[2], override_optics=given[3])
        self.assertEqual(both['camera'], dict(self.camera, transform=self.moved, optics=self.wide_reference))
        self.assertEqual(both['optics'], self.wide)
        moved = resolve_camera(self.camera, self.optics, overrides=dict(transform=self.moved))
        self.assertEqual((moved['camera'], moved['optics']), (dict(self.camera, transform=self.moved), self.optics))
        self.assertNotEqual(moved['evaluation_sha256'], both['evaluation_sha256'])
        both['camera']['transform']['translation'][0] = both['optics']['projection']['type'] = 'changed'
        both['camera']['optics']['id'] = both['camera']['metadata']['name'] = 'changed'
        self.assertEqual(given, before)

    def test_resolve_refuses_wrong_overrides_without_a_python_error(self):
        # Null, a list or missing fields used to end in TypeError or KeyError.
        reference = self.wide_reference
        for bad in (None, [], 'wide', 5, {}, dict(id='wide'), pointer('camera', 'wide'), dict(reference, path='../w.json'),
                    object()):
            with self.subTest(optics=str(bad)):
                self.refuse('camera3d', resolve_camera, self.camera, self.optics, overrides=dict(optics=bad),
                            override_optics=self.wide)
            with self.subTest(transform=str(bad)):
                self.refuse('camera3d', resolve_camera, self.camera, self.optics, overrides=dict(transform=bad))
        for bad in ([], 'optics', dict(name='x'), dict(parent=None), {1: 2}):
            with self.subTest(overrides=bad):
                self.refuse('unsupported shot override', resolve_camera, self.camera, self.optics, overrides=bad)

    def test_resolve_matches_documents_to_references(self):
        overrides = dict(optics=self.wide_reference)
        self.refuse('requires its optics document', resolve_camera, self.camera, self.optics, overrides=overrides)
        self.refuse('without an override reference', resolve_camera, self.camera, self.optics, override_optics=self.wide)
        for wrong in (self.optics, dict(self.wide, version='1.0.0'), dict(self.wide, id='other')):
            self.refuse('differs from its reference', resolve_camera, self.camera, self.optics, overrides=overrides,
                        override_optics=wrong)
        for wrong in (self.wide, dict(self.optics, version='1.0.1')):
            self.refuse('disagrees with selected camera', resolve_camera, self.camera, wrong)
        for wrong in (None, {}, self.camera):
            self.refuse('camera3d', resolve_camera, self.camera, wrong)
            self.refuse('camera3d', resolve_camera, self.camera, self.optics, overrides=overrides,
                        override_optics=wrong)
            self.refuse('camera3d', resolve_camera, dict(self.optics, extra=wrong), self.optics)


class Export(Refusals):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.camera = fixtures()['camera']

    def test_exported_files_make_a_catalog(self):
        saved = {}
        for document in (fixtures()['optics'], self.camera):
            name = document['id'] + '.json'
            if document is self.camera:
                document['optics'] = saved['optics']
            digest = export_document(document, self.root / name)
            self.assertEqual((self.root / name).read_bytes(), canonical_bytes(document))
            self.assertEqual(hashlib.sha256((self.root / name).read_bytes()).hexdigest(), digest)
            saved[document['id']] = dict(kind=document['kind'], id=document['id'], version=document['version'],
                                         path=name, sha256=digest)
        self.assertEqual(sorted(os.listdir(self.root)), ['camera.json', 'optics.json'])  # Nothing left behind.
        self.assertEqual(load_catalog(self.root, catalog_of([saved['camera']]))['files_checked'], 2)

    def test_nothing_is_replaced(self):
        target = self.root / 'camera.json'
        target.write_bytes(b'mine')
        self.refuse('requires a new path', export_document, self.camera, target)
        self.assertEqual(target.read_bytes(), b'mine')
        (self.root / 'folder').mkdir()
        self.refuse('requires a new path', export_document, self.camera, self.root / 'folder')
        try:
            (self.root / 'link.json').symlink_to(self.root / 'nowhere.json')
        except (OSError, NotImplementedError):
            return  # Windows may not grant the right to make links.
        self.refuse('requires a new path', export_document, self.camera, self.root / 'link.json')
        self.assertFalse((self.root / 'nowhere.json').exists())

    def test_a_file_that_appears_meanwhile_is_kept(self):
        target = self.root / 'camera.json'
        publish = camera3d_catalog._rename_no_replace

        def race(stage, destination):
            target.write_bytes(b'theirs')
            publish(stage, destination)
        with mock.patch('camera3d_catalog._rename_no_replace', race):
            message = self.refuse('requires a new path', export_document, self.camera, target)
        self.assertNotIn(str(self.root), message)
        self.assertEqual(target.read_bytes(), b'theirs')
        self.assertEqual(os.listdir(self.root), ['camera.json'])

    def test_bad_destinations_and_documents(self):
        (self.root / 'file').write_bytes(b'')
        for bad in (None, 5, '', '.', '..', self.root / 'CON.json', self.root / 'a:b.json', self.root / 'name.'):
            with self.subTest(destination=str(bad)):
                self.refuse('camera3d', export_document, self.camera, bad)
        for bad in (self.root / 'none/camera.json', self.root / 'file/camera.json'):
            with self.subTest(destination=bad.name):
                message = self.refuse('cannot export to this folder', export_document, self.camera, bad)
                self.assertNotIn(str(self.root), message)
        for document in (None, {}, dict(self.camera, extra=1), dict(self.camera, kind='camera3d-none')):
            self.refuse('camera3d', export_document, document, self.root / 'camera.json')
        self.assertEqual(os.listdir(self.root), ['file'])

    def test_a_linked_folder_is_followed(self):
        (self.root / 'real').mkdir()
        try:
            (self.root / 'linked').symlink_to(self.root / 'real', target_is_directory=True)
        except (OSError, NotImplementedError):
            return  # Windows may not grant the right to make links.
        export_document(self.camera, self.root / 'linked/camera.json')
        self.assertTrue((self.root / 'real/camera.json').is_file())


if __name__ == '__main__':
    unittest.main()
