"""Direct asset library operations and their command line, on real registered files."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stderr, redirect_stdout
from copy import deepcopy
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import types
import unittest
from unittest.mock import patch

import asset_library_operations as operations
import assets
import test_asset_library as fixtures
from asset_library import AssetLibrary
from asset_library_contracts import seal
from asset_library_operations import OPERATIONS, AssetOperations
from asset_library_versions import AssetVersions
from rig_errors import RigError

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'


class OperationCase(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.AssetLibraryTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root, self.library = self.fixture.root, self.fixture.library
        self.owner = AssetOperations(self.library)

    def register(self, version='1.0.0', identity='triangle', **changes):
        manifest = deepcopy(self.fixture.manifest)
        manifest['version'] = version
        manifest['identity']['id'] = identity
        manifest.update(changes)
        return self.library.register(seal(manifest), self.fixture.sources)

    def apply(self, operation, **parameters):
        document = self.owner.execute(operation, parameters, apply=True)
        self.assertTrue(document['applied'])
        return document['result']

    def plan(self, operation, **parameters):
        before = self.state()
        document = self.owner.execute(operation, parameters, dry_run=True)
        self.assertFalse(document['applied'])
        self.assertEqual(self.state(), before, operation + ' changed the library in a dry run')
        return document['result']

    def read(self, operation, **parameters):
        document = self.owner.execute(operation, parameters)
        self.assertFalse(document['applied'])
        return document['result']

    def refused(self, code, operation, options=None, **parameters):
        before = self.state()
        with self.assertRaises(RigError) as caught:
            self.owner.execute(operation, parameters, **({'apply': True} if options is None else options))
        self.assertEqual(caught.exception.report['code'], code)
        self.assertEqual(self.state(), before, f'{operation} changed the library although it was refused')
        return caught.exception.report

    def state(self):
        records = {path.relative_to(self.library.root).as_posix(): path.read_bytes()
                   for path in self.library.root.rglob('*') if path.is_file() and path.suffix != '.sqlite3'}
        with closing(sqlite3.connect(self.library.database)) as db:
            return records, list(db.iterdump())


class OperationTests(OperationCase):
    def test_every_listed_operation_runs(self):
        first, second = self.register(), self.register('1.0.1')
        validation = types.SimpleNamespace(validate_asset=lambda library, reference: dict(checked=reference))
        manifest = seal({**self.fixture.manifest, 'version': '2.0.0'})
        requests = {
            'list': {}, 'show': dict(reference=first), 'files': dict(reference=first),
            'verify': dict(reference=first), 'validate': dict(reference=first), 'library.verify': {},
            'metadata.show': dict(reference=first), 'collections.show': dict(reference=first),
            'version.list': dict(asset_id='triangle'), 'version.state': dict(asset_id='triangle'),
            'version.compare': dict(previous=first, candidate=second), 'storage.stats': {},
            'register': dict(manifest=manifest, sources={k: str(v) for k, v in self.fixture.sources.items()}),
            'metadata.update': dict(reference=first, expected_revision=0, note='n'),
            'tags.add': dict(reference=first, expected_revision=1, tags=['a']),
            'tags.remove': dict(reference=first, expected_revision=2, tags=['a']),
            'collections.set': dict(reference=first, expected_revision=0, collections=['props']),
            'version.promote': [dict(reference=first, expected_revision=0),
                                dict(reference=second, expected_revision=1)],
            'version.rollback': dict(asset_id='triangle', expected_revision=2),
            'storage.gc': dict(plan_sha256=None), 'storage.upgrade': {}, 'storage.recover': {},
        }
        self.assertEqual(set(requests), set(OPERATIONS))
        with patch.dict(sys.modules, asset_library_validation=validation):
            for name, item in OPERATIONS.items():
                steps = requests[name] if isinstance(requests[name], list) else [requests[name]]
                for request in steps:
                    with self.subTest(name):
                        if name == 'storage.gc':
                            request['plan_sha256'] = self.plan(name)['plan_sha256']
                        elif item.changes:
                            self.plan(name, **request)
                        document = self.owner.execute(name, request, apply=item.changes)
                        self.assertEqual((document['operation'], document['applied']), (name, item.changes))
        self.assertEqual(self.read('version.state', asset_id='triangle')['promoted'], first)
        self.assertEqual(self.read('list')['total'], 3)

    def test_capabilities_name_exactly_the_operations_that_exist(self):
        described = operations.capabilities()
        self.assertEqual(set(described['operations']), {*OPERATIONS, 'capabilities', 'library.create'})
        self.assertEqual(set(described['needs_apply']),
                         {'library.create', *(name for name, item in OPERATIONS.items() if item.changes)})
        from doctor import capabilities
        self.assertEqual(capabilities()['asset_library'], described)
        for name in ('version.create', 'project.bind', 'migrate', 'import', 'jobs.run', 'generate', '__init__', None):
            with self.subTest(name=name):
                self.refused('LIBRARY_OPERATIONS_UNAVAILABLE', name)

    def test_discovery_needs_no_optional_package(self):
        code = ("import sys\nfor name in ('numpy','jsonschema','PIL','pygltflib'): sys.modules[name] = None\n"
                "import assets, doctor\nassert assets.main(['capabilities']) == 0\ndoctor.capabilities()\n")
        subprocess.run([sys.executable, '-c', code], check=True, stdout=subprocess.DEVNULL,
                       env={**os.environ, 'PYTHONPATH': str(SCRIPTS)})

    def test_missing_optional_package_is_named(self):
        reference = self.register()
        with patch.dict(sys.modules, asset_library_validation=None):
            report = self.refused('LIBRARY_OPERATIONS_UNAVAILABLE', 'validate', {}, reference=reference)
        self.assertIn('asset_library_validation', report['message'])

    def test_changes_need_apply_and_reads_take_none(self):
        reference = self.register()
        request = dict(reference=reference, expected_revision=0, tags=['a'])
        self.refused('LIBRARY_OPERATIONS_APPLY', 'tags.add', {}, **request)
        self.refused('LIBRARY_OPERATIONS_REQUEST', 'tags.add', dict(apply=True, dry_run=True), **request)
        self.refused('LIBRARY_OPERATIONS_REQUEST', 'tags.add', dict(apply=1), **request)
        self.refused('LIBRARY_OPERATIONS_REQUEST', 'show', dict(apply=True), reference=reference)
        self.refused('LIBRARY_OPERATIONS_REQUEST', 'show', dict(dry_run=True), reference=reference)

    def test_bad_requests_are_refused_before_any_change(self):
        reference = self.register()
        wrong = [('show', {}), ('show', dict(reference='triangle')), ('show', dict(reference=reference, latest=True)),
                 ('show', dict(reference={**reference, 'version': 'latest'})), ('list', dict(limit=0)),
                 ('list', dict(limit=True)), ('list', dict(limit=4097)), ('list', dict(asset_id='../x')),
                 ('version.state', dict(asset_id=7))]
        for operation, request in wrong:
            with self.subTest(operation=operation, request=request):
                self.refused('LIBRARY_OPERATIONS_REQUEST', operation, {}, **request)
        self.assertIn('needs: expected_revision, tags.', self.refused(
            'LIBRARY_OPERATIONS_REQUEST', 'tags.add', reference=reference)['message'])
        edit = dict(reference=reference, expected_revision=0)
        sources = {name: str(path) for name, path in self.fixture.sources.items()}
        new = seal({**self.fixture.manifest, 'version': '2.0.0'})
        changes = [('tags.add', dict(tags=[])), ('tags.add', dict(tags='abc')), ('tags.add', dict(tags=[{}])),
                   ('tags.add', dict(tags=[''])), ('tags.add', dict(tags=['x' * 257])),
                   ('tags.add', dict(tags=[f't{i}' for i in range(129)])), ('tags.add', dict(tags=['\ud800'])),
                   ('tags.add', dict(tags=['a'], expected_revision=0.0)),
                   ('tags.add', dict(tags=['a'], expected_revision=False)),
                   ('tags.add', dict(tags=['a'], expected_revision=-1)), ('tags.remove', dict(tags=['absent'])),
                   ('metadata.update', {}), ('metadata.update', dict(favorite='yes')),
                   ('metadata.update', dict(note='x' * 4097)), ('metadata.update', dict(note=float('nan'))),
                   ('collections.set', dict(collections=['Not An ID'])), ('collections.set', dict(collections=None)),
                   ('collections.set', dict(collections=['a', 'a'])), ('version.promote', dict(reason=''))]
        for operation, request in changes:
            for options in (dict(apply=True), dict(dry_run=True)):
                with self.subTest(operation=operation, request=str(request)[:60], options=options):
                    self.refused('LIBRARY_OPERATIONS_REQUEST', operation, options, **{**edit, **request})
        for request in (dict(manifest={}, sources=sources), dict(manifest={**new, 'version': '3.0.0'}, sources=sources),
                        dict(manifest=new, sources={}), dict(manifest=new, sources=list(sources)),
                        dict(manifest=new, sources=sources, expected_identity_refs=None),
                        dict(manifest=new, sources=sources, expected_identity_refs=['x'])):
            for options in (dict(apply=True), dict(dry_run=True)):
                with self.subTest(options=options):
                    self.refused('LIBRARY_OPERATIONS_REQUEST', 'register', options, **request)
        with patch.object(operations, 'MAX_REQUEST_BYTES', 100):
            self.refused('LIBRARY_OPERATIONS_REQUEST', 'tags.add', **edit, tags=['a'])

    def test_a_manifest_of_the_largest_size_fits_a_request(self):
        self.assertGreaterEqual(operations.MAX_REQUEST_BYTES, operations.MAX_MANIFEST_BYTES + 256 * 2048)

    def test_list_filters_before_it_limits_and_versions_are_in_numeric_order(self):
        for version in ('1.0.0', '10.0.0', '2.0.0'):
            self.register(version)
        other = self.register(identity='zebra')
        listed = self.read('list', asset_id='zebra', limit=1)
        self.assertEqual(listed, dict(total=1, references=[other]))
        self.assertEqual(self.read('list', limit=2)['total'], 4)
        self.assertEqual(len(self.read('list', limit=2)['references']), 2)
        self.assertEqual([item['version'] for item in self.read('version.list', asset_id='triangle')],
                         ['1.0.0', '2.0.0', '10.0.0'])

    def test_tags_and_notes_keep_each_other_and_their_history(self):
        reference = self.register()
        self.apply('metadata.update', reference=reference, expected_revision=0, note='Käse 🧀', favorite=True)
        self.apply('tags.add', reference=reference, expected_revision=1, tags=['b', 'a', 'b'])
        proposed = self.plan('tags.add', reference=reference, expected_revision=2, tags=['a', 'c'])
        self.assertEqual(self.apply('tags.add', reference=reference, expected_revision=2, tags=['a', 'c']), proposed)
        self.assertEqual(proposed['tags'], ['b', 'a', 'c'])
        self.apply('tags.remove', reference=reference, expected_revision=3, tags=['a'])
        self.apply('metadata.update', reference=reference, expected_revision=4, favorite=False)
        shown = AssetOperations(self.library.root).execute('metadata.show', dict(reference=reference))['result']
        self.assertEqual((shown['tags'], shown['note'], shown['favorite'], shown['revision']),
                         (['b', 'c'], 'Käse 🧀', False, 5))
        _, history, _ = self.library.storage.records()
        self.assertEqual(sorted(revision for *_, revision in history), list(range(6)))

    def test_a_change_by_another_process_is_never_overwritten(self):
        reference = self.register()
        request = dict(reference=reference, expected_revision=0)
        for operation, extra in (('tags.add', dict(tags=['mine'])), ('metadata.update', dict(note='mine')),
                                 ('collections.set', dict(collections=['mine']))):
            with self.subTest(operation):
                handles = [AssetOperations(self.library.root) for _ in range(4)]
                barrier = threading.Barrier(len(handles))
                revision = self.read('collections.show' if operation == 'collections.set' else 'metadata.show',
                                     reference=reference)['revision']

                def change(owner):
                    barrier.wait(timeout=10)
                    try:
                        owner.execute(operation, {**request, 'expected_revision': revision, **extra}, apply=True)
                        return 'done'
                    except RigError as exc:
                        return exc.report['code'].rpartition('_')[2]
                with ThreadPoolExecutor(len(handles)) as pool:
                    outcomes = sorted(pool.map(change, handles))
                self.assertEqual(outcomes, ['CONFLICT'] * 3 + ['done'])
        # The other process writes after this one has read the current tags.
        self.apply('metadata.update', reference=reference, expected_revision=2, note='kept')
        read = self.library.annotations
        other = AssetLibrary(self.library.root)

        def read_then_lose(value):
            current = read(value)
            other.update_annotations(value, expected_revision=3, tags=['theirs'], favorite=True, note='theirs')
            return current
        with patch.object(self.library, 'annotations', side_effect=read_then_lose), \
                self.assertRaises(RigError) as caught:
            self.apply('tags.add', reference=reference, expected_revision=3, tags=['lost'])
        self.assertEqual(caught.exception.report['code'], 'LIBRARY_CONFLICT')
        self.assertEqual(self.read('metadata.show', reference=reference)['tags'], ['theirs'])

    def test_stale_revisions_are_refused_in_a_dry_run_too(self):
        reference = self.register()
        for options in (dict(apply=True), dict(dry_run=True)):
            report = self.refused('LIBRARY_OPERATIONS_CONFLICT', 'tags.add', options,
                                  reference=reference, expected_revision=3, tags=['a'])
            self.assertEqual((report['expected'], report['observed']), (3, 0))
        self.refused('LIBRARY_VERSION_CONFLICT', 'collections.set', reference=reference,
                     expected_revision=3, collections=[])
        self.refused('LIBRARY_OPERATIONS_CONFLICT', 'collections.set', dict(dry_run=True),
                     reference=reference, expected_revision=3, collections=[])
        self.refused('LIBRARY_VERSION_CONFLICT', 'version.promote', reference=reference, expected_revision=1)
        self.refused('LIBRARY_OPERATIONS_CONFLICT', 'version.promote', dict(dry_run=True),
                     reference=reference, expected_revision=1)
        self.refused('LIBRARY_VERSION_CONFLICT', 'version.rollback', asset_id='triangle', expected_revision=1)
        self.refused('LIBRARY_OPERATIONS_CONFLICT', 'version.rollback', dict(dry_run=True),
                     asset_id='triangle', expected_revision=1)
        self.refused('LIBRARY_OPERATIONS_CONFLICT', 'version.rollback', dict(dry_run=True),
                     asset_id='triangle', expected_revision=0)

    def test_rollback_plan_names_the_version_that_rollback_selects(self):
        first, second, third = self.register(), self.register('1.0.1'), self.register('1.0.2')
        for revision, reference in enumerate((first, second, third)):
            self.apply('version.promote', reference=reference, expected_revision=revision, reason='Chosen')
        AssetVersions(self.library).deprecate(second, expected_revision=3, reason='Broken')
        self.refused('LIBRARY_OPERATIONS_CONFLICT', 'version.rollback', dict(dry_run=True),
                     asset_id='triangle', expected_revision=3)
        plan = self.plan('version.rollback', asset_id='triangle', expected_revision=4)
        self.assertEqual(plan['reference'], first)
        self.apply('version.rollback', asset_id='triangle', expected_revision=4, reason='Back')
        state = self.read('version.state', asset_id='triangle')
        self.assertEqual((state['promoted'], len(state['history'])), (first, 5))
        self.assertEqual(state['history'][-1]['reason'], 'Back')

    def test_consumer_requirements_reach_the_selection(self):
        reference = self.register()
        consumers = [dict(id='viewer', requirements=dict(formats=['glb']))]
        plan = self.plan('version.promote', reference=reference, expected_revision=0, consumers=consumers)
        self.assertFalse(plan['compatible'])
        self.refused('LIBRARY_VERSION_COMPATIBILITY', 'version.promote', reference=reference,
                     expected_revision=0, consumers=consumers)

    def test_register_can_require_the_history_that_was_seen(self):
        first = self.register()
        sources = {name: str(path) for name, path in self.fixture.sources.items()}
        manifest = seal({**self.fixture.manifest, 'version': '1.1.0'})
        self.refused('LIBRARY_CONFLICT', 'register', manifest=manifest, sources=sources, expected_identity_refs=[])
        reference = self.plan('register', manifest=manifest, sources=sources, expected_identity_refs=[first])
        self.assertEqual(self.apply('register', manifest=manifest, sources=sources,
                                    expected_identity_refs=[first]), reference)
        self.refused('LIBRARY_IMMUTABLE', 'register', manifest=manifest, sources=sources)

    def test_verify_reports_each_damaged_version_and_reads_shared_content_once(self):
        first = self.register()
        target = dict(target=first, purpose='base', required=True, origin='authored',
                      relationship='direct', capabilities=[])
        self.register(identity='user0', dependencies=[target])
        self.register(identity='user1', provenance={**self.fixture.manifest['provenance'], 'parents': [first]})
        self.register(identity='user2', metadata={**self.fixture.manifest['metadata'], 'style_refs': [first]})
        with patch.object(self.library, '_verify_payloads', wraps=self.library._verify_payloads) as check:
            self.assertEqual(self.read('library.verify'), dict(versions=4, verified=True))
        self.assertEqual(check.call_count, 4)
        with closing(sqlite3.connect(self.library.database)) as db, db:
            db.execute('DELETE FROM versions WHERE id=?', ('triangle',))
        report = self.refused('LIBRARY_OPERATIONS_DAMAGED', 'library.verify', {})
        self.assertEqual([item['reference']['id'] for item in report['observed']], ['user0', 'user1', 'user2'])
        self.assertEqual({item['code'] for item in report['observed']}, {'LIBRARY_OPERATIONS_MISSING'})
        self.apply('storage.recover')
        self.assertTrue(self.read('library.verify')['verified'])
        payload = next((self.library.root / 'records' / 'blobs').iterdir())
        payload.write_bytes(b'damage')
        report = self.refused('LIBRARY_OPERATIONS_DAMAGED', 'library.verify', {})
        self.assertEqual(len(report['observed']), 4)
        payload.unlink()
        with patch.object(operations, 'MAX_PROBLEMS', 2):
            report = self.refused('LIBRARY_OPERATIONS_DAMAGED', 'library.verify', {})
        self.assertEqual((len(report['observed']), report['message']), (2, '4 of 4 versions failed.'))
        self.assertIn(os.strerror(errno.ENOENT), report['observed'][0]['message'])
        self.assertNotIn(str(self.root), json.dumps(report))

    def test_gc_applies_only_the_plan_that_was_seen(self):
        self.register()
        blobs = self.library.root / 'records' / 'blobs'

        def leave(payload):
            path = blobs / hashlib.sha256(payload).hexdigest()
            path.write_bytes(payload)
            path.chmod(0o600)
            return path
        stray = leave(b'left by a stopped registration')
        plan = self.plan('storage.gc')
        self.assertEqual([item['sha256'] for item in plan['candidates']], [stray.name])
        second = leave(b'appeared later')
        for digest in (None, plan['plan_sha256']):
            self.refused('LIBRARY_OPERATIONS_CONFLICT', 'storage.gc',
                         **({} if digest is None else dict(plan_sha256=digest)))
        plan = self.plan('storage.gc')
        self.assertEqual(self.apply('storage.gc', plan_sha256=plan['plan_sha256'])['deleted'], 2)
        self.assertFalse(stray.exists() or second.exists())
        self.assertTrue(self.read('library.verify')['verified'])

    if os.name == 'posix':  # Creating links needs a privilege on Windows.
        def test_linked_folders_lead_to_the_library_and_its_sources(self):
            link = self.root / 'link'
            link.symlink_to(self.root, target_is_directory=True)
            owner = AssetOperations(link / 'library')
            self.assertEqual(owner.library.root, self.library.root)
            sources = {name: str(link / path.name) for name, path in self.fixture.sources.items()}
            owner.execute('register', dict(manifest=self.fixture.manifest, sources=sources), apply=True)
            self.assertEqual(self.read('list')['total'], 1)
            # A link in place of the library or of a file is still refused.
            (self.root / 'alias').symlink_to(self.library.root, target_is_directory=True)
            with self.assertRaises(RigError) as caught:
                AssetOperations(self.root / 'alias')
            self.assertEqual(caught.exception.report['code'], 'LIBRARY_ROOT')
            mesh = self.root / 'alias.obj'
            mesh.symlink_to(self.fixture.mesh)
            manifest = seal({**self.fixture.manifest, 'version': '2.0.0'})
            self.refused('LIBRARY_SYMLINK', 'register', manifest=manifest,
                         sources={**sources, 'mesh/triangle.obj': str(mesh)})

    def test_unusual_and_unusable_paths(self):
        for name in ('spaces and ümläut', "quote'\"", '-dash', 'line\nbreak'):
            if os.name == 'nt' and set(name) & set('"\n'):
                continue
            with self.subTest(name=name):
                created = operations.create_library(self.root / name, apply=True)
                self.assertTrue(created['applied'])
                self.assertEqual(AssetOperations(self.root / name).execute('list')['result']['total'], 0)
        for path in ('', 'null\0byte', None, 7, self.root / 'absent' / 'library', self.library.root):
            with self.subTest(path=path), self.assertRaises(RigError) as caught:
                operations.create_library(path, apply=True)
            self.assertEqual(caught.exception.report['code'], 'LIBRARY_OPERATIONS_PATH')
            self.assertNotIn(str(self.root), json.dumps(caught.exception.report))
            self.assertIsNone(caught.exception.__cause__)
        self.assertEqual(operations.local_path(self.library.root / '..'), self.root)


class CommandLineTests(OperationCase):
    def command(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = assets.main([str(argument) for argument in arguments])
        text = out.getvalue() + err.getvalue()
        self.assertEqual(bool(out.getvalue()), code == 0)
        self.assertNotIn(str(self.root), text)
        return code, json.loads(text)

    def exact(self, reference):
        return ['--library', self.library.root, '--asset', reference['id'], '--version', reference['version'],
                '--sha256', reference['sha256']]

    def test_every_operation_has_a_command_with_help(self):
        commands = [name.split('.') for name in operations.capabilities()['operations']]
        for words in [[], *commands, *([group] for group in assets.GROUPS)]:
            out = io.StringIO()
            with self.subTest(words), redirect_stdout(out), self.assertRaises(SystemExit) as caught:
                assets.parser().parse_args([*words, '--help'])
            self.assertEqual(caught.exception.code, 0)
            self.assertIn('usage: assets', out.getvalue())
        from_file = {'manifest', 'sources', 'expected_identity_refs', 'consumers', 'previous', 'candidate'}
        fields = {field for item in OPERATIONS.values() for field in (*item.required, *item.optional)}
        self.assertEqual(fields - assets.FLAGS.keys() - {'reference'}, from_file)

    def test_a_working_session(self):
        library = self.root / 'new library'
        self.assertEqual(self.command('library', 'create', '--library', library, '--dry-run')[0], 0)
        self.assertFalse(library.exists())
        code, document = self.command('library', 'create', '--library', library, '--apply')
        self.assertEqual((code, document['ok'], document['applied']), (0, True, True))
        request = self.root / 'register.json'
        request.write_text(json.dumps(dict(manifest=self.fixture.manifest, sources={
            name: str(path) for name, path in self.fixture.sources.items()})), encoding='utf-8')
        code, document = self.command('register', '--library', library, '--request', request, '--apply')
        self.assertEqual(code, 0)
        self.library = AssetLibrary(library)
        exact = self.exact(document['result'])
        self.assertEqual(self.command('tags', 'add', *exact, '--expected-revision', 0, '--tag', 'red',
                                      '--tag', '-hero', '--apply')[0], 2)
        self.assertEqual(self.command('tags', 'add', *exact, '--expected-revision', 0, '--tag', 'red',
                                      '--tag=-hero', '--apply')[0], 0)
        self.assertEqual(self.command('metadata', 'update', *exact, '--expected-revision', 1, '--note', '',
                                      '--favorite', '--apply')[0], 0)
        shown = self.command('metadata', 'show', *exact)[1]['result']
        self.assertEqual((shown['tags'], shown['favorite']), (['red', '-hero'], True))
        self.assertEqual(self.command('collections', 'set', *exact, '--expected-revision', 0,
                                      '--collection', 'props', '--apply')[1]['result']['revision'], 1)
        self.assertEqual(self.command('version', 'promote', *exact, '--expected-revision', 0, '--apply')[0], 0)
        self.assertEqual(self.command('version', 'state', '--library', library, '--asset', 'triangle')[1]
                         ['result']['revision'], 1)
        self.assertEqual(self.command('list', '--library', library, '--limit', 1)[1]['result']['total'], 1)

    def test_exit_status_tells_a_refused_request_from_a_failed_operation(self):
        reference = self.register()
        exact, library = self.exact(reference), ['--library', self.library.root]
        absent = ['--library', self.library.root, '--asset', 'triangle', '--version', '9.0.0', '--sha256', 'f' * 64]
        note = ['metadata', 'update', *exact, '--expected-revision', '0', '--note', 'x']
        array = self.root / 'array.json'
        array.write_text('[]')
        consumers = self.root / 'consumers.json'
        consumers.write_text('{"consumers": [{"id": "viewer"}]}')
        twice = self.root / 'twice.json'
        twice.write_text('{"limit": 1, "limit": 2}')
        both = self.root / 'both.json'
        both.write_text('{"note": "y"}')
        for expected, words in (
                (2, []), (2, ['nonsense']), (2, ['tags']), (2, ['list']), (2, [*note]), (2, [*note, '--app']),
                (2, [*note, '--apply', '--dry-run']), (2, ['show', *exact, '--apply']), (2, ['show', *exact[:-2]]),
                (2, ['show', *exact[:-1], 'F' * 64]), (2, ['list', *library, '--limit', 'x']),
                (2, ['list', *library, '--request', array]), (2, ['list', *library, '--request', twice]),
                (2, ['list', *library, '--request', self.root / 'absent.json']),
                (2, ['list', *library, '--request', self.root / 'absent' / 'x.json']),
                (2, [*note, '--apply', '--request', both]),
                (2, ['version', 'promote', *exact, '--expected-revision', 0, '--request', consumers, '--apply']),
                (2, ['version', 'compare', *library]),
                (1, ['show', *absent]), (1, ['list', '--library', self.root / 'absent']),
                (1, ['list', '--library', self.fixture.mesh]),
                (1, ['metadata', 'update', *exact, '--expected-revision', '4', '--note', 'x', '--apply'])):
            with self.subTest(words=[str(word)[-20:] for word in words]):
                code, document = self.command(*words)
                self.assertEqual((code, document['ok']), (expected, False), document)
                self.assertTrue(document['error']['message'])
        self.assertEqual(self.library.annotations(reference)['revision'], 0)

    def test_failures_show_no_local_path(self):
        self.register()
        request = self.root / 'register.json'
        gone = {name: str(self.root / 'gone.bin') for name in self.fixture.sources}
        manifest = seal({**self.fixture.manifest, 'version': '2.0.0'})
        request.write_text(json.dumps(dict(manifest=manifest, sources=gone)))
        code, document = self.command('register', '--library', self.library.root, '--request', request, '--apply')
        self.assertEqual((code, document['error']['asset']), (1, 'gone.bin'))
        self.assertIn(os.strerror(errno.ENOENT), document['error']['message'])
        (self.library.root / 'records' / 'staging').rmdir()
        self.assertEqual(self.command('storage', 'stats', '--library', self.library.root)[0], 1)
        with self.assertRaises(RigError) as caught:
            AssetOperations(self.root / 'absent')
        self.assertNotIn(str(self.root), caught.exception.report['message'])
        self.library.database.unlink()
        self.assertEqual(self.command('list', '--library', self.library.root)[0], 1)
        with patch('sqlite3.connect', side_effect=sqlite3.OperationalError('unable to open ' + str(self.root))):
            self.library.database.touch(mode=0o600)
            self.assertEqual(self.command('list', '--library', self.library.root)[0], 1)
        # Blank host errors and very long schema messages stay readable.
        blank = RigError('LIBRARY_X', 'A plain message.')
        blank.__cause__ = OSError()
        self.assertEqual(operations.public_report(blank)['message'], 'A plain message.')
        self.assertLess(len(operations.public_report(RigError('LIBRARY_X', 'x' * 5000))['message']), 1100)

    def test_output_is_a_new_file_outside_the_library(self):
        reference = self.register()
        note = ['metadata', 'update', *self.exact(reference), '--expected-revision', '0', '--note', 'ü', '--apply']
        report = self.root / 'report.json'
        report.write_text('keep')
        inside = [self.library.root / 'report.json', self.library.root / 'records' / 'commits' / 'report.json']
        for target in (report, *inside, self.root / 'absent' / 'report.json'):
            with self.subTest(target=target.name):
                self.assertEqual(self.command(*note, '--output', target)[0], 2)
        self.assertEqual(report.read_text(), 'keep')
        self.assertFalse(any(target.exists() for target in inside))
        self.assertEqual(self.library.annotations(reference)['revision'], 0)
        # A failed operation leaves no empty report behind, so the same command can run again.
        target = self.root / 'result.json'
        self.assertEqual(self.command('version', 'state', '--library', self.library.root, '--asset', 'A',
                                      '--output', target)[0], 2)
        self.assertFalse(target.exists())
        code, document = self.command(*note, '--output', target)
        self.assertEqual((code, json.loads(target.read_text(encoding='utf-8'))), (0, document))

    def test_failed_report_says_that_the_change_was_made(self):
        reference = self.register()
        target = self.root / 'result.json'
        dumps = json.dumps

        def full_disk(value, **options):
            if isinstance(value, dict) and value.get('ok'):
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(target))
            return dumps(value, **options)
        with patch('assets.json.dumps', side_effect=full_disk):
            code, document = self.command('metadata', 'update', *self.exact(reference), '--expected-revision', 0,
                                          '--note', 'x', '--apply', '--output', target)
        self.assertEqual((code, document['error']['code']), (1, 'LIBRARY_OPERATIONS_REPORT'))
        self.assertEqual(document['error']['observed']['result']['revision'], 1)
        self.assertEqual(self.library.annotations(reference)['note'], 'x')
        self.assertFalse(target.exists())

    def test_a_killed_change_is_finished_by_recover(self):
        reference = self.register()
        code = ("import os, sys\nimport assets, asset_library_storage as storage\n"
                "append = storage.Storage.append\n"
                "def stop(*values):\n    append(*values)\n    os._exit(79)\n"
                "storage.Storage.append = stop\nassets.main(sys.argv[1:])\n")
        words = ['tags', 'add', *self.exact(reference), '--expected-revision', '0', '--tag', 'kept', '--apply']
        done = subprocess.run([sys.executable, '-c', code, *map(str, words)],
                              env={**os.environ, 'PYTHONPATH': str(SCRIPTS)})
        self.assertEqual(done.returncode, 79)
        code, document = self.command(*words)
        self.assertEqual((code, document['error']['code']), (1, 'LIBRARY_DURABILITY'))
        self.assertEqual(self.command('storage', 'recover', '--library', self.library.root, '--apply')[0], 0)
        shown = self.command('metadata', 'show', *self.exact(reference))[1]['result']
        self.assertEqual((shown['revision'], shown['tags']), (1, ['kept']))

    def test_hatch_delegates_and_output_is_utf8(self):
        reference = self.register()
        self.library.update_annotations(reference, expected_revision=0, tags=['🧀'], favorite=False, note='')
        environment = {**os.environ, 'PYTHONIOENCODING': 'ascii'}
        for script in (['hatch.py', 'assets'], ['assets.py']):
            with self.subTest(script=script):
                done = subprocess.run([sys.executable, SCRIPTS / script[0], *script[1:], 'metadata', 'show',
                                       *map(str, self.exact(reference))], capture_output=True, env=environment)
                self.assertEqual((done.returncode, done.stderr), (0, b''))
                self.assertEqual(json.loads(done.stdout.decode('utf-8'))['result']['tags'], ['🧀'])


if __name__ == '__main__':
    unittest.main()
