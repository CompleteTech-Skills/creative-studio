"""Exact payloads and revision-checked lifecycle with canonical storage."""
from contextlib import closing
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from asset_library import INDEX_SCHEMA, AssetLibrary, file_record
from asset_library_contracts import seal
from asset_library_versions import AssetVersions, LegacyMigration, ScopedResolver, compare_manifests
from rig_errors import RigError

ROOT = Path(__file__).resolve().parents[1]


class VersionFixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.library = AssetLibrary(self.root / 'library', create=True)
        self.versions = AssetVersions(self.library)
        self.manifest = json.loads((ROOT / 'examples/asset-library-foundation/manifest.json').read_text())
        self.sources = {}
        for item in self.manifest['files']:
            target = self.root / item['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / 'examples/asset-library-foundation' / item['path']).read_bytes())
            self.sources[item['path']] = target

    def newer(self, previous, version='1.0.1', **changes):
        manifest = deepcopy(self.manifest)
        manifest['version'] = version
        manifest['metadata']['description'] = 'Corrected description'
        manifest['provenance']['parents'] = [previous]
        manifest.update(changes)
        return seal(manifest)


class VersionTests(VersionFixture):
    def initial(self):
        return self.library.register(self.manifest, self.sources)

    def test_register_promote_compare_rollback_preserves_old_bytes(self):
        first = self.initial()
        saved = {name: path.read_bytes() for name, path in self.sources.items()}
        self.versions.promote(first, expected_revision=0)
        mesh_path = 'mesh/triangle.obj'
        changed = self.root / 'changed.obj'
        changed.write_bytes(saved[mesh_path] + b'\n# version 1.0.1\n')
        files = [file_record(changed, mesh_path, file['role']) if file['path'] == mesh_path else file
                 for file in self.manifest['files']]
        provenance = deepcopy(self.manifest['provenance'])
        provenance.update(parents=[first], sources=[file for file in files if file['path'] == mesh_path])
        second = self.library.register(
            self.newer(first, files=files, provenance=provenance), {**self.sources, mesh_path: changed},
        )
        self.assertEqual(self.versions.history('triangle'), [first, second])
        comparison = self.versions.compare(first, second)
        self.assertTrue(comparison['allowed'])
        self.assertEqual(comparison['actual_bump'], 'patch')
        self.assertEqual(comparison['files'], [mesh_path])
        plan = self.versions.promotion_plan(second)
        self.assertFalse(plan['grants_approval'])
        self.assertEqual(plan['previous'], first)
        self.versions.promote(second, expected_revision=1)
        self.assertEqual(self.versions.state('triangle')['promoted'], second)
        self.versions.rollback('triangle', expected_revision=2)
        self.assertEqual(self.versions.state('triangle')['promoted'], first)
        reopened = AssetVersions(AssetLibrary(self.library.root))
        observed = reopened.state('triangle')
        self.assertEqual(observed['promoted'], first)
        self.library.database.unlink()
        AssetLibrary.rebuild_index(self.library.root)
        rebuilt = AssetLibrary(self.library.root)
        self.assertEqual(AssetVersions(rebuilt).state('triangle'), observed)
        self.assertEqual(AssetVersions(rebuilt).history('triangle'), [first, second])
        for name, data in saved.items():
            self.assertEqual(rebuilt.read_file(first, name), data)
        self.assertEqual(rebuilt.read_file(second, mesh_path), changed.read_bytes())

    def test_promotion_rejects_same_name_incompatible_signature(self):
        first = self.initial()
        with self.assertRaisesRegex(RigError, 'requirements'):
            self.versions.promote(first, expected_revision=0, consumers=[dict(id='actor', requirements={'skeleton_signature': ['b' * 64]})])
        self.assertEqual(self.versions.state('triangle')['revision'], 0)
        result = self.versions.promote(first, expected_revision=0, consumers=[dict(id='actor', requirements={'formats': ['obj']})])
        self.assertEqual(result['revision'], 1)

    def test_malformed_consumers_fail_closed(self):
        first = self.initial()
        for consumers in [False, {}, '']:
            with self.assertRaises(RigError): self.versions.promote(first, expected_revision=0, consumers=consumers)
        self.assertEqual(self.versions.state('triangle')['revision'], 0)

    def test_rollback_rejects_concurrent_promotion_during_plan(self):
        first = self.initial()
        self.versions.promote(first, expected_revision=0)
        second = self.library.register(self.newer(first), self.sources)
        self.versions.promote(second, expected_revision=1)
        original = self.versions.promotion_plan
        def racing_plan(reference, **kwargs):
            other = AssetVersions(AssetLibrary(self.library.root))
            other.promote(second, expected_revision=2)
            return original(reference, **kwargs)
        with patch.object(self.versions, 'promotion_plan', side_effect=racing_plan):
            with self.assertRaises(RigError): self.versions.rollback('triangle', expected_revision=2)
        self.assertEqual(self.versions.state('triangle')['revision'], 3)
        self.assertEqual(self.versions.state('triangle')['promoted'], second)

    def test_stale_revisions_and_concurrent_promotions_are_rejected(self):
        first = self.initial()
        second = self.library.register(self.newer(first), self.sources)
        barrier = threading.Barrier(2)
        outcomes = []

        def writer(reference):
            try:
                versions = AssetVersions(AssetLibrary(self.library.root))
                original = versions.promotion_plan

                def plan(*args, **kwargs):
                    observed = original(*args, **kwargs)
                    barrier.wait(timeout=5)
                    return observed

                with patch.object(versions, 'promotion_plan', side_effect=plan):
                    outcomes.append(versions.promote(reference, expected_revision=0))
            except RigError as error:
                outcomes.append(error.report['code'])

        threads = [threading.Thread(target=writer, args=(reference,)) for reference in (first, second)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        errors = [outcome for outcome in outcomes if isinstance(outcome, str)]
        self.assertEqual(errors, ['LIBRARY_CONFLICT'])
        committed = self.versions.state('triangle')
        self.assertEqual(committed['revision'], 1)
        self.assertIn(committed['promoted'], (first, second))
        with self.assertRaises(RigError): self.versions.promote(first, expected_revision=0)

    def test_deprecate_never_removes_payload_or_selects_deprecated(self):
        first = self.initial()
        self.versions.promote(first, expected_revision=0)
        with self.assertRaises(RigError): self.versions.deprecate(first, expected_revision=1, reason='Retire')
        second = self.library.register(self.newer(first), self.sources)
        self.versions.promote(second, expected_revision=1)
        self.versions.deprecate(first, expected_revision=2, reason='Retained historical version')
        self.assertEqual(self.library.resolve(first)['version'], '1.0.0')
        with self.assertRaises(RigError): self.versions.promote(first, expected_revision=3)
        with self.assertRaises(RigError): self.versions.rollback('triangle', expected_revision=3)


    def test_wrong_hash_cannot_compare_promote_or_deprecate(self):
        first = self.initial()
        wrong = {**first, 'sha256': 'f' * 64}
        for operation in (
            lambda: self.versions.compare(first, wrong),
            lambda: self.versions.promotion_plan(wrong),
            lambda: self.versions.promote(wrong, expected_revision=0),
            lambda: self.versions.deprecate(wrong, expected_revision=0, reason='Retire'),
        ):
            with self.assertRaises(RigError):
                operation()
        self.assertEqual(self.versions.state('triangle')['revision'], 0)

    def test_legacy_reads_and_failed_event_append_preserve_registered_assets(self):
        root = self.root / 'legacy'
        root.mkdir(mode=0o700)
        database = root / 'library.sqlite3'
        database.touch(mode=0o600)
        with closing(sqlite3.connect(database)) as db, db:
            db.executescript(INDEX_SCHEMA)
        library = AssetLibrary(root)
        versions = AssetVersions(library)
        first = library.register(self.manifest, self.sources)
        second = library.register(self.newer(first), self.sources)
        self.assertEqual(versions.history('triangle'), [first, second])
        self.assertTrue(versions.compare(first, second)['allowed'])
        self.assertEqual(versions.promotion_plan(first)['expected_revision'], 0)
        with self.assertRaises(RigError) as rejected:
            versions.promote(first, expected_revision=0)
        self.assertEqual(rejected.exception.report['code'], 'LIBRARY_DURABILITY')
        self.assertEqual(versions.state('triangle')['history'], [])
        self.assertEqual(library.read_file(first, 'mesh/triangle.obj'), self.sources['mesh/triangle.obj'].read_bytes())
        self.assertFalse(library.storage_status()['durable'])

    def test_durable_append_split_requires_owner_recovery_before_retry(self):
        first = self.initial()
        append = self.library.storage.append

        def split(record):
            append(record)
            raise OSError('interrupted before index commit')

        with patch.object(self.library.storage, 'append', side_effect=split):
            with self.assertRaisesRegex(OSError, 'interrupted before index commit'):
                self.versions.promote(first, expected_revision=0)
        with self.assertRaises(RigError) as rejected:
            self.versions.promote(first, expected_revision=0)
        self.assertEqual(rejected.exception.report['code'], 'LIBRARY_DURABILITY')
        self.library.recover()
        self.assertEqual(self.versions.state('triangle')['promoted'], first)
        self.assertEqual(self.versions.state('triangle')['revision'], 1)
        with self.assertRaises(RigError) as stale:
            self.versions.promote(first, expected_revision=0)
        self.assertEqual(stale.exception.report['code'], 'LIBRARY_VERSION_CONFLICT')

    def test_underscore_ids_use_valid_durable_stream_names(self):
        self.manifest['identity']['id'] = 'asset_name'
        self.manifest = seal(self.manifest)
        reference = self.initial()
        event = self.versions.promote(reference, expected_revision=0)
        self.assertRegex(event['stream'], r'^asset-version\.[a-f0-9]{64}$')
        self.assertEqual(self.versions.state('asset_name')['promoted'], reference)

    def test_semver_comparison_distinguishes_added_and_removed_capabilities(self):
        first = self.initial()
        compatible = self.newer(first, '1.10.0')
        compatible['compatibility']['renderers'] = ['blender']
        second = self.library.register(seal(compatible), self.sources)
        older = self.library.register(self.newer(first, '1.2.0'), self.sources)
        removed = self.library.register(self.newer(second, '1.11.0'), self.sources)
        self.assertEqual(self.versions.history('triangle'), [first, older, second, removed])
        added = self.versions.compare(first, second)
        self.assertEqual(added['minimum_bump'], 'minor')
        self.assertTrue(added['allowed'])
        breaking = self.versions.compare(second, removed)
        self.assertEqual(breaking['breaking'], ['renderers'])
        self.assertEqual(breaking['minimum_bump'], 'major')
        self.assertFalse(breaking['allowed'])

    def test_replay_rejects_unregistered_exact_event_reference(self):
        first = self.initial()
        wrong = {**first, 'sha256': 'f' * 64}
        document = dict(schema_version=1, operation='promote', reference=wrong,
                        previous=None, reason='Imported historical decision', consumers=[])
        stream = self.versions._stream('triangle')
        self.library.append_event(stream, expected_revision=0, document=document)
        reopened = AssetVersions(AssetLibrary(self.library.root))
        with self.assertRaises(RigError) as rejected:
            reopened.state('triangle')
        self.assertEqual(rejected.exception.report['code'], 'LIBRARY_HASH')

    def test_replay_rejects_invalid_action_and_evidence(self):
        first = self.initial()
        stream = self.versions._stream('triangle')
        document = dict(schema_version=1, reference=first,
                        previous=None, reason='Imported historical decision')
        invalid = [
            dict(operation='rollback', consumers=[]),
            dict(operation='deprecate', consumers=[dict(id='actor', compatible=True, mismatches=[])]),
            dict(operation='promote', consumers=[dict(id='actor', compatible=False, mismatches=['formats'])]),
        ]
        for fields in invalid:
            with self.subTest(fields=fields):
                library = AssetLibrary(self.root / fields['operation'], create=True)
                library.register(self.manifest, self.sources)
                library.append_event(stream, expected_revision=0, document={**document, **fields})
                reopened = AssetVersions(AssetLibrary(library.root))
                with self.assertRaises(RigError) as rejected:
                    reopened.state('triangle')
                self.assertEqual(rejected.exception.report['code'], 'LIBRARY_VERSION_HISTORY')

    def test_collections_preserve_manifest_annotations_and_survive_rebuild(self):
        first = self.initial()
        before = self.library.resolve(first)
        payload = self.library.read_file(first, 'mesh/triangle.obj')
        self.assertEqual(self.versions.collections(first), dict(revision=0, collections=[]))
        event = self.versions.set_collections(first, expected_revision=0, collections=['laboratory', 'favorites'])
        self.assertEqual(event['document'], dict(schema_version=1, reference=first,
                                                collections=['favorites', 'laboratory']))
        annotations = self.library.update_annotations(first, expected_revision=0,
                                                       tags=['robot'], favorite=True, note='Preserve source')
        with self.assertRaises(RigError) as stale:
            self.versions.set_collections(first, expected_revision=0, collections=[])
        self.assertEqual(stale.exception.report['code'], 'LIBRARY_VERSION_CONFLICT')
        reopened = AssetVersions(AssetLibrary(self.library.root))
        self.assertEqual(reopened.collections(first), dict(revision=1, collections=['favorites', 'laboratory']))
        self.assertEqual(self.library.events(event['stream']), [event])
        self.library.database.unlink()
        AssetLibrary.rebuild_index(self.library.root)
        rebuilt = AssetLibrary(self.library.root)
        self.assertEqual(AssetVersions(rebuilt).collections(first), reopened.collections(first))
        self.assertEqual(rebuilt.resolve(first), before)
        self.assertEqual(rebuilt.annotations(first), annotations)
        self.assertEqual(rebuilt.read_file(first, 'mesh/triangle.obj'), payload)
        self.assertEqual(AssetVersions(rebuilt).state(first['id'])['revision'], 0)

    def test_collection_writers_race_at_canonical_event_cas(self):
        first = self.initial()
        barrier = threading.Barrier(2)
        outcomes = []

        def writer(collection):
            try:
                versions = AssetVersions(AssetLibrary(self.library.root))
                original = versions.collections

                def snapshot(reference):
                    observed = original(reference)
                    barrier.wait(timeout=5)
                    return observed

                with patch.object(versions, 'collections', side_effect=snapshot):
                    outcomes.append(versions.set_collections(first, expected_revision=0, collections=[collection]))
            except Exception as error:
                outcomes.append(error.report['code'] if isinstance(error, RigError) else type(error).__name__)

        threads = [threading.Thread(target=writer, args=(name,)) for name in ('favorites', 'laboratory')]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(len(outcomes), 2)
        self.assertEqual([value for value in outcomes if isinstance(value, str)], ['LIBRARY_CONFLICT'])
        self.assertEqual(len(self.library.events('asset-collections.' + first['sha256'])), 1)
        state = AssetVersions(AssetLibrary(self.library.root)).collections(first)
        self.assertEqual(state['revision'], 1)
        self.assertIn(state['collections'], (['favorites'], ['laboratory']))

    def test_collection_admission_rejects_invalid_values_and_exact_references(self):
        first = self.initial()
        for values in (False, {}, ['favorites'] * 2, ['bad name'], [1], ['x'] * 129):
            with self.subTest(values=values), self.assertRaises(RigError):
                self.versions.set_collections(first, expected_revision=0, collections=values)
        with self.assertRaises(RigError):
            self.versions.set_collections(first, expected_revision=True, collections=[])
        wrong = {**first, 'sha256': 'f' * 64}
        with self.assertRaises(RigError):
            self.versions.collections(wrong)
        with self.assertRaises(RigError):
            self.versions.set_collections(wrong, expected_revision=0, collections=[])
        self.assertEqual(self.library.events('asset-collections.' + first['sha256']), [])

    def test_collection_replay_rejects_malformed_canonical_documents(self):
        first = self.initial()
        document = dict(schema_version=1, reference=first, collections=['favorites'])
        invalid = [
            {**document, 'schema_version': True}, {**document, 'unexpected': None},
            {**document, 'reference': {**first, 'sha256': 'f' * 64}},
            {**document, 'collections': ['favorites', 'favorites']},
            {**document, 'collections': ['bad name']},
        ]
        for index, candidate in enumerate(invalid):
            with self.subTest(index=index):
                library = AssetLibrary(self.root / ('collections-' + str(index)), create=True)
                library.register(self.manifest, self.sources)
                library.append_event('asset-collections.' + first['sha256'],
                                     expected_revision=0, document=candidate)
                with self.assertRaises(RigError):
                    AssetVersions(AssetLibrary(library.root)).collections(first)

    def test_collection_interrupted_append_requires_canonical_recovery(self):
        first = self.initial()
        append = self.library.storage.append

        def split(record):
            append(record)
            raise OSError('interrupted collection index commit')

        with patch.object(self.library.storage, 'append', side_effect=split):
            with self.assertRaises(OSError):
                self.versions.set_collections(first, expected_revision=0, collections=['favorites'])
        with self.assertRaises(RigError) as rejected:
            self.versions.collections(first)
        self.assertEqual(rejected.exception.report['code'], 'LIBRARY_DURABILITY')
        self.library.recover()
        self.assertEqual(AssetVersions(AssetLibrary(self.library.root)).collections(first),
                         dict(revision=1, collections=['favorites']))
        with self.assertRaises(RigError):
            self.versions.set_collections(first, expected_revision=0, collections=[])


class CheckedVersionTests(VersionFixture):
    def initial(self):
        return self.versions.create(self.manifest, self.sources)

    def test_create_promote_compare_rollback_preserves_old_bytes(self):
        first = self.initial()
        saved = {name: path.read_bytes() for name, path in self.sources.items()}
        self.versions.promote(first, expected_revision=0)
        second = self.versions.create(self.newer(first), self.sources, previous=first)
        comparison = self.versions.compare(first, second)
        self.assertTrue(comparison['allowed']); self.assertEqual(comparison['actual_bump'], 'patch')
        plan = self.versions.promotion_plan(second)
        self.assertFalse(plan['grants_approval']); self.assertEqual(plan['previous'], first)
        self.versions.promote(second, expected_revision=1)
        self.assertEqual(self.versions.state('triangle')['promoted'], second)
        self.versions.rollback('triangle', expected_revision=2)
        self.assertEqual(self.versions.state('triangle')['promoted'], first)
        reopened = AssetVersions(AssetLibrary(self.library.root))
        self.assertEqual(reopened.state('triangle')['promoted'], first)
        for name, data in saved.items(): self.assertEqual(self.library.read_file(first, name), data)

    def test_duplicate_version_and_missing_parent_fail(self):
        first = self.initial()
        changed = deepcopy(self.manifest); changed['metadata']['description'] = 'Changed under old version'
        with self.assertRaises(RigError): self.versions.create(seal(changed), self.sources, previous=first)
        with self.assertRaises(RigError): self.versions.create(self.newer(first), self.sources)
        no_parent = self.newer(first); no_parent['provenance']['parents'] = []
        with self.assertRaisesRegex(RigError, 'parent'): self.versions.create(seal(no_parent), self.sources, previous=first)

    def test_breaking_actual_signature_requires_major_not_semver_label(self):
        first = self.initial()
        changed = self.newer(first, '1.0.1')
        changed['compatibility']['skeleton_signature'] = ['a' * 64]
        changed = seal(changed)
        self.assertEqual(compare_manifests(self.manifest, changed)['minimum_bump'], 'major')
        with self.assertRaisesRegex(RigError, 'increment'): self.versions.create(changed, self.sources, previous=first)
        changed['version'] = '2.0.0'
        self.versions.create(seal(changed), self.sources, previous=first)

    def test_making_a_required_file_optional_requires_major(self):
        path = 'mesh/second.obj'
        self.sources[path] = self.sources['mesh/triangle.obj']
        self.manifest['files'].append(file_record(self.sources[path], path, 'geometry'))
        self.manifest['publication']['inventory'].append(path)
        self.manifest = seal(self.manifest)
        first = self.initial()
        changed = self.newer(first)
        changed['files'][-1]['required'] = False
        for version in ('1.0.1', '1.1.0'):
            with self.subTest(version=version):
                changed['version'] = version
                with self.assertRaisesRegex(RigError, 'increment'):
                    self.versions.create(seal(changed), self.sources, previous=first)
        self.assertEqual(self.versions.history('triangle'), [first])
        changed['version'] = '2.0.0'
        second = self.versions.create(seal(changed), self.sources, previous=first)
        comparison = self.versions.compare(first, second)
        self.assertEqual(comparison['files'], [path])
        self.assertEqual(comparison['breaking'], ['required-file-removal'])
        self.assertEqual(comparison['minimum_bump'], 'major')

    def test_added_capabilities_require_minor_and_lost_capabilities_major(self):
        first = self.initial(); change = self.newer(first)
        change['compatibility']['renderers'] = ['blender']
        with self.assertRaises(RigError): self.versions.create(seal(change), self.sources, previous=first)
        change['version'] = '1.1.0'; second = self.versions.create(seal(change), self.sources, previous=first)
        removal = deepcopy(change); removal['version'] = '1.2.0'; removal['compatibility']['renderers'] = []
        removal['provenance']['parents'] = [second]
        self.assertEqual(compare_manifests(seal(change), seal(removal))['minimum_bump'], 'major')

    def test_attribution_restrictions_cannot_silently_broaden(self):
        first = self.initial()
        for field, value in [('license', 'Unknown'), ('author', 'Other'), ('allowed_uses', ['test', 'redistribute'])]:
            with self.subTest(field=field):
                changed = self.newer(first); changed['metadata'][field] = value
                with self.assertRaises(RigError): self.versions.create(seal(changed), self.sources, previous=first)

    def test_promotion_rejects_same_name_incompatible_signature(self):
        first = self.initial()
        with self.assertRaisesRegex(RigError, 'requirements'):
            self.versions.promote(first, expected_revision=0, consumers=[dict(id='actor', requirements={'skeleton_signature': ['b' * 64]})])
        self.assertEqual(self.versions.state('triangle')['revision'], 0)
        result = self.versions.promote(first, expected_revision=0, consumers=[dict(id='actor', requirements={'formats': ['obj']})])
        self.assertEqual(result['revision'], 1)

    def test_malformed_scopes_and_consumers_fail_closed(self):
        first = self.initial()
        for libraries in [[('shared',)], [('shared', self.library, 'extra')]]:
            with self.assertRaises(RigError): ScopedResolver(libraries)
        for consumers in [False, {}, '']:
            with self.assertRaises(RigError): self.versions.promote(first, expected_revision=0, consumers=consumers)
        self.assertEqual(self.versions.state('triangle')['revision'], 0)

    def test_rollback_rejects_concurrent_promotion_during_plan(self):
        first = self.initial(); self.versions.promote(first, expected_revision=0)
        second = self.versions.create(self.newer(first), self.sources, previous=first)
        self.versions.promote(second, expected_revision=1)
        original = self.versions.promotion_plan
        def racing_plan(reference, **kwargs):
            other = AssetVersions(AssetLibrary(self.library.root))
            other.promote(second, expected_revision=2)
            return original(reference, **kwargs)
        with patch.object(self.versions, 'promotion_plan', side_effect=racing_plan):
            with self.assertRaises(RigError): self.versions.rollback('triangle', expected_revision=2)
        self.assertEqual(self.versions.state('triangle')['revision'], 3)
        self.assertEqual(self.versions.state('triangle')['promoted'], second)

    def test_valid_underscore_ids_have_durable_lifecycle_and_project_bindings(self):
        self.manifest['identity']['id'] = 'asset_name'; self.manifest = seal(self.manifest)
        reference = self.initial(); self.versions.promote(reference, expected_revision=0)
        local = AssetLibrary(self.root / 'project', create=True)
        resolver = ScopedResolver([('project', local), ('shared', self.library)], project_library='project')
        binding = resolver.select('asset_name')
        resolver.bind('project_name', 'actor', binding, expected_revision=0)
        self.assertEqual(resolver.bindings('project_name')['bindings']['actor'], binding)
        self.assertEqual(self.versions.state('asset_name')['promoted'], reference)

    def test_concurrent_first_versions_cannot_bypass_parent_and_attribution(self):
        barrier = threading.Barrier(2); outcomes = []
        def writer(version, author):
            versions = AssetVersions(AssetLibrary(self.library.root))
            initial_history = versions.history
            def synchronized_history(asset_id):
                result = initial_history(asset_id)
                barrier.wait()
                return result
            manifest = deepcopy(self.manifest)
            manifest['version'] = version; manifest['metadata']['author'] = author
            try:
                with patch.object(versions, 'history', side_effect=synchronized_history):
                    versions.create(seal(manifest), self.sources)
                outcomes.append('ok')
            except RigError: outcomes.append('conflict')
        threads = [threading.Thread(target=writer, args=('1.0.0', 'Alice')),
                   threading.Thread(target=writer, args=('2.0.0', 'Bob'))]
        for thread in threads: thread.start()
        for thread in threads: thread.join()
        self.assertCountEqual(outcomes, ['ok', 'conflict'])
        self.assertEqual(len(self.versions.history('triangle')), 1)

    def test_direct_registry_writer_invalidates_lifecycle_snapshot(self):
        original = self.versions.history
        def changed_history(asset_id):
            result = original(asset_id)
            other = AssetLibrary(self.library.root)
            concurrent = deepcopy(self.manifest)
            concurrent['version'] = '2.0.0'; concurrent['metadata']['author'] = 'Other author'
            other.register(seal(concurrent), self.sources)
            return result
        with patch.object(self.versions, 'history', side_effect=changed_history):
            with self.assertRaises(RigError): self.versions.create(self.manifest, self.sources)
        self.assertEqual([r['version'] for r in original('triangle')], ['2.0.0'])

    def test_stale_revisions_and_concurrent_promotions_are_rejected(self):
        first = self.initial(); barrier = threading.Barrier(2); outcomes = []
        def writer():
            try:
                barrier.wait(); AssetVersions(AssetLibrary(self.library.root)).promote(first, expected_revision=0)
                outcomes.append('ok')
            except RigError: outcomes.append('conflict')
        threads = [threading.Thread(target=writer) for _ in range(2)]
        for thread in threads: thread.start()
        for thread in threads: thread.join()
        self.assertCountEqual(outcomes, ['ok', 'conflict'])
        with self.assertRaises(RigError): self.versions.promote(first, expected_revision=0)

    def test_deprecate_never_removes_payload_or_selects_deprecated(self):
        first = self.initial(); self.versions.promote(first, expected_revision=0)
        with self.assertRaises(RigError): self.versions.deprecate(first, expected_revision=1, reason='Retire')
        second = self.versions.create(self.newer(first), self.sources, previous=first)
        self.versions.promote(second, expected_revision=1)
        self.versions.deprecate(first, expected_revision=2, reason='Retained historical version')
        self.assertEqual(self.library.resolve(first)['version'], '1.0.0')
        with self.assertRaises(RigError): self.versions.promote(first, expected_revision=3)
        with self.assertRaises(RigError): self.versions.rollback('triangle', expected_revision=3)

    def test_collections_and_existing_annotation_cas_leave_manifest_unchanged(self):
        first = self.initial(); before = self.library.resolve(first)
        self.versions.set_collections(first, expected_revision=0, collections=['favorites', 'laboratory'])
        self.library.update_annotations(first, expected_revision=0, tags=['robot'], favorite=True, note='Preserve source')
        self.assertEqual(self.versions.collections(first), dict(revision=1, collections=['favorites', 'laboratory']))
        with self.assertRaises(RigError): self.versions.set_collections(first, expected_revision=0, collections=[])
        self.assertEqual(self.library.resolve(first), before)

    def test_deprecation_blocks_exact_selection_and_new_pins_but_keeps_saved_pins(self):
        first = self.initial()
        fallback = AssetLibrary(self.root / 'fallback', create=True)
        self.assertEqual(fallback.register(self.manifest, self.sources), first)
        resolver = ScopedResolver([('local', self.library), ('fallback', fallback)], project_library='local')
        self.versions.promote(first, expected_revision=0)
        binding = resolver.select('triangle', reference=first)
        resolver.bind('film', 'actor', binding, expected_revision=0)
        second = self.versions.create(self.newer(first), self.sources, previous=first)
        self.versions.promote(second, expected_revision=1)
        self.versions.deprecate(first, expected_revision=2, reason='Retire')

        with self.subTest('no fallback'), self.assertRaisesRegex(RigError, 'Deprecated'):
            resolver.select('triangle', reference=first)
        with self.subTest('cached selection'), self.assertRaisesRegex(RigError, 'Deprecated'):
            resolver.bind('film', 'extra', binding, expected_revision=1)
        self.assertEqual(resolver.select('triangle')['reference'], second)
        saved = resolver.bindings('film')
        self.assertEqual(saved, dict(revision=1, bindings={'actor': binding}))
        self.assertEqual(resolver.load(saved['bindings']['actor'])['version'], '1.0.0')

    def test_bind_rejects_deprecation_during_project_read(self):
        for shared in (True, False):
            with self.subTest(shared=shared):
                source = AssetLibrary(self.root / f'source-{shared}', create=True)
                first = source.register(self.manifest, self.sources)
                other = AssetVersions(AssetLibrary(source.root))
                owner = AssetLibrary(source.root) if shared else self.library
                resolver = ScopedResolver([('source', source), ('project', owner)], project_library='project')
                binding = resolver.select('triangle', reference=first)
                read = resolver.bindings

                def retire_then_read(project):
                    other.deprecate(first, expected_revision=0, reason='Retire')
                    state = read(project)
                    self.assertEqual(state, dict(revision=0, bindings={}))
                    return state

                with patch.object(resolver, 'bindings', side_effect=retire_then_read):
                    with self.assertRaisesRegex(RigError, 'stale'):
                        resolver.bind('film', 'actor', binding, expected_revision=0)
                self.assertEqual(read('film'), dict(revision=0, bindings={}))

    def test_bind_locks_both_stores_in_stable_order_through_publication(self):
        first = self.initial()
        other = AssetLibrary(self.root / 'other', create=True)
        other.register(self.manifest, self.sources)
        orders = []
        begin = AssetLibrary._begin_writer
        for source, owner in [(self.library, other), (other, self.library)]:
            resolver = ScopedResolver([('source', source), ('project', owner)], project_library='project')
            binding = resolver.select('triangle', reference=first)
            order = []
            append = owner.storage.append

            def track(store, db):
                begin(store, db)
                order.append(store.root)

            def check_locks(record):
                for store in (source, owner):
                    with closing(sqlite3.connect(store.database, timeout=0)) as db:
                        with self.assertRaisesRegex(sqlite3.OperationalError, 'locked'):
                            db.execute('BEGIN IMMEDIATE')
                orders.append(order[-2:])
                return append(record)

            with patch.object(AssetLibrary, '_begin_writer', track), patch.object(owner.storage, 'append', check_locks):
                resolver.bind('film', 'actor', binding, expected_revision=0)
        self.assertCountEqual(orders[0], [self.library.root, other.root])
        self.assertEqual(orders[0], orders[1])

    def test_project_pins_survive_shared_latest_changes_and_relocation(self):
        first = self.initial(); self.versions.promote(first, expected_revision=0)
        local = AssetLibrary(self.root / 'project', create=True)
        resolver = ScopedResolver([('project', local), ('shared', self.library)], project_library='project')
        binding = resolver.select('triangle')
        resolver.bind('film', 'actor', binding, expected_revision=0)
        second = self.versions.create(self.newer(first), self.sources, previous=first)
        self.versions.promote(second, expected_revision=1)
        self.assertEqual(resolver.select('triangle')['reference'], second)
        self.assertEqual(resolver.bindings('film')['bindings']['actor']['reference'], first)
        moved = self.root / 'moved-library'; self.library.root.rename(moved)
        reopened = ScopedResolver([('project', local), ('shared', AssetLibrary(moved))], project_library='project')
        self.assertEqual(reopened.load(binding)['version'], '1.0.0')
        self.assertNotIn(str(self.root), json.dumps(reopened.bindings('film')))
        with self.assertRaises(RigError): reopened.bind('film', 'actor', binding, expected_revision=0)

    def test_split_local_registration_blocks_shared_selection(self):
        first = self.initial()
        self.versions.promote(first, expected_revision=0)
        local = AssetLibrary(self.root / 'project', create=True)
        resolver = ScopedResolver([('project', local), ('shared', self.library)])
        self.assertEqual(resolver.select('triangle')['library'], 'shared')
        append = local.storage.append

        def split(record, payloads):
            append(record, payloads)
            raise OSError('interrupted before index commit')

        with patch.object(local.storage, 'append', side_effect=split):
            with self.assertRaisesRegex(OSError, 'interrupted'):
                local.register(self.manifest, self.sources)
        for reference in (None, first):
            with self.subTest(reference=reference), self.assertRaisesRegex(RigError, 'recover'):
                resolver.select('triangle', reference=reference)
        local.recover()
        with self.assertRaisesRegex(RigError, 'no explicit promoted'):
            resolver.select('triangle')
        self.assertEqual(resolver.select('triangle', reference=first)['library'], 'project')

    def test_scope_shadowing_and_missing_pinned_root_fail_closed(self):
        first = self.initial(); self.versions.promote(first, expected_revision=0)
        local = AssetLibrary(self.root / 'project', create=True)
        local.register(self.manifest, self.sources)
        resolver = ScopedResolver([('project', local), ('shared', self.library)])
        with self.assertRaises(RigError): resolver.select('triangle')
        with self.assertRaises(RigError): resolver.load(dict(library='missing', reference=first))

    def test_exact_scope_selection_does_not_fall_through_wrong_hash(self):
        first = self.initial(); wrong = {**first, 'sha256': 'f' * 64}
        with self.assertRaises(RigError): ScopedResolver([('shared', self.library)]).select('triangle', reference=wrong)

    def test_every_lower_release_limits_rights_even_across_major_versions(self):
        self.manifest['metadata']['allowed_uses'].append('publish')
        self.manifest = seal(self.manifest)
        first = self.initial()
        limited = self.newer(first, '1.2.0')
        limited['publication']['distribution'] = 'restricted'
        limited['metadata']['allowed_uses'] = ['test']
        evidence = limited['files'][0]
        limited['provenance']['permissions'] = [evidence]
        limited['provenance']['license_evidence'].append(evidence)
        second = self.versions.create(seal(limited), self.sources, previous=first)
        for parent in (first, second):
            candidate = deepcopy(limited)
            candidate['version'] = '2.0.0'
            candidate['provenance']['parents'] = [parent]
            for section, field in [('publication', 'distribution'), ('metadata', 'allowed_uses'),
                                   ('provenance', 'permissions'), ('provenance', 'license_evidence')]:
                with self.subTest(parent=parent, field=field):
                    changed = deepcopy(candidate)
                    changed[section][field] = self.manifest[section][field]
                    with self.assertRaisesRegex(RigError, r'1\.2\.0'):
                        self.versions.create(seal(changed), self.sources, previous=parent)
        self.versions.create(self.newer(first), self.sources, previous=first)
        self.versions.create(seal(candidate), self.sources, previous=second)

    def test_child_cannot_clear_fixture_by_switching_to_import(self):
        first = self.initial()
        changed = self.newer(first)
        changed['provenance'].update(method='import', fixture=False)
        with self.assertRaisesRegex(RigError, 'fixture'):
            self.versions.create(seal(changed), self.sources, previous=first)
        changed['identity']['id'] = 'another'
        with self.assertRaisesRegex(RigError, 'fixture'):
            self.versions.create(seal(changed), self.sources)

    def test_source_records_follow_bytes_through_renames_and_conflicts(self):
        first = self.initial()
        mesh = self.manifest['files'][0]
        records = [dict(file=mesh, source_uri='local:mesh', original_filename='mesh.obj',
                        acquired_at=self.manifest['identity']['created_at'], author='Artist',
                        copyright_holder=holder) for holder in ('Studio', 'Artist')]
        for index, record in enumerate(records, 1):
            release = self.newer(first, f'1.{index}.0')
            release['provenance']['source_records'] = [record]
            self.library.register(seal(release), self.sources)
        candidate = self.newer(first, '1.2.1')
        with self.assertRaisesRegex(RigError, 'source records'):
            self.versions.create(candidate, self.sources, previous=first)
        candidate['version'] = '2.0.0'
        name = 'mesh/renamed.obj'
        renamed = dict(mesh, path=name)
        candidate['files'][0] = renamed
        candidate['publication']['inventory'][0] = name
        candidate['provenance']['sources'] = [renamed]
        sources = dict(self.sources)
        sources[name] = sources.pop(mesh['path'])
        for record in records:
            candidate['provenance']['source_records'] = [dict(record, file=renamed)]
            with self.assertRaisesRegex(RigError, 'source records'):
                self.versions.create(seal(candidate), sources, previous=first)
        candidate['provenance']['source_records'] = [dict(r, file=renamed) for r in records]
        second = self.versions.create(seal(candidate), sources, previous=first)
        sources[name].write_bytes(sources[name].read_bytes() + b'\n')
        replacement = file_record(sources[name], name, 'geometry')
        candidate['files'][0] = replacement
        candidate['provenance'].update(parents=[second], sources=[replacement], source_records=[])
        candidate['version'] = '2.0.1'
        self.versions.create(seal(candidate), sources, previous=second)

    def test_sibling_interfaces_in_both_insertion_orders(self):
        first = self.initial()
        for major, reverse in [(1, False), (2, True)]:
            for offset, feature in enumerate(('renderer', 'required')):
                line = major + 2 * offset
                earlier = self.newer(first, f'{line}.2.0')
                later = self.newer(first, f'{line}.10.0')
                if feature == 'renderer':
                    earlier['compatibility']['renderers'] = ['blender']
                else:
                    name = 'mesh/extra.obj'
                    earlier['files'].append(dict(earlier['files'][0], path=name))
                    earlier['publication']['inventory'].append(name)
                def insert(value):
                    sources = dict(self.sources)
                    if value is earlier and feature == 'required':
                        sources[name] = sources['mesh/triangle.obj']
                    self.versions.create(seal(value), sources, previous=first)
                with self.subTest(reverse=reverse, feature=feature):
                    insert(later if reverse else earlier)
                    with self.assertRaisesRegex(RigError, 'increment'):
                        insert(earlier if reverse else later)
                    if reverse and feature == 'required':
                        earlier['files'][-1]['required'] = False
                        insert(earlier)

    def test_backport_may_keep_but_not_expand_existing_interface_gap(self):
        self.manifest['compatibility']['renderers'] = ['old']
        self.manifest = seal(self.manifest)
        first = self.initial()
        later = self.newer(first, '1.3.0')
        later['compatibility']['renderers'] = []
        later['metadata']['author'] = 'Different'
        self.library.register(seal(later), self.sources)
        self.versions.create(self.newer(first), self.sources, previous=first)
        earlier = self.newer(first, '1.1.0')
        earlier['compatibility']['renderers'].append('new')
        with self.assertRaisesRegex(RigError, 'increment'):
            self.versions.create(seal(earlier), self.sources, previous=first)

    def test_full_project_replays_slot_changes_after_recovery_and_rebuild(self):
        first = self.initial()
        second = self.versions.create(self.newer(first), self.sources, previous=first)
        def resolver(owner):
            return ScopedResolver([('shared', owner)], project_library='shared')
        project = resolver(self.library)
        binding = dict(library='shared', reference=first)
        event = project.bind('film', 's0', binding, expected_revision=0)
        # Seed the middle of the stream directly to avoid quadratic replay.
        with self.library._connect() as db:
            self.library._begin_writer(db)
            for i in range(1, 1023):
                document = dict(event['document'], slot=f's{i}')
                value = dict(event, revision=i + 1, document=document)
                self.library.storage.append(dict(schema_version=1, kind='event', value=value))
        self.library.recover()
        project.bind('film', 's1023', binding, expected_revision=1023)
        with self.assertRaisesRegex(RigError, 'count'):
            project.bind('film', 'extra', binding, expected_revision=1024)
        replacement = dict(binding, reference=second)
        project.bind('film', 's0', replacement, expected_revision=1024)
        expected = dict(revision=1025, bindings={f's{i}': binding for i in range(1024)})
        expected['bindings']['s0'] = replacement
        self.library.recover()
        self.assertEqual(project.bindings('film'), expected)
        self.library.database.unlink()
        AssetLibrary.rebuild_index(self.library.root)
        self.assertEqual(resolver(AssetLibrary(self.library.root)).bindings('film'), expected)

    def test_binding_deltas_extend_previous_snapshots(self):
        first = self.initial()
        project = ScopedResolver([('shared', self.library)], project_library='shared')
        binding = dict(library='shared', reference=first)
        event = project.bind('film', 'old', binding, expected_revision=0)
        self.library.append_event(event['stream'], expected_revision=1,
                                  document=dict(schema_version=1, bindings={'actor': binding}))
        change = project.bind('film', 'scene', binding, expected_revision=2)
        self.assertEqual(change['document'], dict(schema_version=2, slot='scene', binding=binding))
        self.assertEqual(project.bindings('film')['bindings'], dict(actor=binding, scene=binding))
        self.library.append_event(event['stream'], expected_revision=3,
                                  document=dict(change['document'], schema_version=2.0))
        with self.assertRaises(RigError):
            project.bindings('film')

    def native_package(self, content, kind='legacy-pet', fixture=False):
        source = self.root / 'native.json'
        source.write_bytes(content)
        record = file_record(source, 'native.json')
        manifest = deepcopy(self.manifest)
        manifest['identity']['kind'] = kind
        manifest['files'][0] = record
        manifest['publication']['inventory'][0] = record['path']
        manifest['provenance'].update(method='import', fixture=fixture, sources=[record])
        return seal(manifest), {'native.json': source, 'source/license.txt': self.sources['source/license.txt']}

    def test_native_non_objects_never_select_a_profile_file(self):
        migration = LegacyMigration(self.library)
        for value in (str(ROOT / 'profiles/codex-v1.json'), [], None, ''):
            manifest, sources = self.native_package(json.dumps(value).encode())
            with self.subTest(value=value), patch.object(Path, 'read_text') as read:
                with self.assertRaisesRegex(RigError, 'JSON object'):
                    migration.preview(manifest, sources, native_path='native.json')
                read.assert_not_called()

    def test_native_validation_uses_only_the_hashed_read(self):
        valid = (ROOT / 'profiles/codex-v1.json').read_bytes()
        manifest, sources = self.native_package(b'{}')
        reads = iter([valid, b'{}'])
        def changed(path, *args):
            return next(reads) if path == sources['native.json'] else path.read_bytes()
        with patch('asset_library_versions.read_source_bytes', side_effect=changed):
            with self.assertRaisesRegex(RigError, 'declared migration bytes'):
                LegacyMigration(self.library).preview(manifest, sources, native_path='native.json')

    def test_bom_cannot_hide_native_dependencies(self):
        rig = (ROOT / 'examples/rig-3d/humanoid-retarget/rig.json').read_bytes()
        manifest, sources = self.native_package(b'\xef\xbb\xbf' + rig, 'rig', fixture=True)
        with self.assertRaisesRegex(RigError, 'dependency'):
            LegacyMigration(self.library).preview(manifest, sources, native_path='native.json')

    def add_native_file(self, manifest, sources, record, path):
        manifest['files'].append(record)
        manifest['publication']['inventory'].append(record['path'])
        sources[record['path']] = path
        return seal(manifest)

    def test_migration_retains_non_json_sidecars_with_json_prefixes(self):
        manifest, sources = self.native_package((ROOT / 'profiles/codex-v1.json').read_bytes())
        for name, content in [('license.rtf', br'{\rtf1 License}'), ('notes.ini', b'[notes]\nkey=value')]:
            path = self.root / name
            path.write_bytes(content)
            record = file_record(path, name, 'license' if name.endswith('.rtf') else 'source')
            if record['role'] == 'license':
                manifest['provenance']['license_evidence'].append(record)
            manifest = self.add_native_file(manifest, sources, record, path)
        migration = LegacyMigration(self.library)
        plan = migration.preview(manifest, sources, native_path='native.json')
        ref = migration.apply(plan, sources)['reference']
        for name, path in sources.items():
            self.assertEqual(self.library.read_file(ref, name), path.read_bytes())

        malformed = file_record(path, 'notes.json')
        manifest = self.add_native_file(manifest, sources, malformed, path)
        with self.assertRaisesRegex(RigError, 'Invalid JSON'):
            migration.preview(manifest, sources, native_path='native.json')

    def test_bom_sidecar_dependencies(self):
        profile = (ROOT / 'profiles/codex-v1.json').read_bytes()
        mesh = self.manifest['files'][0]
        migration = LegacyMigration(self.library)
        for name in ('receipt.data', 'receipt.json'):
            manifest, sources = self.native_package(profile)
            receipt = self.root / name
            receipt.write_bytes(json.dumps({'nested': [mesh]}).encode('utf-8-sig'))
            manifest = self.add_native_file(manifest, sources, file_record(receipt, name), receipt)
            with self.subTest(name=name), self.assertRaisesRegex(RigError, 'dependency'):
                migration.preview(manifest, sources, native_path='native.json')
        manifest = self.add_native_file(manifest, sources, mesh, self.sources[mesh['path']])
        plan = migration.preview(manifest, sources, native_path='native.json')
        ref = migration.apply(plan, sources)['reference']
        self.assertEqual(self.library.read_file(ref, receipt.name), receipt.read_bytes())

    def test_bomless_sidecar_dependencies(self):
        profile = (ROOT / 'profiles/codex-v1.json').read_bytes()
        mesh = self.manifest['files'][0]
        migration = LegacyMigration(self.library)
        complete, inventory = self.native_package(profile)
        for encoding in ('utf-16-be', 'utf-16-le', 'utf-32-be', 'utf-32-le'):
            for index, document in enumerate(({'nested': [mesh]}, [mesh])):
                name = f'receipt-{encoding}-{index}.data'
                receipt = self.root / name
                prefix = ' \t\r\n' if index else ''
                receipt.write_bytes((prefix + json.dumps(document)).encode(encoding))
                record = file_record(receipt, name)
                manifest, sources = self.native_package(profile)
                manifest = self.add_native_file(manifest, sources, record, receipt)
                with self.subTest(name=name), self.assertRaisesRegex(RigError, 'dependency'):
                    migration.preview(manifest, sources, native_path='native.json')
                complete = self.add_native_file(complete, inventory, record, receipt)
        complete = self.add_native_file(complete, inventory, mesh, self.sources[mesh['path']])
        plan = migration.preview(complete, inventory, native_path='native.json')
        ref = migration.apply(plan, inventory)['reference']
        for name, path in inventory.items():
            self.assertEqual(self.library.read_file(ref, name), path.read_bytes())

    def roundtrip_package(self, report):
        """Build a native report plus the local file named by its evidence."""
        manifest, sources = self.native_package((ROOT / 'profiles/codex-v1.json').read_bytes())
        artifact = self.root / 'roundtrip.glb'
        artifact.write_bytes(b'local roundtrip bytes')
        evidence = self.root / 'export-report.json'
        evidence.write_text(json.dumps(report), encoding='utf-8')
        manifest = self.add_native_file(
            manifest, sources, file_record(artifact, 'evidence/roundtrip.glb'), artifact)
        manifest = self.add_native_file(
            manifest, sources, file_record(evidence, 'evidence/export-report.json'), evidence)
        return seal(manifest), sources, artifact, evidence

    def test_nested_roundtrip_reference_requires_exact_paired_inventory(self):
        migration = LegacyMigration(self.library)
        digest = hashlib.sha256(b'local roundtrip bytes').hexdigest()
        valid = {'export': {'verification': {'roundtrip_path': 'evidence/roundtrip.glb',
                                             'roundtrip_sha256': digest}}}
        manifest, sources, artifact, evidence = self.roundtrip_package(valid)
        plan = migration.preview(manifest, sources, native_path='native.json')
        ref = migration.apply(plan, sources)['reference']
        reopened = AssetLibrary(self.library.root)
        self.assertEqual(reopened.read_file(ref, 'evidence/roundtrip.glb'), artifact.read_bytes())
        self.assertEqual(reopened.read_file(ref, 'evidence/export-report.json'), evidence.read_bytes())

        cases = [
            ('missing path', {'roundtrip_sha256': digest}),
            ('missing digest', {'roundtrip_path': 'evidence/roundtrip.glb'}),
            ('wrong path', {'roundtrip_path': 'evidence/missing.glb', 'roundtrip_sha256': digest}),
            ('wrong digest', {'roundtrip_path': 'evidence/roundtrip.glb', 'roundtrip_sha256': '0' * 64}),
        ]
        for label, reference in cases:
            bad_manifest, bad_sources, _, _ = self.roundtrip_package({'nested': [reference]})
            before = self.library.list_references()
            with self.subTest(label=label), self.assertRaises(RigError):
                migration.preview(bad_manifest, bad_sources, native_path='native.json')
            self.assertEqual(self.library.list_references(), before)

    def test_roundtrip_pair_is_verified_again_on_apply_and_digest_needs_its_name(self):
        digest = hashlib.sha256(b'local roundtrip bytes').hexdigest()
        migration = LegacyMigration(self.library)
        manifest, sources, _, _ = self.roundtrip_package(
            {'nested': {'roundtrip_path': 'evidence/roundtrip.glb', 'sha256': digest}})
        with self.assertRaises(RigError):
            migration.preview(manifest, sources, native_path='native.json')
        self.assertEqual(self.library.list_references(), [])

        manifest, sources, artifact, _ = self.roundtrip_package(
            {'nested': {'roundtrip_path': 'evidence/roundtrip.glb', 'roundtrip_sha256': digest}})
        plan = migration.preview(manifest, sources, native_path='native.json')
        artifact.write_bytes(b'changed after preview')
        with self.assertRaises(RigError):
            migration.apply(plan, sources)
        self.assertEqual(self.library.list_references(), [])

    def test_native_report_can_omit_optional_roundtrip_verification(self):
        manifest, sources, _, _ = self.roundtrip_package({'export': {'status': 'retained'}})
        migration = LegacyMigration(self.library)
        plan = migration.preview(manifest, sources, native_path='native.json')
        result = migration.apply(plan, sources)
        self.assertEqual(self.library.resolve(result['reference'])['identity']['kind'], 'legacy-pet')

    def test_clip_frame_fixture_markers(self):
        clip = json.loads((ROOT / 'examples/production-pilot/clips/luma-idle.json').read_bytes())
        path = ROOT / 'examples/production-pilot/acquisition/luma/decoded/base.png'
        record = file_record(path, 'frame.png')
        image = dict(path=record['path'], sha256=record['sha256'], size=[1254, 1254],
                     provenance=dict(kind='import', fixture=False, origin='original'))
        frame = dict(start_frame=0, end_frame=1, image=image, pivot=[0, 0], viewpoint=clip['viewpoint'])
        clip['full_frames'] = [frame, dict(deepcopy(frame), start_frame=1, end_frame=2)]
        migration = LegacyMigration(self.library)
        for kind, fixture in [('import', True), ('fixture', False), ('fixture', True)]:
            clip['full_frames'][1]['image']['provenance'].update(kind=kind, fixture=fixture)
            manifest, sources = self.native_package(json.dumps(clip).encode(), 'legacy-clip')
            manifest = self.add_native_file(manifest, sources, record, path)
            with self.subTest(kind=kind, fixture=fixture), self.assertRaisesRegex(RigError, 'fixture'):
                migration.preview(manifest, sources, native_path='native.json')
            self.assertEqual(self.library.list_references(), [])
        manifest['provenance']['fixture'] = True
        plan = migration.preview(seal(manifest), sources, native_path='native.json')
        ref = migration.apply(plan, sources)['reference']
        self.assertTrue(self.library.resolve(ref)['provenance']['fixture'])

    def test_native_fixture_flags_and_rig_origin_are_independent(self):
        rig = json.loads((ROOT / 'examples/rig-3d/humanoid-retarget/rig.json').read_bytes())
        origin = deepcopy(rig)
        origin['source']['fixture'] = False
        rig['source']['origin'] = 'import'
        cast = (ROOT / 'examples/production-pilot/cast.json').read_text(encoding='utf-8')
        cast = json.loads(cast.replace('"fixture": false', '"fixture": true'))
        migration = LegacyMigration(self.library)
        for kind, document in [('rig', rig), ('rig', origin), ('legacy-cast', cast)]:
            manifest, sources = self.native_package(json.dumps(document).encode(), kind)
            with self.subTest(kind=kind), self.assertRaisesRegex(RigError, 'fixture'):
                migration.preview(manifest, sources, native_path='native.json')

    def test_migration_payload_error_names_only_the_source_file(self):
        manifest, sources = self.native_package((ROOT / 'profiles/codex-v1.json').read_bytes())
        migration = LegacyMigration(self.library)
        plan = migration.preview(manifest, sources, native_path='native.json')
        private = self.root / 'private-marker'
        private.mkdir()
        path = private / 'truncated.json'
        path.write_bytes(b'')
        sources['native.json'] = path
        with self.assertRaises(RigError) as caught:
            migration.apply(plan, sources)
        report = caught.exception.report
        self.assertEqual(report['code'], 'LIBRARY_PAYLOAD')
        self.assertEqual(report['asset'], path.name)
        self.assertNotIn(private.name, json.dumps(report))

    def test_missing_and_linked_sources_do_not_disclose_private_paths(self):
        manifest, sources = self.native_package((ROOT / 'profiles/codex-v1.json').read_bytes())
        migration = LegacyMigration(self.library)
        plan = migration.preview(manifest, sources, native_path='native.json')
        private = self.root / 'private-marker'
        private.mkdir()
        path = private / 'input.json'
        broken = dict(sources, **{'native.json': path})
        for linked in (False, True):
            if linked:
                try:
                    path.symlink_to(sources['native.json'])
                except OSError:
                    if sys.platform == 'win32':
                        continue  # Creating symlinks can require special privileges.
                    raise
            for action in (lambda: migration.preview(manifest, broken, native_path='native.json'),
                           lambda: migration.apply(plan, broken)):
                with self.assertRaises(RigError) as caught:
                    action()
                self.assertEqual(caught.exception.report['asset'], path.name)
                self.assertNotIn(private.name, str(caught.exception))
                self.assertNotIn(private.name, json.dumps(caught.exception.report))

    def test_actual_legacy_profile_migration_preserves_bytes_and_native_identity(self):
        profile = self.root / 'profile.json'
        profile.write_bytes((ROOT / 'profiles/codex-v1.json').read_bytes())
        item = file_record(profile, 'source/profile.json', 'source')
        manifest = deepcopy(self.manifest); manifest['identity']['kind'] = 'legacy-pet'
        manifest['compatibility']['coordinate_system'] = 'legacy-2d'
        manifest['compatibility']['formats'] = ['json']; manifest['files'] = [item, self.manifest['files'][1]]
        manifest['provenance']['sources'] = [item]
        manifest['publication']['inventory'] = ['source/profile.json', 'source/license.txt']
        manifest = seal(manifest); sources = {'source/profile.json': profile, 'source/license.txt': self.sources['source/license.txt']}
        migration = LegacyMigration(self.library)
        plan = migration.preview(manifest, sources, native_path='source/profile.json')
        original = profile.read_bytes(); result = migration.apply(plan, sources)
        self.assertFalse(result['production_approved']); self.assertFalse(result['source_mutation'])
        self.assertEqual(profile.read_bytes(), original)
        self.assertEqual(self.library.read_file(result['reference'], 'source/profile.json'), original)
        self.assertEqual(json.loads(original)['id'], 'codex-v1')

    def test_migration_missing_changed_and_unknown_sources_fail_without_registration(self):
        migration = LegacyMigration(self.library)
        with self.assertRaises(RigError): migration.preview(self.manifest, self.sources, native_path='mesh/triangle.obj')
        profile = self.root / 'profile.json'; profile.write_bytes(b'{"schema_version":999}')
        manifest = deepcopy(self.manifest); manifest['identity']['kind'] = 'legacy-pet'
        record = file_record(profile, 'source/profile.json', 'source')
        manifest['files'][0] = record; manifest['provenance']['sources'] = [record]
        manifest['publication']['inventory'][0] = record['path']; manifest = seal(manifest)
        with self.assertRaises((RigError, ValueError)):
            migration.preview(manifest, {record['path']: profile, 'source/license.txt': self.sources['source/license.txt']}, native_path=record['path'])
        self.assertEqual(self.versions.history('triangle'), [])


if __name__ == '__main__': unittest.main()
