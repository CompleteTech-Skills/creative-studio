"""Exact asset duplication, canonical closure and publication recovery."""
from contextlib import closing, contextmanager
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import traceback
import tempfile
import unittest
from unittest.mock import patch

from asset_library import INDEX_SCHEMA, AssetLibrary
from asset_library_contracts import seal
from asset_library_versions import AssetVersions
from rig_errors import RigError
import test_asset_library_versions as versions_fixture

ROOT = Path(__file__).resolve().parents[1]


class DuplicateTests(unittest.TestCase):
    def setUp(self):
        self.fixture = versions_fixture.VersionTests()
        self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)
        self.library = self.fixture.library
        self.versions = self.fixture.versions
        self.source = self.fixture.initial()

    def identity(self, asset_id='triangle-copy'):
        identity = deepcopy(self.fixture.manifest['identity'])
        identity.update(id=asset_id, slug=asset_id, name='Independent duplicate',
                        created_at='2026-11-13T00:00:00Z')
        return identity

    def test_legacy_duplicate_requires_upgrade_and_survives_index_rebuild(self):
        root = self.fixture.root / 'legacy'
        root.mkdir(mode=0o700)
        database = root / 'library.sqlite3'
        database.touch(mode=0o600)
        with closing(sqlite3.connect(database)) as db, db:
            db.executescript(INDEX_SCHEMA)
        library = AssetLibrary(root)
        versions = AssetVersions(library)
        source = library.register(self.fixture.manifest, self.fixture.sources)
        identity = self.identity()
        with self.assertRaises(RigError) as error:
            versions.duplicate(source, identity=identity)
        self.assertEqual(error.exception.report['code'], 'LIBRARY_DURABILITY')
        self.assertEqual(versions.history(identity['id']), [])
        self.assertFalse(library.storage_status()['durable'])

        AssetLibrary(root).upgrade_storage()
        copy = versions.duplicate(source, identity=identity)
        database.unlink()
        AssetLibrary.rebuild_index(root)
        restored = AssetLibrary(root).resolve(copy)
        self.assertIn(source, restored['provenance']['parents'])
        self.assertEqual(restored['files'], self.fixture.manifest['files'])

    def test_exact_payload_and_required_closure_retain_provenance_without_selection(self):
        dependency = deepcopy(self.fixture.manifest)
        dependency['identity'] = self.identity('dependency')
        dependency = seal(dependency)
        target = self.library.register(dependency, self.fixture.sources)
        source = self.fixture.newer(self.source)
        source['dependencies'] = [dict(target=target, purpose='Retained mesh', required=True,
            origin='authored', relationship='direct', capabilities=[])]
        mesh, evidence = source['files']
        source['metadata']['style_refs'] = [target]
        source['provenance'].update(
            permissions=[evidence], provider=[dict(name='Test provider', receipt=evidence)],
            source_records=[dict(file=mesh, source_uri='local:triangle', original_filename='triangle.obj',
                                 acquired_at=source['identity']['created_at'], author=source['metadata']['author'])],
            edits=['Prepared triangle fixture'],
        )
        source['publication'].update(integration='native-reference', visibility='project-local')
        source['previews'] = [dict(
            type='thumbnail', source_version_sha256=self.source['sha256'], backend='fixture',
            backend_version='1', width=1, height=1, status='generated', file=mesh,
            settings_file=evidence, camera_file=evidence, lighting_file=evidence,
            settings_sha256=evidence['sha256'], camera_sha256=evidence['sha256'], lighting_sha256=evidence['sha256'],
        )]
        source = seal(source)
        reference = self.versions.create(source, self.fixture.sources, previous=self.source)
        self.versions.promote(reference, expected_revision=0)
        self.library.update_annotations(reference, expected_revision=0, tags=['old'], favorite=True, note='Prior review')
        duplicate = self.versions.duplicate(reference, identity=self.identity(), version='2.0.0')
        result = self.library.resolve(duplicate)
        expected = deepcopy(source)
        expected.update(identity=self.identity(), version='2.0.0', previews=[])
        expected['publication'].update(integration='not-exercised', visibility='private')
        expected['provenance']['parents'].append(reference)
        expected['provenance']['edits'].append(
            'Duplicated exact registered payload into a new library identity; native source IDs unchanged.')
        self.assertEqual(result, seal(expected))
        self.assertIsNone(self.versions.state(duplicate['id'])['promoted'])
        self.assertEqual(self.library.annotations(duplicate)['tags'], [])
        self.assertFalse(self.library.annotations(duplicate)['favorite'])
        for record in result['files']:
            original = self.library.read_file(reference, record['path'])
            copied = self.library.read_file(duplicate, record['path'])
            self.assertEqual(copied, original)
            self.assertEqual(hashlib.sha256(copied).hexdigest(), record['sha256'])
        self.assertEqual(self.library.resolve(target), dependency)
        self.assertEqual(self.library.resolve(reference), source)

    def test_duplicate_checks_source_and_parent_twice_regardless_of_file_count(self):
        for count in (2, 8):
            with self.subTest(files=count):
                manifest = deepcopy(self.fixture.manifest)
                manifest['identity'] = self.identity(f'source-{count}')
                manifest['provenance']['parents'] = [self.source]
                sources = self.fixture.sources.copy()
                mesh = manifest['files'][0]
                for index in range(count - len(sources)):
                    path = f'mesh/extra-{index}.obj'
                    manifest['files'].append(dict(mesh, path=path))
                    manifest['publication']['inventory'].append(path)
                    sources[path] = sources[mesh['path']]
                reference = self.library.register(seal(manifest), sources)
                with patch.object(self.library, '_verify_payloads', wraps=self.library._verify_payloads) as verify:
                    copied = self.versions.duplicate(reference, identity=self.identity(f'copy-{count}'))
                # Resolution and registration each visit both versions once.
                checked = [call.args[1]['identity']['id'] for call in verify.call_args_list]
                self.assertCountEqual(checked, [reference['id'], self.source['id']] * 2)
                self.assertEqual(self.library.resolve(copied)['files'], manifest['files'])

    def test_duplicate_retains_rights_from_source_patch_history(self):
        newer = self.fixture.newer(self.source)
        newer['publication']['distribution'] = 'restricted'
        newer = seal(newer)
        restricted = self.versions.create(newer, self.fixture.sources, previous=self.source)
        with self.assertRaises(RigError):
            self.versions.duplicate(self.source, identity=self.identity())
        copied = self.versions.duplicate(restricted, identity=self.identity())
        self.assertEqual(self.library.resolve(copied)['publication']['distribution'], 'restricted')

    def test_skill_links_to_duplicate_attribution_rules(self):
        skill = (ROOT / 'SKILL.md').read_text(encoding='utf-8')
        self.assertLess(len(skill), 15000)
        guide = 'references/asset-library-versions.md'
        self.assertIn(f']({guide}#duplicate-as-a-new-asset)', skill)
        text = (ROOT / guide).read_text(encoding='utf-8')
        section = text.split('## Duplicate as a new asset\n', 1)[1].split('\n## ', 1)[0]
        for field in ('metadata.author', 'metadata.license'):
            self.assertIn(field, section)

    def test_author_correction_blocks_copy_even_when_next_patch_can_be_created(self):
        corrected = self.fixture.newer(self.source)
        corrected['metadata']['author'] = 'Corrected credit'
        self.library.register(seal(corrected), self.fixture.sources)

        with self.assertRaisesRegex(RigError, 'author and license'):
            self.versions.duplicate(self.source, identity=self.identity())
        self.versions.create(self.fixture.newer(self.source, '1.0.2'),
                             self.fixture.sources, previous=self.source)

    def test_license_correction_blocks_copy_only_in_consecutive_patch_history(self):
        for version in ('2.0.0', '1.1.0', '1.0.2'):
            corrected = self.fixture.newer(self.source, version)
            corrected['metadata']['license'] = 'CC-BY-4.0'
            self.library.register(seal(corrected), self.fixture.sources)

        copied = self.versions.duplicate(self.source, identity=self.identity('gap-copy'))
        self.assertEqual(self.library.resolve(copied)['metadata']['license'],
                         self.fixture.manifest['metadata']['license'])
        self.library.register(self.fixture.newer(self.source), self.fixture.sources)
        with self.assertRaisesRegex(RigError, 'author and license'):
            self.versions.duplicate(self.source, identity=self.identity())

    def test_duplicate_checks_consecutive_patches_only_until_first_gap(self):
        restricted = self.fixture.newer(self.source, '1.0.2')
        restricted['publication']['distribution'] = 'restricted'
        self.versions.create(seal(restricted), self.fixture.sources, previous=self.source)

        # A backport to 1.0.1 is still possible.
        copied = self.versions.duplicate(self.source, identity=self.identity('gap-copy'))
        self.assertEqual(self.library.resolve(copied)['publication']['distribution'],
                         self.fixture.manifest['publication']['distribution'])

        self.versions.create(self.fixture.newer(self.source), self.fixture.sources, previous=self.source)
        with self.assertRaisesRegex(RigError, r'Retain restricted distribution from 1\.0\.2'):
            self.versions.duplicate(self.source, identity=self.identity())

    def test_duplicate_keeps_validated_identity_during_history_lookup(self):
        identity = self.identity()
        expected = deepcopy(identity)
        history = self.versions.history

        def change_credit(asset_id):
            if asset_id == self.source['id']:
                identity['attribution'] = 'Someone else'
            return history(asset_id)

        with patch.object(self.versions, 'history', side_effect=change_credit):
            copied = self.versions.duplicate(self.source, identity=identity)
        self.assertEqual(self.library.resolve(copied)['identity'], expected)

    def test_successive_duplicates_keep_exact_parent_chain(self):
        first = self.versions.duplicate(self.source, identity=self.identity('copy-a'))
        second = self.versions.duplicate(first, identity=self.identity('copy-b'))
        provenance = self.library.resolve(second)['provenance']
        self.assertIn(self.source, provenance['parents'])
        self.assertIn(first, provenance['parents'])
        self.assertEqual(len(provenance['edits']), len(set(provenance['edits'])))

    def test_source_history_is_checked_before_cancellable_publication(self):
        newer = self.library.register(self.fixture.newer(self.source), self.fixture.sources)
        candidate = deepcopy(self.fixture.manifest)
        candidate['identity'] = self.identity()
        candidate['provenance']['parents'] = [self.source]
        candidate = seal(candidate)

        def cancel():
            raise InterruptedError('cancel copy')

        def publish(history):
            return self.library.register(candidate, self.fixture.sources, expected_identity_refs=[],
                                         expected_source_refs=history, before_publish=cancel)

        with self.assertRaises(RigError) as stale:
            publish([self.source])
        self.assertEqual(stale.exception.report['code'], 'LIBRARY_CONFLICT')
        with self.assertRaisesRegex(InterruptedError, 'cancel copy'):
            publish([self.source, newer])

        reopened = AssetLibrary(self.library.root)
        self.assertEqual(reopened.identity_references(candidate['identity']['id']), [])
        copied = AssetVersions(reopened).duplicate(self.source, identity=candidate['identity'])
        self.assertIn(self.source, reopened.resolve(copied)['provenance']['parents'])

    def test_source_release_during_staging_conflicts_before_copy_publication(self):
        original = self.library._read_resolved_file
        published = []
        def release_during_read(record):
            if not published:
                newer = self.fixture.newer(self.source)
                newer['publication']['distribution'] = 'restricted'
                published.append(self.versions.create(seal(newer), self.fixture.sources, previous=self.source))
            return original(record)
        with patch.object(self.library, '_read_resolved_file', side_effect=release_during_read):
            with self.assertRaises(RigError) as error:
                self.versions.duplicate(self.source, identity=self.identity())
        self.assertEqual(error.exception.report['code'], 'LIBRARY_CONFLICT')
        self.assertEqual(set(ref['id'] for ref in self.library.list_references()), {self.source['id']})
        self.assertEqual(self.library.resolve(published[0])['publication']['distribution'], 'restricted')

    def test_staging_errors_and_cleanup_are_path_free(self):
        secret = '/private/local/staging/secret'
        factory = tempfile.TemporaryDirectory
        class BadCleanup:
            def __init__(self, **kwargs):
                self.temp = factory(**kwargs)
            def __enter__(self):
                return self.temp.__enter__()
            def __exit__(self, *args):
                self.temp.__exit__(*args)
                raise OSError(secret)
        cases = [
            (patch('asset_library_versions.tempfile.TemporaryDirectory', side_effect=OSError(secret)), 'LIBRARY_VERSION_STAGING'),
            (patch('asset_library_versions.Path.resolve', side_effect=OSError(secret)), 'LIBRARY_VERSION_STAGING'),
            (patch('asset_library_versions.Path.write_bytes', side_effect=OSError(secret)), 'LIBRARY_VERSION_STAGING'),
            (patch('asset_library_versions.tempfile.TemporaryDirectory', BadCleanup), 'LIBRARY_VERSION_CLEANUP'),
        ]
        for mock, code in cases:
            with self.subTest(code=code, mock=mock):
                with mock:
                    try:
                        self.versions.duplicate(self.source, identity=self.identity())
                    except RigError as error:
                        self.assertEqual(error.report['code'], code)
                        self.assertNotIn(secret, str(error.report))
                        self.assertNotIn(secret, traceback.format_exc())
                        if code == 'LIBRARY_VERSION_CLEANUP':
                            self.assertEqual(self.library.resolve(error.report['observed'])['identity']['id'], 'triangle-copy')
                    else:
                        self.fail('Expected staging error')

    def test_owned_staging_uses_canonical_path_through_temporary_root_alias(self):
        target = self.fixture.root / 'physical-temp'
        target.mkdir()
        alias = self.fixture.root / 'alias-temp'
        if os.name == 'nt':
            subprocess.run(['cmd.exe', '/d', '/c', 'mklink', '/J', alias.name, target.name],
                           cwd=self.fixture.root, check=True, capture_output=True, timeout=15)
            self.addCleanup(alias.rmdir)
        else:
            alias.symlink_to(target, target_is_directory=True)
            self.addCleanup(alias.unlink)

        factory = tempfile.TemporaryDirectory

        @contextmanager
        def aliased_directory(**kwargs):
            with factory(dir=alias, **kwargs) as directory:
                staging = Path(directory)
                self.assertEqual(staging.parent, alias)
                self.assertNotEqual(staging, staging.resolve(strict=True))
                self.assertEqual(staging.resolve(strict=True), target / staging.name)
                yield directory

        with patch('asset_library_versions.tempfile.TemporaryDirectory',
                   side_effect=aliased_directory) as create_staging:
            copied = self.versions.duplicate(self.source, identity=self.identity())
        create_staging.assert_called()
        self.assertEqual(self.library.read_file(copied, 'mesh/triangle.obj'),
                         self.library.read_file(self.source, 'mesh/triangle.obj'))

    def test_new_identity_cannot_change_native_kind_or_attribution(self):
        for identity in [self.fixture.manifest['identity'], self.identity() | {'kind': 'rig'},
                         self.identity() | {'subtype': 'other'}, self.identity() | {'attribution': 'Someone else'}]:
            with self.subTest(identity=identity):
                with self.assertRaises(RigError): self.versions.duplicate(self.source, identity=identity)
        self.assertEqual(len(self.library.list_references()), 1)

    def test_existing_or_concurrently_created_identity_cannot_be_overwritten(self):
        identity = self.identity()
        first = self.versions.duplicate(self.source, identity=identity)
        with self.assertRaises(RigError): self.versions.duplicate(self.source, identity=identity, version='3.0.0')
        self.assertEqual(self.library.resolve(first)['version'], '1.0.0')
        barrier = threading.Barrier(2); outcomes = []
        def writer():
            versions = AssetVersions(AssetLibrary(self.library.root))
            original = versions.history
            def history(asset_id):
                result = original(asset_id); barrier.wait(timeout=10); return result
            try:
                with patch.object(versions, 'history', side_effect=history):
                    versions.duplicate(self.source, identity=self.identity('race-copy'))
                outcomes.append('ok')
            except RigError: outcomes.append('conflict')
        threads = [threading.Thread(target=writer) for _ in range(2)]
        for thread in threads: thread.start()
        for thread in threads: thread.join(timeout=20)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertCountEqual(outcomes, ['ok', 'conflict'])

    def test_damaged_required_source_closure_rejects_before_new_publication(self):
        record = self.fixture.manifest['files'][0]
        with self.library._connect() as db:
            self.library._begin_writer(db)
            db.execute('UPDATE blobs SET payload=? WHERE sha256=?', (b'broken', record['sha256']))
        with self.assertRaises(RigError): self.versions.duplicate(self.source, identity=self.identity())
        self.assertEqual(len(self.library.list_references()), 1)

    def test_real_process_exit_after_canonical_commit_recovers_complete_duplicate(self):
        script = '''
import json, os, sys
from asset_library import AssetLibrary
from asset_library_versions import AssetVersions
library = AssetLibrary(sys.argv[1])
original = library.storage.append
def crash(*args, **kwargs):
    original(*args, **kwargs)
    os._exit(23)
library.storage.append = crash
AssetVersions(library).duplicate(json.loads(sys.argv[2]), identity=json.loads(sys.argv[3]))
'''
        temporary = self.fixture.root / 'crash-staging'; temporary.mkdir()
        env = dict(os.environ, TMPDIR=str(temporary), TMP=str(temporary), TEMP=str(temporary))
        env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'scripts'), env.get('PYTHONPATH', '')])
        result = subprocess.run([sys.executable, '-c', script, str(self.library.root),
            json.dumps(self.source), json.dumps(self.identity())], cwd=ROOT, env=env,
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 23, result.stdout + result.stderr)
        reopened = AssetLibrary(self.library.root)
        reopened.recover()
        copied = next(ref for ref in reopened.list_references() if ref['id'] == 'triangle-copy')
        manifest = reopened.resolve(copied)
        self.assertIn(self.source, manifest['provenance']['parents'])
        for item in manifest['files']:
            self.assertEqual(reopened.read_file(copied, item['path']), self.library.read_file(self.source, item['path']))
        with self.assertRaises(RigError): AssetVersions(reopened).duplicate(self.source, identity=self.identity())


if __name__ == '__main__': unittest.main()
