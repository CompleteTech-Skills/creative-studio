"""Portable project pins for exact asset library dependency closures."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from asset_library import AssetLibrary
from asset_library_contracts import seal
from asset_library_versions import AssetVersions, ScopedResolver
from asset_library_lockfile import export_lockfile, check_lockfile
from rig_errors import RigError

ROOT = Path(__file__).resolve().parents[1]


class ProjectLockfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.template = json.loads((ROOT / 'examples/asset-library-foundation/manifest.json').read_text())
        self.sources = {}
        for record in self.template['files']:
            path = self.root / record['path']
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((ROOT / 'examples/asset-library-foundation' / record['path']).read_bytes())
            self.sources[record['path']] = path
        self.project = AssetLibrary(self.root / 'project', create=True)
        self.shared = AssetLibrary(self.root / 'shared', create=True)
        self.resolver = ScopedResolver([('project', self.project), ('shared', self.shared)],
                                       project_library='project')

    def manifest(self, asset_id, version='1.0.0', dependencies=None):
        doc = deepcopy(self.template)
        doc['identity']['id'] = asset_id
        doc['identity']['slug'] = asset_id
        doc['identity']['name'] = asset_id
        doc['version'] = version
        doc['dependencies'] = dependencies or []
        return seal(doc)

    def register(self, library, asset_id, version='1.0.0', dependencies=None):
        return library.register(self.manifest(asset_id, version, dependencies), self.sources)

    def bind(self, project_id='film', slot='hero', binding=None):
        binding = binding or self.resolver.select('triangle')
        self.resolver.bind(project_id, slot, binding, expected_revision=0)
        return binding

    def test_output_is_deterministic_portable_and_reopens_after_relocation(self):
        pinned = self.register(self.shared, 'triangle')
        self.shared_versions = AssetVersions(self.shared)
        self.shared_versions.promote(pinned, expected_revision=0)
        self.bind()
        first = export_lockfile(self.resolver, 'film')
        second = export_lockfile(self.resolver, 'film')
        self.assertEqual(first, second)
        self.assertNotIn(str(self.root), json.dumps(first))
        moved = self.root / 'relocated-shared'
        self.shared.root.rename(moved)
        reopened = ScopedResolver([('project', AssetLibrary(self.project.root)),
                                   ('shared', AssetLibrary(moved))], project_library='project')
        self.assertTrue(check_lockfile(reopened, first, 'film')['ok'])

    def test_promoted_update_does_not_replace_existing_pin_and_slot_change_is_rebinding(self):
        first = self.register(self.shared, 'triangle')
        versions = AssetVersions(self.shared)
        versions.promote(first, expected_revision=0)
        binding = self.bind()
        lock = export_lockfile(self.resolver, 'film')
        second = self.register(self.shared, 'triangle', '1.0.1')
        versions.promote(second, expected_revision=1)
        self.assertTrue(check_lockfile(self.resolver, lock, 'film')['ok'])
        self.assertEqual(self.resolver.load(binding)['version'], '1.0.0')
        self.resolver.bind('film', 'hero', self.resolver.select('triangle'), expected_revision=1)
        result = check_lockfile(self.resolver, lock, 'film')
        self.assertFalse(result['ok'])
        self.assertTrue(result['project_rebound'])

    def test_edited_lockfile_and_missing_payload_are_reported(self):
        ref = self.register(self.shared, 'triangle')
        AssetVersions(self.shared).promote(ref, expected_revision=0)
        self.bind()
        lock = export_lockfile(self.resolver, 'film')
        changed = deepcopy(lock)
        changed['nodes'][0]['manifest_sha256'] = '0' * 64
        self.assertFalse(check_lockfile(self.resolver, changed, 'film')['ok'])
        # Payload storage is content addressed; remove a real stored payload.
        manifest = self.shared.resolve(ref)
        content_hash = manifest['files'][0]['sha256']
        blob = self.shared.root / 'records' / 'blobs' / content_hash
        if blob.exists():
            blob.unlink()
        result = check_lockfile(self.resolver, lock, 'film')
        self.assertFalse(result['ok'])
        self.assertEqual(result['status'], 'damaged')

    def test_bindings_for_same_id_in_two_scopes_keep_scope_identity(self):
        project_ref = self.register(self.project, 'triangle')
        shared_ref = self.register(self.shared, 'triangle')
        AssetVersions(self.project).promote(project_ref, expected_revision=0)
        AssetVersions(self.shared).promote(shared_ref, expected_revision=0)
        self.resolver.bind('film', 'local', dict(library='project', reference=project_ref), expected_revision=0)
        self.resolver.bind('film', 'remote', dict(library='shared', reference=shared_ref), expected_revision=1)
        lock = export_lockfile(self.resolver, 'film')
        self.assertTrue(check_lockfile(self.resolver, lock, 'film')['ok'])
        self.assertEqual({item['library'] for item in lock['bindings'].values()}, {'project', 'shared'})


    def test_shared_dependency_is_deduplicated_in_scope_qualified_closure(self):
        common = self.register(self.shared, 'common')
        dep = dict(target=common, purpose='shared fixture dependency', required=True,
                   origin='authored', relationship='direct', capabilities=[])
        left = self.register(self.shared, 'left', dependencies=[dep])
        right = self.register(self.shared, 'right', dependencies=[dep])
        for reference in (common, left, right):
            AssetVersions(self.shared).promote(reference, expected_revision=0) if reference == common else None
        self.resolver.bind('film', 'left', dict(library='shared', reference=left), expected_revision=0)
        self.resolver.bind('film', 'right', dict(library='shared', reference=right), expected_revision=1)
        lock = export_lockfile(self.resolver, 'film')
        self.assertEqual(len(lock['nodes']), 3)
        self.assertEqual(len(lock['edges']), 2)
        self.assertTrue(check_lockfile(self.resolver, lock, 'film')['ok'])

if __name__ == '__main__':
    unittest.main()
