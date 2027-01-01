"""Read-only project change feed for exact asset bindings."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from asset_library import AssetLibrary
from asset_library_contracts import seal
from asset_library_versions import AssetVersions, ScopedResolver
from asset_library_notices import project_notices


ROOT = Path(__file__).resolve().parents[1]


class ProjectNoticeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.assets = AssetLibrary(self.root / 'assets', create=True)
        self.projects = AssetLibrary(self.root / 'projects', create=True)
        self.manifest = json.loads((ROOT / 'examples/asset-library-foundation/manifest.json').read_text())
        self.sources = {}
        for item in self.manifest['files']:
            source = self.root / item['path']
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes((ROOT / 'examples/asset-library-foundation' / item['path']).read_bytes())
            self.sources[item['path']] = source
        self.first = self.assets.register(self.manifest, self.sources)
        self.versions = AssetVersions(self.assets)
        self.versions.promote(self.first, expected_revision=0)
        self.resolver = ScopedResolver(
            [('assets', self.assets), ('projects', self.projects)], project_library='projects')

    def binding(self, reference):
        return {'library': 'assets', 'reference': reference}

    def next_version(self):
        manifest = deepcopy(self.manifest)
        manifest['version'] = '1.0.1'
        manifest['metadata']['description'] = 'Updated local description'
        manifest['provenance']['parents'] = [self.first]
        return self.assets.register(seal(manifest), self.sources)

    @staticmethod
    def text(result):
        return json.dumps(result, sort_keys=True).lower()

    def test_shared_slots_projects_lifecycle_rebind_and_repeat(self):
        self.resolver.bind('project_a', 'hero', self.binding(self.first), expected_revision=0)
        self.resolver.bind('project_a', 'prop', self.binding(self.first), expected_revision=1)
        self.resolver.bind('project_b', 'hero', self.binding(self.first), expected_revision=0)
        a0 = project_notices(self.resolver, 'project_a')
        b0 = project_notices(self.resolver, 'project_b')
        self.assertEqual(a0['changes'], [])
        self.assertEqual(b0['changes'], [])

        second = self.next_version()
        self.versions.promote(second, expected_revision=1)
        a1 = project_notices(self.resolver, 'project_a', a0['observation'])
        b1 = project_notices(self.resolver, 'project_b', b0['observation'])
        self.assertIn('promot', self.text(a1))
        for slot in ('hero', 'prop'):
            self.assertIn(slot, self.text(a1))
        self.assertIn('hero', self.text(b1))

        self.versions.rollback('triangle', expected_revision=2)
        a2 = project_notices(self.resolver, 'project_a', a1['observation'])
        self.assertIn('rollback', self.text(a2))
        self.assertIn('prop', self.text(a2))

        self.resolver.bind('project_a', 'hero', self.binding(second), expected_revision=2)
        a3 = project_notices(self.resolver, 'project_a', a2['observation'])
        self.assertIn('binding', self.text(a3))
        self.assertIn('hero', self.text(a3))
        portable = json.loads(json.dumps(a3['observation']))
        repeated = project_notices(self.resolver, 'project_a', portable)
        self.assertEqual(repeated['changes'], [])
        self.assertEqual(repeated['observation'], a3['observation'])

    def test_deprecated_pin_is_reported_without_rebinding(self):
        second = self.next_version()
        self.versions.promote(second, expected_revision=1)
        self.resolver.bind('project_a', 'legacy', self.binding(self.first), expected_revision=0)
        before = project_notices(self.resolver, 'project_a')
        self.versions.deprecate(self.first, expected_revision=2, reason='Retained historical version')
        after = project_notices(self.resolver, 'project_a', before['observation'])
        self.assertIn('deprecat', self.text(after))
        self.assertIn('legacy', self.text(after))
        self.assertEqual(self.resolver.bindings('project_a')['bindings']['legacy']['reference'], self.first)

    def test_shadowing_scope_and_missing_exact_payload_are_visible(self):
        shadow = AssetLibrary(self.root / 'shadow', create=True)
        shadow_ref = shadow.register(self.manifest, self.sources)
        AssetVersions(shadow).promote(shadow_ref, expected_revision=0)
        shadow_resolver = ScopedResolver(
            [('shadow', shadow), ('assets', self.assets), ('projects', self.projects)],
            project_library='projects')
        shadow_resolver.bind('project_a', 'hero', self.binding(self.first), expected_revision=0)
        observed = project_notices(shadow_resolver, 'project_a')
        self.assertIsInstance(observed['unresolved'], list)
        self.assertTrue(observed['unresolved'])
        self.assertIn('shadow', self.text(observed))
        self.assertEqual(observed['observation']['binding_revision'], 0)

        shadow_resolver.libraries.pop('assets')
        missing = project_notices(shadow_resolver, 'project_a', observed['observation'])
        self.assertTrue(missing['unresolved'])
        self.assertIn('unavailable', self.text(missing))

        self.resolver.bind('project_b', 'hero', self.binding(self.first), expected_revision=0)
        with sqlite3.connect(self.assets.database) as db:
            db.execute('DELETE FROM blobs')
        payload_missing = project_notices(self.resolver, 'project_b')
        self.assertTrue(payload_missing['unresolved'])
        self.assertRegex(self.text(payload_missing), 'absent|corrupt')


if __name__ == '__main__':
    unittest.main()
