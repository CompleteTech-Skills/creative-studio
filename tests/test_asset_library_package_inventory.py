"""Exact bounded package closure inventory across registered library assets."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from asset_library import AssetLibrary, file_record
from asset_library_contracts import seal
from asset_library_package_inventory import inventory
from rig_errors import RigError

ROOT = Path(__file__).resolve().parents[1]


class PackageInventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.library = AssetLibrary(self.root / 'library', create=True)
        self.base = json.loads((ROOT / 'examples/asset-library-foundation/manifest.json').read_text())
        self.sources = {}
        for item in self.base['files']:
            path = self.root / item['path']
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((ROOT / 'examples/asset-library-foundation' / item['path']).read_bytes())
            self.sources[item['path']] = path
        self.asset = self.library.register(self.base, self.sources)

    def assembly(self, identity, version='1.0.0', dependency=None):
        manifest = deepcopy(self.base)
        manifest['identity'].update(id=identity, slug=identity, name=identity.title())
        manifest['version'] = version
        manifest['dependencies'] = [dict(target=dependency or self.asset, purpose='shared mesh',
            required=True, origin='authored', relationship='direct', capabilities=[])]
        return self.library.register(seal(manifest), self.sources)

    def test_shared_dependency_preserves_logical_paths_and_deduplicates_totals(self):
        left = self.assembly('left')
        right = self.assembly('right')
        result = inventory(self.library, [left, right])
        self.assertEqual(len(result['versions']), 3)
        self.assertEqual(result['logical_file_count'], len(result['files']))
        self.assertEqual(result['unique_content_count'], 2)
        self.assertGreater(result['logical_file_count'], result['unique_content_count'])
        self.assertEqual(len({(item['reference']['id'], item['path']) for item in result['files']}),
                         result['logical_file_count'])
        self.assertEqual(result['logical_bytes'], sum(item['bytes'] for item in result['files']))
        self.assertEqual(result['unique_bytes'], sum({item['sha256']: item['bytes'] for item in result['files']}.values()))

    def test_two_versions_of_one_asset_are_both_included(self):
        newer = self.assembly('versioned', '1.0.1')
        older = self.assembly('versioned', '1.0.0')
        result = inventory(self.library, [older, newer])
        selected = [entry['reference'] for entry in result['versions'] if entry['reference']['id'] == 'versioned']
        self.assertEqual({item['version'] for item in selected}, {'1.0.0', '1.0.1'})

    def test_changed_stored_payload_is_rejected_during_inventory(self):
        root = self.assembly('tamper')
        with sqlite3.connect(self.library.database) as db:
            db.execute('UPDATE blobs SET payload=? WHERE sha256=?', (b'changed payload', self.base['files'][0]['sha256']))
        with self.assertRaises(RigError):
            inventory(self.library, [root])

    def test_missing_distribution_evidence_is_reported_without_approval(self):
        manifest = deepcopy(self.base)
        manifest['identity'].update(id='no-evidence', slug='no-evidence', name='No Evidence')
        manifest['publication']['distribution'] = 'restricted'
        manifest['provenance']['source_records'] = []
        no_evidence = self.library.register(seal(manifest), self.sources)
        result = inventory(self.library, [no_evidence])
        self.assertFalse(result['distribution_evidence_complete'])
        self.assertFalse(result['distribution_authorized'])
        self.assertEqual([item['kind'] for item in result['missing_evidence']], ['source_record'])
        self.assertEqual(result['restricted_versions'], [no_evidence])

    def test_aggregate_payload_byte_limit_is_enforced(self):
        root = self.assembly('bounded')
        with self.assertRaises(RigError):
            inventory(self.library, [root], max_bytes=1)
