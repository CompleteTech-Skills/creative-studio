"""Portable packaging of validated Director evidence bundles."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import director_contracts as dc
import director_source_archive as source_archive
from rig_errors import RigError


class DirectorSourceArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / 'project'
        self.root.mkdir()
        self.documents = json.loads((ROOT / 'examples/director-contracts/contracts.json').read_text())
        self._copy_closure()
        (self.root / 'unreferenced-sibling.txt').write_bytes(b'keep out')
        self.destination = self.base / 'source.zip'

    def _copy_closure(self):
        """Build only the fixture's declared closure under a temporary root."""
        pending = [ref for doc in self.documents for ref in dc.artifact_references(doc)]
        copied = set()
        while pending:
            ref = pending.pop()
            if ref['path'] not in copied:
                target = self.root / ref['path']
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((ROOT / ref['path']).read_bytes())
                copied.add(ref['path'])
                if ref['kind'] == 'director-inventory':
                    members = json.loads(target.read_text())
                    pending.extend(members)
                pending.extend(ref['dependencies'])

    def test_packages_verified_closure_with_preserved_bytes_and_hash_inventory(self):
        raw_documents = {ref['path']: (self.root / ref['path']).read_bytes()
                         for doc in self.documents for ref in dc.artifact_references(doc)
                         if ref['kind'].startswith('director-') and ref['kind'] != 'director-inventory'}
        manifest = source_archive.pack(self.documents, self.root, self.destination)
        self.assertIsInstance(manifest, dict)
        with zipfile.ZipFile(self.destination) as bundle:
            names = bundle.namelist()
            self.assertIn('director-source-inventory.json', names)
            self.assertNotIn('unreferenced-sibling.txt', names)
            for path, data in raw_documents.items():
                self.assertEqual(bundle.read(path), data)
            inventory = json.loads(bundle.read('director-source-inventory.json'))
            self.assertEqual(inventory, manifest)
            records = inventory['files']
            for record in records:
                data = bundle.read(record['path'])
                self.assertEqual(record['size'], len(data))
                self.assertEqual(record['sha256'], hashlib.sha256(data).hexdigest())
            self.assertTrue(any(r['path'].endswith('evidence.txt') for r in records))
        self.assertEqual(dc.validate_bundle(self.documents, root=self.root), self.documents)

    def test_fixed_settings_produce_identical_archive_bytes(self):
        second = self.base / 'second.zip'
        source_archive.pack(self.documents, self.root, self.destination)
        source_archive.pack(self.documents, self.root, second)
        self.assertEqual(self.destination.read_bytes(), second.read_bytes())

    def test_missing_payload_and_same_size_substitution_are_rejected(self):
        refs = [ref for doc in self.documents for ref in dc.artifact_references(doc)]
        target = self.root / refs[0]['path']
        original = target.read_bytes()
        target.unlink()
        with self.assertRaises((RigError, OSError, ValueError)):
            source_archive.pack(self.documents, self.root, self.destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with self.assertRaises((RigError, OSError, ValueError)):
            source_archive.pack(self.documents, self.root, self.destination)
        self.assertFalse(self.destination.exists())

    def test_conflicting_paths_are_rejected(self):
        changed = deepcopy(self.documents)
        refs = [ref for document in changed for ref in dc.artifact_references(document)]
        pair = next(((left, right) for index, left in enumerate(refs)
                     for right in refs[index + 1:]
                     if (left['artifact_id'], left['semantic_version']) !=
                     (right['artifact_id'], right['semantic_version'])), None)
        self.assertIsNotNone(pair)
        pair[0]['path'] = pair[1]['path']
        with self.assertRaises((RigError, OSError, ValueError)):
            source_archive.pack(changed, self.root, self.destination)
        self.assertFalse(self.destination.exists())

    def test_occupied_destination_is_not_overwritten(self):
        self.destination.write_bytes(b'preexisting')
        with self.assertRaises((FileExistsError, ValueError)):
            source_archive.pack(self.documents, self.root, self.destination)
        self.assertEqual(self.destination.read_bytes(), b'preexisting')

    def test_staging_failure_does_not_publish_partial_archive(self):
        with mock.patch.object(source_archive, '_stage', side_effect=OSError('staging failed')):
            with self.assertRaises(OSError):
                source_archive.pack(self.documents, self.root, self.destination)
        self.assertFalse(self.destination.exists())

    def test_packed_byte_verification_prevents_publication(self):
        real_pack = source_archive.pack_archive

        def corrupt_pack(root, names, destination, archive_format):
            real_pack(root, names, destination, archive_format)
            destination = Path(destination)
            replacement = destination.with_name(destination.name + '.mutated')
            with zipfile.ZipFile(destination) as source, zipfile.ZipFile(replacement, 'w') as target:
                changed = False
                for info in source.infolist():
                    payload = source.read(info.filename)
                    if not changed and info.filename != source_archive.INVENTORY_NAME:
                        payload = payload + b' altered'
                        changed = True
                    target.writestr(info, payload)
            os.replace(replacement, destination)

        with mock.patch.object(source_archive, 'pack_archive', side_effect=corrupt_pack):
            with self.assertRaises((OSError, ValueError, zipfile.BadZipFile)):
                source_archive.pack(self.documents, self.root, self.destination)
        self.assertFalse(self.destination.exists())

    def test_inventory_members_and_shared_nested_dependencies_are_included(self):
        documents = deepcopy(self.documents)

        def reference(artifact_id, path, data, *, dependencies=(), kind='fixture-text'):
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            return {
                'artifact_id': artifact_id,
                'kind': kind,
                'schema_version': 1,
                'semantic_version': '1.0.0',
                'path': path,
                'sha256': hashlib.sha256(data).hexdigest(),
                'byte_size': len(data),
                'media_type': 'application/json' if kind == 'director-inventory' else 'text/plain',
                'provenance_ref': None,
                'fixture': True,
                'dependencies': list(dependencies),
            }

        shared = reference('shared', 'assets/shared.txt', b'shared dependency')
        first = reference('first', 'assets/first.txt', b'first payload', dependencies=[shared])
        second = reference('second', 'assets/second.txt', b'second payload', dependencies=[shared])
        members = [first, second, shared]
        inventory_bytes = (json.dumps(members, separators=(',', ':')) + '\n').encode()
        inventory = reference('inventory', 'assets/inventory.json', inventory_bytes,
                              kind='director-inventory')
        documents[-1]['artifacts'] = [inventory, first, second, shared]

        manifest = source_archive.pack(documents, self.root, self.destination)
        paths = {record['path'] for record in manifest['files']}
        self.assertTrue({'assets/inventory.json', 'assets/first.txt',
                         'assets/second.txt', 'assets/shared.txt'} <= paths)
        with zipfile.ZipFile(self.destination) as bundle:
            self.assertEqual(json.loads(bundle.read('assets/inventory.json')), members)
            self.assertEqual(bundle.read('assets/shared.txt'), b'shared dependency')
