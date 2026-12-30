"""Offline contract tests for reproducible Model3D asset archives."""
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

import model3d_archive
from model3d_contracts import validate_contract
from rig_errors import RigError
from test_model3d_contracts import asset_fixture, payload, write_document


class Model3DArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.asset = asset_fixture(self.root, 'mesh')
        self.manifest = write_document(self.root, 'mesh.json', self.asset)
        (self.root / 'unrelated.txt').write_text('outside the manifest closure', encoding='utf-8')

    def pack(self, destination, **kwargs):
        return model3d_archive.pack_asset(self.root / 'mesh.json', destination, root=self.root, **kwargs)

    def test_real_mesh_inventory_and_sibling_exclusion(self):
        destination = self.root / 'out.zip'
        record = self.pack(destination)
        validate_contract(record)
        self.assertEqual(record['kind'], 'model3d-archive')
        self.assertEqual(record['asset']['id'], 'mesh')
        self.assertEqual(record['asset']['version'], '1.0.0')
        self.assertEqual(record['asset']['manifest']['path'], 'mesh.json')
        self.assertEqual(record['subject'], {'id': 'mesh', 'version': '1.0.0'})
        self.assertEqual(record['status'], 'created')
        with zipfile.ZipFile(destination) as archive:
            names = set(archive.namelist())
            self.assertIn('mesh.json', names)
            self.assertIn('mesh.glb', names)
            self.assertNotIn('unrelated.txt', names)
            for item in record['inventory']:
                data = archive.read(item['path'])
                self.assertEqual(len(data), item['bytes'])
                self.assertEqual(hashlib.sha256(data).hexdigest(), item['sha256'])

    def test_fixed_conditions_produce_identical_zip(self):
        first, second = self.root / 'first.zip', self.root / 'second.zip'
        self.pack(first)
        self.pack(second)
        self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_missing_or_changed_manifest_payload_is_rejected(self):
        geometry = self.root / 'mesh.glb'
        original = geometry.read_bytes()
        geometry.unlink()
        with self.assertRaises(RigError):
            self.pack(self.root / 'missing.zip')
        geometry.write_bytes(original + b'changed')
        with self.assertRaises(RigError):
            self.pack(self.root / 'changed.zip')

    def test_archive_budget_exhaustion_does_not_publish(self):
        destination = self.root / 'limited.zip'
        with self.assertRaises(RigError):
            self.pack(destination, max_bytes=1)
        self.assertFalse(destination.exists())

    def test_occupied_destination_is_preserved(self):
        destination = self.root / 'occupied.zip'
        destination.write_bytes(b'keep me')
        with self.assertRaises(FileExistsError):
            self.pack(destination)
        self.assertEqual(destination.read_bytes(), b'keep me')

    def test_module_cli_emits_archive_record(self):
        destination = self.root / 'cli.zip'
        output = io.StringIO()
        with redirect_stdout(output):
            status = model3d_archive.main([
                '--manifest', str(self.root / 'mesh.json'),
                '--root', str(self.root),
                '--destination', str(destination),
            ])
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(output.getvalue())['kind'], 'model3d-archive')

    def test_review_evidence_is_included_and_preserved(self):
        (self.root / 'review.txt').write_text('review evidence', encoding='utf-8')
        review = payload(self.root, 'review.txt', 'text/plain')
        self.asset['files'].append(review)
        self.asset['review']['evidence'] = [review]
        write_document(self.root, 'mesh.json', self.asset)
        destination = self.root / 'reviewed.zip'
        record = self.pack(destination)
        self.assertEqual(record['preserved_reviews'], [review])
        with zipfile.ZipFile(destination) as archive:
            self.assertEqual(archive.read('review.txt'), b'review evidence')

    def test_shared_dependency_closure_is_included_once(self):
        leaf = asset_fixture(self.root, 'leaf')
        leaf_manifest = write_document(self.root, 'leaf.json', leaf)
        middle = asset_fixture(self.root, 'middle')
        middle['dependencies'] = [dict(id='leaf', version='1.0.0', manifest=leaf_manifest)]
        middle_manifest = write_document(self.root, 'middle.json', middle)
        self.asset['dependencies'] = [
            dict(id='leaf', version='1.0.0', manifest=leaf_manifest),
            dict(id='middle', version='1.0.0', manifest=middle_manifest),
        ]
        # Refresh the root manifest with the graph and exact file reference.
        (self.root / 'mesh.json').write_text(json.dumps(self.asset), encoding='utf-8')
        destination = self.root / 'shared.zip'
        record = self.pack(destination)
        validate_contract(record)
        with zipfile.ZipFile(destination) as archive:
            names = archive.namelist()
        self.assertIn('leaf.json', names)
        self.assertIn('middle.json', names)
        self.assertEqual(names.count('leaf.glb'), 1)
        self.assertEqual(names.count('mesh.json'), 1)


if __name__ == '__main__':
    unittest.main()
