"""Check inventory membership through the public Director bundle validator."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from director_contracts import validate_bundle
from rig_errors import RigError


SUPPORTS_SECURE_READS = hasattr(os, 'O_NOFOLLOW') and os.open in os.supports_dir_fd


class DirectorInventoryMembershipTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.members = [
            self.write_artifact('first', 'assets/text/first.txt', b'first\n'),
            self.write_artifact('second', 'assets/text/notes/second.txt', b'second\n'),
        ]
        self.result = {
            'schema_version': 1,
            'kind': 'director-result',
            'method': 'CapabilityRegistry.probe',
            'status': 'succeeded',
            'operation_id': 'inventory-membership-fixture',
            'input_digest': '0' * 64,
            'value': {
                'capabilities': [], 'expires_at': '2030-01-01T00:00:00Z', 'digest': '0' * 64,
            },
            'diagnostics': [],
            'usage': {
                'classification': 'unavailable',
                'measurement_source': 'synthetic fixture',
                'currency': None,
                **{
                    metric: {'value': None, 'explanation': 'synthetic fixture'}
                    for metric in ('provider_calls', 'input_tokens', 'output_tokens',
                                   'cpu_seconds', 'gpu_seconds', 'storage_bytes', 'amount')
                },
            },
            'provenance_receipts': [],
        }
        self.bundle = [self.result]
        self.write_inventory(self.members)

    def write_artifact(self, artifact_id, path, payload, *, kind='fixture-text', media_type='text/plain'):
        destination = self.root / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        return {
            'artifact_id': artifact_id,
            'kind': kind,
            'schema_version': 1,
            'semantic_version': '1.0.0',
            'path': path,
            'sha256': hashlib.sha256(payload).hexdigest(),
            'byte_size': len(payload),
            'media_type': media_type,
            'provenance_ref': None,
            'fixture': True,
            'dependencies': [],
        }

    def write_inventory(self, members):
        payload = (json.dumps(members) + '\n').encode('utf-8')
        inventory = self.write_artifact(
            'inventory', 'assets/inventory.json', payload,
            kind='director-inventory', media_type='application/json',
        )
        self.result['artifacts'] = [inventory, *self.members]

    def assert_bundle_error(self, code):
        with self.assertRaises(RigError) as caught:
            validate_bundle(self.bundle, root=self.root)
        self.assertEqual(caught.exception.report['code'], code)

    if SUPPORTS_SECURE_READS:
        def test_matching_inventory_preserves_file_bytes(self):
            paths = [self.root / ref['path'] for ref in self.result['artifacts']]
            before = [path.read_bytes() for path in paths]

            validate_bundle(self.bundle, root=self.root)

            self.assertEqual([path.read_bytes() for path in paths], before)

        def test_inventory_rejects_existing_undeclared_member(self):
            extra = self.write_artifact('extra', 'assets/text/extra.txt', b'extra\n')
            self.write_inventory([*self.members, extra])

            self.assert_bundle_error('DIRECTOR_REFERENCE')

        def test_inventory_rejects_conflicting_declared_member(self):
            # Keep the path and byte binding intact and change only reference metadata.
            conflicting = {**self.members[0], 'media_type': 'application/octet-stream'}
            self.write_inventory([conflicting, self.members[1]])

            self.assert_bundle_error('DIRECTOR_REFERENCE')

        def test_matching_inventory_rejects_changed_member_bytes(self):
            (self.root / self.members[0]['path']).write_bytes(b'FIRST\n')

            self.assert_bundle_error('DIRECTOR_HASH')
    else:
        def test_inventory_requires_descriptor_relative_reads(self):
            self.assert_bundle_error('DIRECTOR_PLATFORM')


if __name__ == '__main__':
    unittest.main()
