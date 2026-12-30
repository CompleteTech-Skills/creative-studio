"""Focused offline acceptance tests for UDIM manifest and byte boundaries."""
import hashlib
import io
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'scripts'))
from PIL import Image
from rig_errors import RigError
import lookdev_udim as udim


CAN_READ_TILES = (os.name == 'posix' and os.open in os.supports_dir_fd and
                  hasattr(os, 'O_NOFOLLOW') and hasattr(os, 'O_DIRECTORY'))
requires_tile_reads = unittest.skipUnless(
    CAN_READ_TILES, 'descriptor-relative no-follow open unavailable')


def png_bytes(color):
    stream = io.BytesIO()
    Image.new('RGB', (1, 1), color).save(stream, format='PNG')
    return stream.getvalue()


class UdimLimitsAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        (self.root / 'tiles').mkdir()
        self.payloads = {1001: png_bytes((10, 20, 30)),
                         1002: png_bytes((40, 50, 60))}
        entries = []
        for number, payload in self.payloads.items():
            (self.root / 'tiles' / f'{number}.png').write_bytes(payload)
            entries.append({'id': number, 'bytes': len(payload),
                            'sha256': hashlib.sha256(payload).hexdigest()})
        self.manifest = {'pattern': 'tiles/<UDIM>.png', 'tiles': entries,
                         'role': 'base-color', 'encoding': 'srgb'}

    def verify(self, manifest=None, **kwargs):
        return udim.verify_udim_set(self.root,
                                    self.manifest if manifest is None else manifest,
                                    **kwargs)

    def assert_code(self, code, manifest=None, **kwargs):
        with self.assertRaises(RigError) as caught:
            self.verify(manifest, **kwargs)
        self.assertEqual(caught.exception.report['code'], code)

    @requires_tile_reads
    def test_aggregate_limit_equal_to_declared_sum_succeeds(self):
        total = sum(entry['bytes'] for entry in self.manifest['tiles'])
        self.assertEqual(list(self.verify(total_bytes=total)), [1001, 1002])

    @requires_tile_reads
    def test_aggregate_limit_one_byte_below_sum_fails(self):
        total = sum(entry['bytes'] for entry in self.manifest['tiles'])
        self.assert_code('UDIM_LIMIT', total_bytes=total - 1)

    @requires_tile_reads
    def test_declared_size_mismatch_fails_hash_check(self):
        manifest = {**self.manifest, 'tiles': [dict(entry) for entry in self.manifest['tiles']]}
        manifest['tiles'][0]['bytes'] += 1
        self.assert_code('UDIM_HASH', manifest)

    @requires_tile_reads
    def test_declared_digest_mismatch_fails_hash_check(self):
        manifest = {**self.manifest, 'tiles': [dict(entry) for entry in self.manifest['tiles']]}
        manifest['tiles'][0]['sha256'] = '0' * 64
        self.assert_code('UDIM_HASH', manifest)

    def test_invalid_manifest_forms_reject_before_filesystem_reads(self):
        cases = []
        boolean_id = {**self.manifest, 'tiles': [dict(entry) for entry in self.manifest['tiles']]}
        boolean_id['tiles'][0]['id'] = True
        cases.append(('boolean id', boolean_id))
        uppercase_digest = {**self.manifest, 'tiles': [dict(entry) for entry in self.manifest['tiles']]}
        uppercase_digest['tiles'][0]['sha256'] = uppercase_digest['tiles'][0]['sha256'].upper()
        cases.append(('uppercase digest', uppercase_digest))
        duplicate = {**self.manifest, 'tiles': [dict(entry) for entry in self.manifest['tiles']]}
        duplicate['tiles'][1]['id'] = duplicate['tiles'][0]['id']
        cases.append(('duplicate id', duplicate))
        with mock.patch.object(udim.os, 'open', side_effect=AssertionError('filesystem read attempted')):
            for label, manifest in cases:
                with self.subTest(case=label):
                    self.assert_code('UDIM_MANIFEST', manifest)


if __name__ == '__main__':
    unittest.main()
