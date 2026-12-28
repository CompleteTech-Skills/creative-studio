"""Offline USDZ layout, deterministic contents and inventory admission."""
import io
import os
from pathlib import Path
import struct
import sys
import tempfile
import tracemalloc
import unicodedata
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import usd_archive


class UsdzTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def put(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def test_alignment_contents_and_reproducibility(self):
        root = 'r' * 29 + '.usda'  # 30-byte header + 34-byte name is already aligned
        payloads = {root: b'abc', 'tex/a.png': b'12345',
                    'tex/odd-name-\u00e9.png': bytes(range(101)), 'z.usda': b''}
        for name, data in payloads.items():
            self.put(name, data)
        companions = ['z.usda', 'tex/odd-name-\u00e9.png', 'tex/a.png']
        result = usd_archive.build_usdz(self.root, root, companions)
        self.assertEqual(result, usd_archive.build_usdz(self.root, root, reversed(companions)))
        with zipfile.ZipFile(io.BytesIO(result)) as archive:
            infos = archive.infolist()
            self.assertEqual([i.filename for i in infos], [root] + sorted(companions))
            for info in infos:
                offset = info.header_offset
                header = struct.unpack_from('<IHHHHHIIIHH', result, offset)
                self.assertEqual(header[0], 0x04034b50)
                name_len, extra_len = header[-2:]
                start = offset + 30 + name_len + extra_len
                self.assertEqual(start % 64, 0)
                if info.filename == root:
                    self.assertEqual(extra_len, 0)
                extra = result[offset + 30 + name_len:start]
                while extra:
                    field, length = struct.unpack_from('<HH', extra)
                    self.assertGreaterEqual(len(extra), 4 + length)
                    extra = extra[4 + length:]
                self.assertEqual(info.compress_type, zipfile.ZIP_STORED)
                self.assertEqual(info.date_time, (1980, 1, 1, 0, 0, 0))
                self.assertEqual(archive.read(info), payloads[info.filename])
                self.assertEqual(result[start:start + info.file_size], payloads[info.filename])

    def test_all_header_padding_lengths(self):
        # This also covers the 1-3 byte cases that need a whole extra block.
        for length in range(1, 65):
            name = 'a' * length
            self.put(name, b'x')
            result = usd_archive.build_usdz(self.root, name, [])
            name_len, extra_len = struct.unpack_from('<HH', result, 26)
            self.assertEqual((30 + name_len + extra_len) % 64, 0)
            self.assertTrue(extra_len == 0 or extra_len >= 4)
            with zipfile.ZipFile(io.BytesIO(result)) as archive:
                self.assertEqual(archive.read(name), b'x')

    def test_invalid_inventory(self):
        self.put('root.usda', b'root')
        for names in (['root.usda'], ['../x'], ['a\\b'], ['CON.txt'],
                      ['A/x', 'a/y'], ['café', 'cafe\u0301'], ['a', 'a/b']):
            with self.subTest(names=names), self.assertRaises(ValueError):
                usd_archive.build_usdz(self.root, 'root.usda', names)
        with patch.object(usd_archive, 'MAX_FILES', 1):
            with self.assertRaises(ValueError):
                usd_archive.build_usdz(self.root, 'root.usda', ['other'])
        with patch.object(usd_archive, 'MAX_FILE_BYTES', 3):
            with self.assertRaises(ValueError):
                usd_archive.build_usdz(self.root, 'root.usda', [])
        with patch.object(usd_archive, 'MAX_TOTAL_BYTES', 3):
            with self.assertRaises(ValueError):
                usd_archive.build_usdz(self.root, 'root.usda', [])

    def test_unicode_folded_aliases_at_each_level(self):
        for names in (['ΐ.png', 'Ϊ́.png'], ['ΐ/a', 'Ϊ́/b'],
                      ['ΐ', 'Ϊ́/child'], ['ᾳ̌/a', 'αι̌/b']):
            with self.subTest(names=names):
                self.assertTrue(all(unicodedata.normalize('NFC', name) == name for name in names))
                with self.assertRaises(ValueError):
                    usd_archive._inventory('root.usda', names)

    def test_oversized_or_non_string_names_rejected_before_parsing_or_iteration(self):
        def companions(first):
            yield first
            self.fail('inventory consumed a second companion')

        invalid_names = [None, b'name', 'x' * (usd_archive.MAX_PATH_BYTES + 1),
                         'é' * (usd_archive.MAX_PATH_BYTES // 2 + 1)]
        for name in invalid_names:
            with self.subTest(name=repr(name)[:30], position='root'):
                with patch.object(usd_archive, 'existing_relative') as parse:
                    with self.assertRaises(ValueError):
                        usd_archive._inventory(name, companions('valid'))
                    parse.assert_not_called()
            with self.subTest(name=repr(name)[:30], position='companion'):
                with patch.object(usd_archive, 'existing_relative') as parse:
                    with self.assertRaises(ValueError):
                        usd_archive._inventory('root.usda', companions(name))
                    self.assertNotIn(unittest.mock.call(name), parse.call_args_list)

    def test_deep_inventory_memory_is_linear_in_components(self):
        names = [f'{i:04x}/' + '/'.join(['x'] * 200) for i in range(160)]
        tracemalloc.start()
        try:
            usd_archive._inventory('root.usda', names)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 20 * 1024 * 1024)

    def test_reject_links(self):
        self.put('root.usda', b'root')
        self.put('real/texture', b'texture')
        try:
            (self.root / 'link').symlink_to('real', target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest('symlinks unavailable')
        with self.assertRaises(ValueError):
            usd_archive.build_usdz(self.root, 'root.usda', ['link/texture'])
        os.link(self.root / 'real/texture', self.root / 'hardlink')
        with self.assertRaises(ValueError):
            usd_archive.build_usdz(self.root, 'root.usda', ['hardlink'])


if __name__ == '__main__':
    unittest.main()
