import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
import zipfile
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import reproducible_archive as archive


class ReproducibleArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def tree(self, name, reverse=False):
        root = self.base / name
        root.mkdir()
        items = [('dir/café.txt', b'hello'), ('run.sh', b'#!/bin/sh\n')]
        for path, data in (reversed(items) if reverse else items):
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            target.chmod(0o755 if path == 'run.sh' else 0o644)
            os.utime(target, (123456 if reverse else 999999, 123456 if reverse else 999999))
        return root

    def test_reproducible_and_metadata(self):
        a, b = self.tree('a'), self.tree('b', True)
        names = ['run.sh', 'dir/café.txt']
        run_mode = 0o755 if (a / 'run.sh').stat().st_mode & 0o111 else 0o644
        for kind in ('zip', 'tar.gz'):
            first, second = self.base / ('first.' + kind), self.base / ('second.' + kind)
            with mock.patch.dict(os.environ, {'SOURCE_DATE_EPOCH': '946684801'}):
                archive.pack(a, names, first, kind)
                archive.pack(b, reversed(names), second, kind)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            if kind == 'zip':
                with zipfile.ZipFile(first) as z:
                    self.assertEqual(z.namelist(), ['dir/café.txt', 'run.sh'])
                    self.assertEqual(z.read('dir/café.txt'), b'hello')
                    self.assertEqual(z.read('run.sh'), b'#!/bin/sh\n')
                    self.assertEqual(z.getinfo('run.sh').external_attr >> 16 & 0o777, run_mode)
                    self.assertEqual(z.getinfo('dir/café.txt').external_attr >> 16 & 0o777, 0o644)
                    self.assertEqual(z.getinfo('run.sh').date_time, (2000, 1, 1, 0, 0, 0))
            else:
                self.assertEqual(first.read_bytes()[4:8], b'\0' * 4)
                with tarfile.open(first, 'r:gz') as t:
                    self.assertEqual(t.getnames(), ['dir/café.txt', 'run.sh'])
                    for member in t:
                        self.assertEqual((member.uid, member.gid, member.uname, member.gname, member.mtime), (0, 0, '', '', 946684801))
                        self.assertEqual(member.mode, run_mode if member.name == 'run.sh' else 0o644)
                        self.assertEqual(t.extractfile(member).read(), b'hello' if member.name.startswith('dir/') else b'#!/bin/sh\n')

    def test_defaults_and_invalid_epochs(self):
        root = self.tree('a')
        with mock.patch.dict(os.environ, {}, clear=True):
            archive.pack(root, ['run.sh'], self.base / 'a.zip', 'zip')
            archive.pack(root, ['run.sh'], self.base / 'a.tar.gz', 'tar.gz')
        with zipfile.ZipFile(self.base / 'a.zip') as z:
            self.assertEqual(z.infolist()[0].date_time, (1980, 1, 1, 0, 0, 0))
        with tarfile.open(self.base / 'a.tar.gz') as t:
            self.assertEqual(t.getmembers()[0].mtime, 0)
        for epoch in ('-1', 'bad', '999999999999999999999'):
            with mock.patch.dict(os.environ, {'SOURCE_DATE_EPOCH': epoch}):
                with self.assertRaises(ValueError):
                    archive.pack(root, ['run.sh'], self.base / 'invalid.zip', 'zip')

    def test_rejects_invalid_inventory_and_limits(self):
        root = self.tree('a')
        (root / 'Case').write_bytes(b'x')
        (root / 'case').write_bytes(b'y')
        cases = [['../escape'], ['/absolute'], ['dir\\café.txt'], ['run.sh', 'run.sh'], ['Case', 'case'], ['dir'], ['run.sh/child'], ['C:/file'], ['a//b']]
        for names in cases:
            with self.subTest(names=names), self.assertRaises((ValueError, OSError)):
                archive.pack(root, names, self.base / 'bad.zip', 'zip')
        for name in ('CON', 'file.', 'bad?name'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                archive.pack(root, [name], self.base / 'bad.zip', 'zip')
        with self.assertRaises(ValueError):
            archive.pack(root, ['run.sh', 'dir/café.txt'], self.base / 'bad.zip', 'zip', max_members=1)
        with self.assertRaises(ValueError):
            archive.pack(root, ['run.sh'], self.base / 'bad.zip', 'zip', max_bytes=1)
        try:
            (root / 'link').symlink_to(root / 'run.sh')
            (root / 'linked-dir').symlink_to(root / 'dir', target_is_directory=True)
        except (OSError, NotImplementedError):
            return
        for name in ('link', 'linked-dir/café.txt'):
            with self.subTest(name=name), self.assertRaises((ValueError, OSError)):
                archive.pack(root, [name], self.base / 'bad.zip', 'zip')

    def test_unicode_collision(self):
        root = self.base / 'root'
        root.mkdir()
        (root / 'é').write_bytes(b'x')
        (root / 'e\u0301').write_bytes(b'y')
        if len(list(root.iterdir())) != 2:
            self.skipTest('filesystem normalizes Unicode names')
        with self.assertRaises(ValueError):
            archive.pack(root, ['é', 'e\u0301'], self.base / 'bad.zip', 'zip')


if __name__ == '__main__':
    unittest.main()
