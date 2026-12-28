import os
from pathlib import Path
import sys
import subprocess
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
        with self.assertRaises(ValueError):
            archive.pack(root, ['é', 'e\u0301'], self.base / 'bad.zip', 'zip')

    def test_casefold_normalization_collisions(self):
        root = self.tree('a')
        for names in (['\u0390.txt', '\u03aa\u0301.txt'],
                      ['dir/\u0390/a', 'dir/\u03aa\u0301/b']):
            for name in names:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(name.encode())
            for kind in ('zip', 'tar.gz'):
                with self.subTest(names=names, kind=kind):
                    with self.assertRaisesRegex(ValueError, 'colliding'):
                        archive.pack(root, names, self.base / 'bad', kind)

    def test_hfs_ignorable_collisions(self):
        root = self.tree('a')
        destination = self.base / 'out'
        for char in ('\u200c', '\u200d', '\u200f', '\u202a', '\u202e',
                     '\u206a', '\u206f', '\ufeff'):
            for names in (['ab.txt', f'a{char}b.txt'],
                          ['dir/ab/one', f'dir/A{char}B/two']):
                for name in names:
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(name.encode())
                for kind in ('zip', 'tar.gz'):
                    with self.subTest(kind=kind, names=ascii(names)):
                        destination.write_bytes(b'unchanged')
                        with self.assertRaisesRegex(ValueError, 'colliding'):
                            archive.pack(root, names, destination, kind)
                        self.assertEqual(destination.read_bytes(), b'unchanged')

    def test_rejects_dos_short_names_in_all_components(self):
        root = self.tree('a')
        destination = self.base / 'out'
        destination.write_bytes(b'unchanged')
        for long_name, short_name in (
            ('LONGFILENAME.TXT', 'LONGFI~1.TXT'),
            ('dir/LONGDIRECTORY/a', 'dir/longdi~1/b'),
        ):
            # Create the literal short spelling first so Windows cannot
            # allocate it as an alias when creating the long sibling.
            for name in (short_name, long_name):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(name.encode())
            for kind in ('zip', 'tar.gz'):
                with self.subTest(kind=kind, name=short_name):
                    with self.assertRaisesRegex(ValueError, 'not portable'):
                        archive.pack(root, [long_name, short_name], destination, kind)
                    self.assertEqual(destination.read_bytes(), b'unchanged')

    def test_reserved_device_names_in_all_components(self):
        root = self.tree('a')
        for stem in ('COM¹', 'COM²', 'COM³', 'LPT¹', 'LPT²', 'LPT³', 'CONIN$', 'CONOUT$'):
            for name in (stem + '.txt', stem.lower() + '.data/file.txt'):
                for kind in ('zip', 'tar.gz'):
                    with self.subTest(name=name, kind=kind), self.assertRaisesRegex(ValueError, 'not portable'):
                        archive.pack(root, [name], self.base / 'bad', kind)

    def test_nonportable_names_rejected_before_lookup(self):
        root = self.tree('a')
        names = ('NUL .txt', 'lpt9 .files/frame', 'COM¹ .txt',
                 'a\x7fb', 'dir/a\x7fb', 'a\udcffb', 'dir/a\udcffb')
        destination = self.base / 'bad'
        destination.write_bytes(b'unchanged')
        for name in names:
            for kind in ('zip', 'tar.gz'):
                with self.subTest(name=ascii(name), kind=kind):
                    with self.assertRaises(ValueError):
                        archive.pack(root, [name], destination, kind)
                    self.assertEqual(destination.read_bytes(), b'unchanged')

    def test_normalized_name_limits_before_collisions_and_lookup(self):
        root = self.tree('a')
        destination = self.base / 'out'
        destination.write_bytes(b'unchanged')
        expanding = '\u0344' * 64  # 128 bytes become 256 in NFC.
        names = (expanding, expanding + '/file', 'a/' * 512 + 'x',
                 ('é' * 127 + '/') * 4 + 'ééx')
        for kind in ('zip', 'tar.gz'):
            for name in names:
                with self.subTest(kind=kind, name=name), mock.patch.object(
                    archive, '_name_keys', side_effect=AssertionError('collision check')
                ):
                    with self.assertRaisesRegex(ValueError, 'too long'):
                        archive.pack(root, [name], destination, kind)
                    self.assertEqual(destination.read_bytes(), b'unchanged')

    def test_normalized_name_limits_inclusive(self):
        root = self.tree('a')
        name = 'x/' + '/'.join(['a' * 255] * 3 + ['b' * 254])
        self.assertEqual(len(name.encode()), 1024)
        with self.assertRaises(FileNotFoundError):
            archive.pack(root, [name], self.base / 'out', 'zip')

    def test_collision_keys_are_scoped_to_the_parent(self):
        root = self.tree('a')
        (root / 'dir/run.sh').write_bytes(b'one')
        (root / 'other').mkdir()
        (root / 'other/RUN.SH').write_bytes(b'two')
        names = ['dir/run.sh', 'other/RUN.SH', 'dir/café.txt']
        archive.pack(root, names, self.base / 'out', 'zip')
        with zipfile.ZipFile(self.base / 'out') as z:
            self.assertEqual(z.namelist(), sorted(names))
        with self.assertRaisesRegex(ValueError, 'colliding'):
            archive.pack(root, names + ['dir/RUN.SH'], self.base / 'out', 'zip')

    def test_rejects_hard_links(self):
        root = self.tree('a')
        os.link(root / 'run.sh', root / 'other')
        for names in (['run.sh'], ['other'], ['run.sh', 'other']):
            for kind in ('zip', 'tar.gz'):
                with self.subTest(names=names, kind=kind), self.assertRaisesRegex(ValueError, 'links'):
                    archive.pack(root, names, self.base / 'bad', kind)
        self.assertEqual((root / 'run.sh').read_bytes(), b'#!/bin/sh\n')

    def test_destination_file_identity(self):
        root = self.tree('a')
        source = root / 'run.sh'
        dest = root / 'RUN.SH'
        # On case-sensitive volumes, simulate the stat result of an alias.
        if not dest.exists():
            dest.write_bytes(b'destination')
            real_stat = Path.stat
            def alias_stat(path, *args, **kwargs):
                return real_stat(source if path == dest else path, *args, **kwargs)
            patch = mock.patch.object(Path, 'stat', alias_stat)
        else:
            patch = mock.patch.dict(os.environ, {})
        with patch:
            for kind in ('zip', 'tar.gz'):
                with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, 'destination'):
                    archive.pack(root, ['run.sh'], dest, kind)
        self.assertEqual(source.read_bytes(), b'#!/bin/sh\n')

    def test_junction_detection_at_root_and_in_path(self):
        root = self.tree('a')
        for junction, name in ((root, 'run.sh'), (root / 'dir', 'dir/café.txt')):
            with self.subTest(junction=junction), mock.patch.object(
                Path, 'is_junction', lambda path: path == junction, create=True
            ), self.assertRaisesRegex(ValueError, 'link'):
                archive.pack(root, [name], self.base / 'bad', 'zip')

    def test_junctions_rejected_at_root_and_in_path(self):
        if os.name != 'nt':
            return
        outside = self.tree('outside')
        root = self.base / 'root'
        root.mkdir()
        for junction in (self.base / 'junction-root', root / 'junction'):
            subprocess.run(['cmd', '/c', 'mklink', '/J', str(junction), str(outside)],
                           check=True, capture_output=True)
        for kind in ('zip', 'tar.gz'):
            for base, name in ((self.base / 'junction-root', 'run.sh'), (root, 'junction/run.sh')):
                with self.subTest(base=base, kind=kind), self.assertRaisesRegex(ValueError, 'link'):
                    archive.pack(base, [name], self.base / 'bad', kind)


if __name__ == '__main__':
    unittest.main()
