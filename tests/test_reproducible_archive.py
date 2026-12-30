"""Archives depend only on content, and hostile ones never reach the destination."""
import contextlib
import errno
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import unicodedata
import unittest
from unittest import mock
import warnings
import zipfile
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import reproducible_archive as archives
from rig_errors import RigError

FORMATS = ('.zip', '.tar.gz')
LONG = 'textures/' + 'n' * 120 + '/caf\u00e9.txt'
CONTENT = {'model.glb': b'glTF' * 5000,
           'a/b/c.json': b'{}\n', 'a/b/d.bin': bytes(range(256)), 'a-b.txt': b'', LONG: b'long name'}


@contextlib.contextmanager
def _chdir(path):
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


class _SparseStream:
    """Seekable read-only stream with small fixed regions over a zero-filled span."""

    def __init__(self, size, regions):
        self._size = size
        self._regions = sorted(regions)
        self._pos = 0

    def tell(self):
        return self._pos

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_SET:
            target = offset
        elif whence == os.SEEK_CUR:
            target = self._pos + offset
        elif whence == os.SEEK_END:
            target = self._size + offset
        else:
            raise ValueError('invalid whence')
        if target < 0:
            raise OSError(errno.EINVAL, 'negative seek')
        self._pos = target
        return self._pos

    def read(self, size=-1):
        if self._pos >= self._size:
            return b''
        end = self._size if size is None or size < 0 else min(self._size, self._pos + size)
        pos = self._pos
        self._pos = end
        chunks = []
        cursor = pos
        for start, data in self._regions:
            stop = start + len(data)
            if stop <= cursor:
                continue
            if start >= end:
                break
            if start > cursor:
                chunks.append(bytes(start - cursor))
                cursor = start
            take_end = min(end, stop)
            chunks.append(data[cursor - start:take_end - start])
            cursor = take_end
        if cursor < end:
            chunks.append(bytes(end - cursor))
        return chunks[0] if len(chunks) == 1 else b''.join(chunks)

    def seekable(self):
        return True

    def readable(self):
        return True


class _SparseBuffer:
    """Seekable read/write sparse stream backed by non-overlapping written regions."""

    def __init__(self):
        self._size = 0
        self._pos = 0
        self._regions = []

    def tell(self):
        return self._pos

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_SET:
            target = offset
        elif whence == os.SEEK_CUR:
            target = self._pos + offset
        elif whence == os.SEEK_END:
            target = self._size + offset
        else:
            raise ValueError('invalid whence')
        if target < 0:
            raise OSError(errno.EINVAL, 'negative seek')
        self._pos = target
        return self._pos

    def write(self, data):
        view = memoryview(data)
        length = len(view)
        if not length:
            return 0
        start, end = self._pos, self._pos + length
        updated = []
        inserted = False
        new_start, new_buf = start, bytearray(view)
        for r_start, r_buf in self._regions:
            r_end = r_start + len(r_buf)
            if r_end < new_start:
                updated.append([r_start, r_buf])
            elif r_start > end:
                if not inserted:
                    updated.append([new_start, new_buf])
                    inserted = True
                updated.append([r_start, r_buf])
            else:
                prefix = r_buf[:max(0, new_start - r_start)]
                suffix = r_buf[max(0, end - r_start):]
                if r_start < new_start:
                    new_start = r_start
                    new_buf = bytearray(prefix) + new_buf
                if r_end > end:
                    new_buf.extend(suffix)
                    end = r_end
        if not inserted:
            updated.append([new_start, new_buf])
        self._regions = updated
        self._pos = start + length
        if self._pos > self._size:
            self._size = self._pos
        return length

    def read(self, size=-1):
        if self._pos >= self._size:
            return b''
        end = self._size if size is None or size < 0 else min(self._size, self._pos + size)
        pos = self._pos
        self._pos = end
        chunks = []
        cursor = pos
        for start, data in self._regions:
            stop = start + len(data)
            if stop <= cursor:
                continue
            if start >= end:
                break
            if start > cursor:
                chunks.append(bytes(start - cursor))
                cursor = start
            take_end = min(end, stop)
            chunks.append(bytes(data[cursor - start:take_end - start]))
            cursor = take_end
        if cursor < end:
            chunks.append(bytes(end - cursor))
        return chunks[0] if len(chunks) == 1 else b''.join(chunks)

    def flush(self):
        pass

    def seekable(self):
        return True

    def readable(self):
        return True

    def writable(self):
        return True


def zip_bytes(members, *, compression=zipfile.ZIP_STORED):
    """members: (name, data) or (name, data, unix mode)."""
    stream = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # Duplicate names are part of the test.
        with zipfile.ZipFile(stream, 'w', compression) as archive:
            for name, data, *mode in members:
                info = zipfile.ZipInfo('placeholder')
                info.filename = info.orig_filename = name  # Keep separators as given on Windows.
                info.compress_type = compression
                info.create_system = 3
                info.external_attr = (mode[0] if mode else stat.S_IFREG | 0o644) << 16
                archive.writestr(info, data)
    return stream.getvalue()


def tar_bytes(members, *, tail=b'', **options):
    """members: (name, data) or (name, data, dict of TarInfo attributes)."""
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w', **options) as archive:
        for name, data, *attributes in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            for key, value in (attributes[0] if attributes else {}).items():
                setattr(info, key, value)
            archive.addfile(info, io.BytesIO(data))
    return gzip.compress(stream.getvalue() + tail)


class ReproducibleArchiveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='reproducible-archive-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop('SOURCE_DATE_EPOCH', None)

    def tree(self, name, content=CONTENT, *, seconds=1_700_000_000):
        root = self.root / name
        for relative, data in content.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            os.utime(path, (seconds, seconds))
        return root

    def write(self, payload, name='hostile.bin'):
        path = self.root / name
        path.write_bytes(payload)
        return path

    def refuses(self, code, operation, *args, allow_empty_stage=True, **options):
        """The operation fails with this code and publishes nothing."""
        before = set(self.root.rglob('*'))
        with self.assertRaises(RigError) as caught:
            operation(*args, **options)
        self.assertEqual(caught.exception.report['code'], code, caught.exception)
        after = set(self.root.rglob('*'))
        self.assertFalse(before - after)
        added = after - before
        if not allow_empty_stage:
            self.assertEqual(added, set())
        else:
            for path in added:
                self.assertTrue(path.is_dir() and path.name.startswith(('.archive-', '.file-'))
                                and not any(path.iterdir()), f'Unexpected path left behind: {path}')
        return caught.exception.report

    def refuses_archive(self, code, payload, *, destination='out', **options):
        return self.refuses(code, archives.extract, self.write(payload), self.root / destination, **options)

    # Packing

    def test_same_content_gives_the_same_bytes_at_another_time_and_place(self):
        first = self.tree('first')
        second = self.tree('elsewhere/second', dict(reversed(CONTENT.items())), seconds=1_234_567_891)
        for path in second.rglob('*'):
            path.chmod(0o700 if path.is_dir() else 0o600)
        for suffix in FORMATS:
            with self.subTest(suffix=suffix):
                one = archives.pack(first, self.root / ('one' + suffix))
                with mock.patch('time.time', return_value=2_000_000_000.5):
                    two = archives.pack(second, self.root / ('two' + suffix))
                payload = (self.root / ('one' + suffix)).read_bytes()
                self.assertEqual(payload, (self.root / ('two' + suffix)).read_bytes())
                self.assertEqual(one['sha256'], two['sha256'])
                self.assertEqual(one['sha256'], hashlib.sha256(payload).hexdigest())
                self.assertEqual(one['bytes'], len(payload))

    def test_zip_metadata_is_fixed(self):
        archives.pack(self.tree('source'), self.root / 'o.zip')
        with zipfile.ZipFile(self.root / 'o.zip') as archive:
            infos = archive.infolist()
        self.assertEqual([info.filename for info in infos], sorted(CONTENT))
        for info in infos:
            self.assertEqual((info.date_time, info.create_system, info.external_attr, info.extra, info.comment),
                             ((1980, 1, 1, 0, 0, 0), 3, (stat.S_IFREG | 0o644) << 16, b'', b''))

    def test_tar_stream_is_pinned_across_platforms_and_python_versions(self):
        archives.pack(self.tree('source'), self.root / 'o.tar.gz')
        payload = (self.root / 'o.tar.gz').read_bytes()
        # Magic, deflate, no name, zero time, best compression, unknown system.
        self.assertEqual(payload[:10], b'\x1f\x8b\x08\0\0\0\0\0\x02\xff')
        with tarfile.open(self.root / 'o.tar.gz') as archive:
            members = archive.getmembers()
        self.assertEqual([member.name for member in members], sorted(CONTENT))
        for member in members:
            self.assertEqual((member.mtime, member.uid, member.gid, member.uname, member.gname, member.mode),
                             (0, 0, 0, '', '', 0o644))
        # Compressed bytes depend on the zlib build; the TAR inside must not.
        self.assertEqual(hashlib.sha256(gzip.decompress(payload)).hexdigest(),
                         '8dc5684f1b05e5870c574df2491ab399e6ad7920b4b75abd6dc47cb48dc4b03d')

    def test_source_date_epoch_sets_the_member_times(self):
        source = self.tree('source')
        os.environ['SOURCE_DATE_EPOCH'] = '1700000001'
        for suffix in FORMATS:
            archives.pack(source, self.root / ('env' + suffix))
            os.environ['SOURCE_DATE_EPOCH'] = '5'
            archives.pack(source, self.root / ('argument' + suffix), source_date_epoch=1700000001)
            os.environ['SOURCE_DATE_EPOCH'] = '1700000001'
            self.assertEqual((self.root / ('env' + suffix)).read_bytes(),
                             (self.root / ('argument' + suffix)).read_bytes())
        with zipfile.ZipFile(self.root / 'env.zip') as archive:
            self.assertEqual({info.date_time for info in archive.infolist()}, {(2023, 11, 14, 22, 13, 20)})
        with tarfile.open(self.root / 'env.tar.gz') as archive:
            self.assertEqual({member.mtime for member in archive.getmembers()}, {1700000001})
        self.assertEqual((self.root / 'env.tar.gz').read_bytes()[4:8], bytes(4))

    def test_zip_bytes_ignore_host_leap_seconds(self):
        source = self.tree('source')
        # Leap-aware gmtime subtracts eight seconds in 1980 and 27 in 2023.
        for epoch, shifted in ((None, (1979, 12, 31, 23, 59, 52, 0, 365, 0)),
                               (1700000000, (2023, 11, 14, 22, 12, 53, 1, 318, 0))):
            with self.subTest(epoch=epoch):
                ordinary = self.root / f'ordinary-{epoch}.zip'
                leap_aware = self.root / f'leap-{epoch}.zip'
                archives.pack(source, ordinary, source_date_epoch=epoch)
                with mock.patch('time.gmtime', return_value=shifted):
                    archives.pack(source, leap_aware, source_date_epoch=epoch)
                self.assertEqual(leap_aware.read_bytes(), ordinary.read_bytes())

    def test_zip_times_stay_inside_the_dos_range(self):
        source = self.tree('source')
        for epoch, expected, date in ((0, archives.ZIP_EPOCH, (1980, 1, 1, 0, 0, 0)),
                                      (4354819199, 4354819198, (2107, 12, 31, 23, 59, 58))):
            result = archives.pack(source, self.root / f'{epoch}.zip', source_date_epoch=epoch)
            self.assertEqual(result['mtime'], expected)
            with zipfile.ZipFile(self.root / f'{epoch}.zip') as archive:
                self.assertEqual(archive.infolist()[0].date_time, date)

    def test_final_second_of_2107_for_tar_and_zip(self):
        source = self.tree('source')
        with mock.patch.dict(os.environ, {'SOURCE_DATE_EPOCH': '4354819199'}):
            for suffix in FORMATS:
                with self.subTest(suffix=suffix):
                    path = self.root / ('last' + suffix)
                    result = archives.pack(source, path)
                    if suffix == '.zip':
                        self.assertEqual(result['mtime'], 4354819198)
                        with zipfile.ZipFile(path) as archive:
                            self.assertEqual({item.date_time for item in archive.infolist()},
                                             {(2107, 12, 31, 23, 59, 58)})
                    else:
                        self.assertEqual(result['mtime'], 4354819199)
                        with tarfile.open(path) as archive:
                            self.assertEqual({item.mtime for item in archive.getmembers()}, {4354819199})
            os.environ['SOURCE_DATE_EPOCH'] = '4354819200'
            for suffix in FORMATS:
                with self.subTest(invalid=suffix):
                    destination = self.root / ('invalid' + suffix)
                    self.refuses('ARCHIVE_EPOCH', archives.pack, source, destination)
                    self.assertFalse(destination.exists())

    def test_malformed_source_date_epoch_is_refused(self):
        source = self.tree('source')
        for value in ('', ' 1', '1.5', '-1', '+1', '1_0', '0x10', '\u0661', 'now', '1\n', '9' * 5000,
                      '4354819200'):
            with self.subTest(value=value[:20]):
                self.refuses('ARCHIVE_EPOCH', archives.pack, source, self.root / 'o.zip', source_date_epoch=value)
                os.environ['SOURCE_DATE_EPOCH'] = value
                self.refuses('ARCHIVE_EPOCH', archives.pack, source, self.root / 'o.zip')
                del os.environ['SOURCE_DATE_EPOCH']
        for value in (True, 1.0, -1):
            self.refuses('ARCHIVE_EPOCH', archives.pack, source, self.root / 'o.zip', source_date_epoch=value)

    def test_decomposed_names_are_stored_composed(self):
        files = {'caf\u00e9/caf\u00e9.txt': b'x', 'caf\u00e9/other.txt': b'y'}
        composed = self.tree('composed', files)
        decomposed = self.tree('decomposed', {unicodedata.normalize('NFD', name): data for name, data in files.items()})
        for suffix in FORMATS:
            results = [archives.pack(source, self.root / (source.name + suffix)) for source in (composed, decomposed)]
            self.assertEqual(results[0]['sha256'], results[1]['sha256'])
            self.assertEqual([entry['path'] for entry in results[1]['files']], sorted(files))

    def test_distinct_source_parents_that_normalize_to_the_same_name_are_refused(self):
        composed = 'caf\u00e9'
        decomposed = unicodedata.normalize('NFD', composed)
        first = f'nested/{composed}/one.txt'
        second = f'nested/{decomposed}/two.txt'
        source = self.tree('source', {first: b'x', second: b'y'})
        if (source / 'nested' / composed).samefile(source / 'nested' / decomposed):
            # APFS can only expose one spelling. Supply both as seen by the scanner.
            names = archives._Names(max_files=2)
            names.add(first, source_name=first)
            self.refuses('ARCHIVE_COLLISION', names.add, unicodedata.normalize('NFC', second),
                         source_name=second)
            return
        for suffix in FORMATS:
            with self.subTest(suffix=suffix):
                self.refuses('ARCHIVE_COLLISION', archives.pack, source, self.root / ('out' + suffix))

    def test_hard_linked_source_files_are_refused(self):
        internal = self.tree('internal', {'original.txt': b'x'})
        external = self.tree('external', {'ok.txt': b'y'})
        outside = self.write(b'z', 'outside.txt')
        try:
            os.link(internal / 'original.txt', internal / 'copy.txt')
            os.link(outside, external / 'linked.txt')
        except OSError:
            # On volumes without hard links, simulate the link count at open time.
            open_payload = archives.open_payload

            @contextlib.contextmanager
            def linked_payload(root, relative):
                with open_payload(root, relative) as (stream, info):
                    yield stream, mock.Mock(wraps=info, st_nlink=2)

            patcher = mock.patch.object(archives, 'open_payload', linked_payload)
            patcher.start()
            self.addCleanup(patcher.stop)

        for source in (internal, external):
            for suffix in FORMATS:
                with self.subTest(source=source.name, suffix=suffix):
                    self.refuses('ARCHIVE_LINK', archives.pack, source, self.root / (source.name + suffix))

    def test_links_are_refused(self):
        outside = self.tree('outside', {'secret.txt': b'secret'})
        cases = {'folder': outside}
        if os.name == 'nt':
            import _winapi
        else:
            cases.update(file=outside / 'secret.txt', dangling=self.root / 'missing')
        for label, target in cases.items():
            source = self.tree('with-' + label, {'sub/ok.txt': b'ok'})
            link = source / 'sub' / 'link'
            if os.name == 'nt':
                _winapi.CreateJunction(str(target), str(link))  # Needs no privilege, unlike a symlink.
            else:
                link.symlink_to(target)
            for suffix in FORMATS:
                with self.subTest(label=label, suffix=suffix):
                    report = self.refuses('ARCHIVE_LINK', archives.pack, source, self.root / ('o' + suffix))
                    self.assertEqual(report['asset'], 'sub/link')
            if os.name == 'nt':
                os.rmdir(link)
        root_link = self.root / 'root-link'
        if os.name == 'nt':
            _winapi.CreateJunction(str(outside), str(root_link))
            self.addCleanup(os.rmdir, root_link)
        else:
            root_link.symlink_to(outside, target_is_directory=True)
        self.refuses('ARCHIVE_SOURCE', archives.pack, root_link, self.root / 'o.zip')
        if os.name != 'nt':
            os.mkfifo(outside / 'pipe')
            self.refuses('ARCHIVE_TYPE', archives.pack, outside, self.root / 'o.zip')

    def test_names_that_collide_or_are_not_portable_are_refused(self):
        source = self.tree('source', {'a.txt': b'1', 'A.TXT': b'2'})
        if len(list(source.iterdir())) == 2:  # The filesystem is case-sensitive.
            self.refuses('ARCHIVE_COLLISION', archives.pack, source, self.root / 'o.zip')
        if os.name != 'nt':
            for name in ('back\\slash', 'co:lon', 'aux.txt', 'dot.', 'new\nline', ' space'):
                with self.subTest(name=name):
                    source = self.tree('source-' + str(len(name)) + name[0], {name: b''})
                    self.refuses('ARCHIVE_PATH', archives.pack, source, self.root / 'o.zip')

    def test_pack_limits(self):
        source = self.tree('source')
        size = sum(map(len, CONTENT.values()))
        archives.pack(source, self.root / 'fits.zip', max_files=5, max_bytes=size)
        self.refuses('ARCHIVE_LIMIT', archives.pack, source, self.root / 'o.zip', max_files=4)
        self.refuses('ARCHIVE_LIMIT', archives.pack, source, self.root / 'o.zip', max_bytes=size - 1)
        source = self.tree('small', {'a': b'x'})
        archives.pack(source, self.root / 'small.zip', max_files=1, max_bytes=1)
        for limits in (dict(max_files=0), dict(max_files=True), dict(max_files=archives.MAX_FILES + 1),
                       dict(max_bytes=-1), dict(max_bytes=1.5), dict(max_bytes=archives.MAX_BYTES + 1)):
            with self.subTest(limits=limits):
                self.refuses('ARCHIVE_LIMIT', archives.pack, source, self.root / 'o.zip', **limits)
                self.refuses('ARCHIVE_LIMIT', archives.extract, self.root / 'small.zip', self.root / 'out', **limits)

    def test_destination_rules(self):
        source = self.tree('source')
        existing = self.write(b'keep', 'existing.zip')
        self.refuses('ARCHIVE_EXISTS', archives.pack, source, existing)
        self.assertEqual(existing.read_bytes(), b'keep')
        self.refuses('ARCHIVE_DESTINATION', archives.pack, source, source / 'a' / 'o.zip')
        self.refuses('ARCHIVE_FORMAT', archives.pack, source, self.root / 'o.tar')
        self.refuses('ARCHIVE_SOURCE', archives.pack, self.root / 'missing', self.root / 'o.zip')
        self.refuses('ARCHIVE_SOURCE', archives.pack, existing, self.root / 'o.zip')

    def test_invalid_destinations_are_refused_before_creating_parents(self):
        archive = self.write(zip_bytes([('file', b'content')]))
        source = self.tree('source')
        missing = self.root / 'missing'
        for destination in (missing / '..', missing / 'out\0tail', Path('.'),
                            missing / 'bad\0parent' / 'out'):
            with self.subTest(operation='extract', destination=destination):
                self.refuses('ARCHIVE_DESTINATION', archives.extract, archive, destination, allow_empty_stage=False)
                self.assertFalse(missing.exists())
        self.refuses('ARCHIVE_DESTINATION', archives.pack, source,
                     missing / 'bad\0parent' / 'out.zip', allow_empty_stage=False)
        self.assertFalse(missing.exists())

        seps = tuple(sep for sep in (os.sep, os.altsep) if sep)
        for sep_index, sep in enumerate(seps):
            pack_cases = (
                (f'{self.root / f"release-{sep_index}-0.zip"}{sep}.', self.root / f'release-{sep_index}-0.zip'),
                (f'{self.root / f"release-{sep_index}-1.zip"}{sep}', self.root / f'release-{sep_index}-1.zip'),
                (f'{self.root / f"release-{sep_index}-2.zip"}{sep}{sep}', self.root / f'release-{sep_index}-2.zip'),
                (f'{self.root / f"release-{sep_index}-3.zip"}{sep}.{sep}', self.root / f'release-{sep_index}-3.zip'),
                (f'{missing / f"release-{sep_index}-4.zip"}{sep}.', missing),
                (f'{missing / f"release-{sep_index}-5.zip"}{sep}', missing),
                (f'{missing / f"release-{sep_index}-6.zip"}{sep}.{sep}', missing),
                (f'{missing}{sep}..', missing),
                (f'{missing}{sep}..{sep}', missing),
                ('.', None), (f'.{sep}', None), ('', None), (sep, None),
            )
            for raw, absent in pack_cases:
                with self.subTest(operation='pack', raw=raw):
                    self.refuses('ARCHIVE_DESTINATION', archives.pack, source, raw, allow_empty_stage=False)
                    if absent is not None:
                        self.assertFalse(absent.exists())

            extract_cases = (
                (f'{self.root / f"missing-{sep_index}-0"}{sep}.', self.root / f'missing-{sep_index}-0'),
                (f'{self.root / f"missing-{sep_index}-1"}{sep}.{sep}', self.root / f'missing-{sep_index}-1'),
                (f'{missing / f"out-{sep_index}-2"}{sep}.', missing),
                (f'{missing / f"out-{sep_index}-3"}{sep}.{sep}', missing),
                (f'{missing}{sep}..', missing),
                (f'{missing}{sep}..{sep}', missing),
                ('.', None), (f'.{sep}', None), ('', None), (sep, None),
            )
            for raw, absent in extract_cases:
                with self.subTest(operation='extract-raw', raw=raw):
                    self.refuses('ARCHIVE_DESTINATION', archives.extract, archive, raw, allow_empty_stage=False)
                    if absent is not None:
                        self.assertFalse(absent.exists())

            for index, raw_archive in enumerate((f'{archive}{sep}.', f'{archive}{sep}', f'{archive}{sep}.{sep}')):
                with self.subTest(operation='extract-archive', raw=raw_archive):
                    self.refuses('ARCHIVE_PATH', archives.extract, raw_archive, missing / f'out-{sep_index}-{index}',
                                 allow_empty_stage=False)
                    self.assertFalse(missing.exists())

        for index, suffix in enumerate(('/.', '/')):
            target = self.root / f'cli-release-{index}.zip'
            raw = f'{target}{suffix}'
            with self.subTest(operation='cli-pack', raw=raw):
                code, output, errors = self.run_cli('pack', source, raw)
                self.assertEqual((code, output, json.loads(errors)['error']['code']), (2, '', 'ARCHIVE_DESTINATION'))
                self.assertFalse(target.exists())

        # Trailing separator is valid for an extraction directory destination.
        result = archives.extract(archive, f'{self.root / "folder-out"}{os.sep}')
        self.assertEqual(result['files'][0]['path'], 'file')
        self.assertEqual((self.root / 'folder-out' / 'file').read_bytes(), b'content')

    def test_outer_stage_replacement_between_verification_and_publication(self):
        source = self.tree('source')
        original_read = archives._read

        for suffix in FORMATS:
            out_dir = self.root / ('pack-swap-' + suffix.strip('.'))
            out_dir.mkdir()
            destination = out_dir / ('release' + suffix)
            swapped = False

            def swap_pack_stage(*args, **kwargs):
                nonlocal swapped
                result = original_read(*args, **kwargs)
                wrapper = next(p for p in out_dir.iterdir() if p.name.startswith(('.archive-', '.file-')))
                if os.name == 'nt':
                    with self.assertRaises(PermissionError):
                        wrapper.rename(out_dir / 'moved-wrapper')
                else:
                    wrapper.rename(out_dir / 'moved-wrapper')
                    wrapper.mkdir()
                    (wrapper / 'payload').write_bytes(b'UNVERIFIED EVIL ARCHIVE')
                swapped = True
                return result

            with self.subTest(operation='pack', suffix=suffix):
                with mock.patch.object(archives, '_read', side_effect=swap_pack_stage):
                    packed = archives.pack(source, destination)
                self.assertTrue(swapped)
                published = destination.read_bytes()
                self.assertEqual(hashlib.sha256(published).hexdigest(), packed['sha256'])
                if os.name != 'nt':
                    foreign = next(p for p in out_dir.iterdir() if p.name.startswith('.archive-'))
                    self.assertEqual((foreign / 'payload').read_bytes(), b'UNVERIFIED EVIL ARCHIVE')
                    self.assertEqual(list((out_dir / 'moved-wrapper').iterdir()), [])

            clean_archive = self.root / ('clean' + suffix)
            clean_packed = archives.pack(source, clean_archive)
            extract_dir = self.root / ('extract-swap-' + suffix.strip('.'))
            extract_dir.mkdir()
            extracted_dest = extract_dir / 'extracted'
            swapped = False

            def swap_extract_stage(*args, **kwargs):
                nonlocal swapped
                result = original_read(*args, **kwargs)
                wrapper = next(p for p in extract_dir.iterdir() if p.name.startswith(('.archive-', '.file-')))
                if os.name == 'nt':
                    with self.assertRaises(PermissionError):
                        wrapper.rename(extract_dir / 'moved-wrapper')
                else:
                    wrapper.rename(extract_dir / 'moved-wrapper')
                    (wrapper / 'payload').mkdir(parents=True)
                    (wrapper / 'payload' / 'evil.txt').write_bytes(b'UNVERIFIED EVIL CONTENT')
                swapped = True
                return result

            with self.subTest(operation='extract', suffix=suffix):
                with mock.patch.object(archives, '_read', side_effect=swap_extract_stage):
                    result = archives.extract(clean_archive, extracted_dest, expected_sha256=clean_packed['sha256'])
                self.assertTrue(swapped)
                self.assertEqual(result['sha256'], clean_packed['sha256'])
                self.assertEqual({p.relative_to(extracted_dest).as_posix(): p.read_bytes()
                                  for p in extracted_dest.rglob('*') if p.is_file()}, CONTENT)
                if os.name != 'nt':
                    foreign = next(p for p in extract_dir.iterdir() if p.name.startswith('.archive-'))
                    self.assertEqual((foreign / 'payload' / 'evil.txt').read_bytes(), b'UNVERIFIED EVIL CONTENT')
                    self.assertEqual(list((extract_dir / 'moved-wrapper').iterdir()), [])

        if os.name != 'nt':
            fail_dir = self.root / 'fail-swap'
            fail_dir.mkdir()
            def swap_then_fail(*args, **kwargs):
                result = original_read(*args, **kwargs)
                wrapper = next(p for p in fail_dir.iterdir() if p.name.startswith('.archive-'))
                wrapper.rename(fail_dir / 'moved-wrapper')
                wrapper.mkdir()
                (wrapper / 'foreign.txt').write_bytes(b'keep foreign')
                return dict(result, files=[])

            with mock.patch.object(archives, '_read', side_effect=swap_then_fail):
                with self.assertRaises(RigError) as caught:
                    archives.pack(source, fail_dir / 'bad.zip')
            self.assertEqual(caught.exception.report['code'], 'ARCHIVE_VERIFY')
            self.assertFalse((fail_dir / 'bad.zip').exists())
            foreign = next(p for p in fail_dir.iterdir() if p.name.startswith('.archive-'))
            self.assertEqual((foreign / 'foreign.txt').read_bytes(), b'keep foreign')
            self.assertEqual(list((fail_dir / 'moved-wrapper').iterdir()), [])

            extract_fail_dir = self.root / 'extract-fail-swap'
            extract_fail_dir.mkdir()
            clean_zip = self.root / 'clean.zip'

            def swap_extract_then_fail(*args, **kwargs):
                wrapper = next(p for p in extract_fail_dir.iterdir() if p.name.startswith('.archive-'))
                wrapper.rename(extract_fail_dir / 'moved-wrapper')
                (wrapper / 'payload').mkdir(parents=True)
                (wrapper / 'payload' / 'foreign.txt').write_bytes(b'keep foreign extract')
                return original_read(*args, **kwargs)

            with mock.patch.object(archives, '_read', side_effect=swap_extract_then_fail):
                with self.assertRaises(RigError) as caught:
                    archives.extract(clean_zip, extract_fail_dir / 'out', expected_sha256='0' * 64)
            self.assertEqual(caught.exception.report['code'], 'ARCHIVE_HASH')
            self.assertFalse((extract_fail_dir / 'out').exists())
            foreign = next(p for p in extract_fail_dir.iterdir() if p.name.startswith('.archive-'))
            self.assertEqual((foreign / 'payload' / 'foreign.txt').read_bytes(), b'keep foreign extract')
            self.assertEqual(list((extract_fail_dir / 'moved-wrapper').iterdir()), [])

    def test_posix_cleanup_failure_preserves_published_receipts(self):
        if os.name != 'posix':
            return
        source = self.tree('source', {'note.txt': b'hello'})
        (source / 'empty').mkdir()
        reference = self.root / 'reference' / 'packed.zip'
        packed = archives.pack(source, reference)
        extracted = archives.extract(reference, self.root / 'reference' / 'out')
        close = os.close

        for operation, original, name, expected in (
                (archives.pack, source, 'packed.zip', packed),
                (archives.extract, reference, 'out', extracted)):
            for failure in ('close', 'stage'):
                destination = self.root / failure / name
                error = OSError('cleanup failed')

                def fail_close(fd):
                    published = destination.exists() and os.path.samestat(os.fstat(fd), destination.stat())
                    close(fd)
                    if published:
                        raise error

                with self.subTest(operation=operation.__name__, failure=failure):
                    if failure == 'close':
                        with mock.patch.object(os, 'close', fail_close), self.assertRaises(OSError) as caught:
                            operation(original, destination)
                        self.assertIsInstance(caught.exception, archives.ArchivePublicationCleanupError)
                        self.assertIs(caught.exception.__cause__, error)
                        self.assertTrue(caught.exception.committed)
                        self.assertEqual(caught.exception.receipt, expected)
                    else:
                        with mock.patch.object(archives.atomic_publish, '_clear_private_directory_fd',
                                               side_effect=error):
                            code, output, errors = self.run_cli(operation.__name__, original, destination)
                        report = json.loads(errors)
                        self.assertEqual((code, output, report['ok']), (2, '', False))
                        self.assertEqual(report['error']['code'], 'ARCHIVE_IO')
                        self.assertEqual(report['error']['cause'], str(error))
                        self.assertTrue(report['committed'])
                        self.assertEqual(report['receipt'], expected)
                    if operation is archives.pack:
                        self.assertEqual(destination.read_bytes(), reference.read_bytes())
                    else:
                        self.assertEqual((destination / 'note.txt').read_bytes(), b'hello')

    def test_failed_rename_does_not_report_a_commit(self):
        if os.name != 'posix':
            return
        source = self.tree('source', {'note.txt': b'hello'})
        archive = self.root / 'source.zip'
        archives.pack(source, archive)
        for command, original, name in (('pack', source, 'new.zip'), ('extract', archive, 'out')):
            with self.subTest(command=command), mock.patch.object(
                    archives, 'rename_no_replace_at', side_effect=OSError('rename failed')):
                code, output, errors = self.run_cli(command, original, self.root / name)
                self.assertEqual((code, output), (2, ''))
                expected = dict(code='ARCHIVE_IO', message='rename failed')
                self.assertEqual(json.loads(errors), dict(ok=False, error=expected))
                self.assertFalse((self.root / name).exists())

    def test_windows_staging_contract_uses_protected_helpers(self):
        if os.name == 'nt':
            return
        import atomic_publish as atomic
        import atomic_windows as windows
        source = self.tree('win-source', {'a/b.txt': b'hello'})
        out_dir = self.root / 'win-out'
        out_dir.mkdir()
        published_file = out_dir / 'packed.zip'
        published_dir = out_dir / 'extracted'
        events = []
        release_error = None

        def publish(stage, path, dest):
            os.rename(path, dest)
            stage.published = True
            if release_error:
                raise release_error

        @contextlib.contextmanager
        def fake_pin(parent):
            events.append(('pin', Path(parent)))
            yield mock.Mock(path=Path(parent))

        @contextlib.contextmanager
        def fake_private_file(parent):
            events.append(('private_file', Path(parent)))
            stage_file = Path(parent) / '.win-stage-file'
            fd = os.open(stage_file, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                def publish_to(dest):
                    events.append(('publish_file', Path(dest)))
                    publish(stage, stage_file, dest)
                stage = mock.Mock(fd=fd, publish_to=publish_to, published=False)
                yield stage
            finally:
                os.close(fd)
                stage_file.unlink(missing_ok=True)

        @contextlib.contextmanager
        def fake_private_stage(parent, **policies):
            events.append(('private_stage', Path(parent), policies.get('prefix')))
            stage_dir = Path(parent) / '.win-stage-dir'
            stage_dir.mkdir()
            def publish_to(dest):
                events.append(('publish_dir', Path(dest)))
                publish(stage, stage_dir, dest)
            stage = mock.Mock(path=stage_dir, publish_to=publish_to, published=False)
            yield stage

        def fake_validate(dest):
            events.append(('validate', Path(dest)))
            return Path(dest)

        with (mock.patch.object(archives, '_is_windows', return_value=True),
              mock.patch.object(atomic, 'windows_private_stage_supported', return_value=True),
              mock.patch.object(windows, 'validate_destination', side_effect=fake_validate),
              mock.patch.object(windows, 'pinned_directory', fake_pin),
              mock.patch.object(windows, 'private_file', fake_private_file),
              mock.patch.object(archives, 'windows_private_stage', fake_private_stage)):
            packed = archives.pack(source, published_file)
            extracted = archives.extract(published_file, published_dir, expected_sha256=packed['sha256'])

            # publish_to can raise while releasing the inner parent pin after rename.
            for operation, original, destination, expected in (
                    (archives.pack, source, published_file, packed),
                    (archives.extract, published_file, published_dir, extracted)):
                with self.subTest(operation=operation.__name__):
                    release_error = OSError('parent release failed')
                    target = out_dir / 'another' / destination.name
                    with self.assertRaises(OSError) as caught:
                        operation(original, target)
                    self.assertTrue(target.exists())
                    self.assertIsInstance(caught.exception, archives.ArchivePublicationCleanupError)
                    self.assertIs(caught.exception.__cause__, release_error)
                    self.assertTrue(caught.exception.committed)
                    self.assertEqual(caught.exception.receipt, expected)

                    # The same call can fail before the handle is renamed.
                    failure = OSError('rename failed')
                    target = out_dir / 'failed' / destination.name
                    with mock.patch.object(os, 'rename', side_effect=failure), self.assertRaises(OSError) as caught:
                        operation(original, target)
                    self.assertIs(caught.exception, failure)
                    self.assertFalse(target.exists())
        self.assertEqual(extracted['sha256'], packed['sha256'])
        self.assertEqual((published_dir / 'a' / 'b.txt').read_bytes(), b'hello')
        self.assertIn(('validate', published_file.resolve()), events)
        self.assertIn(('validate', published_dir.resolve()), events)
        self.assertLess(events.index(('validate', published_file.resolve())),
                        events.index(('private_file', out_dir.resolve())))
        self.assertLess(events.index(('validate', published_dir.resolve())),
                        events.index(('private_stage', out_dir.resolve(), '.archive-')))
        self.assertIn(('private_file', out_dir.resolve()), events)
        self.assertIn(('publish_file', published_file.resolve()), events)
        self.assertIn(('private_stage', out_dir.resolve(), '.archive-'), events)
        self.assertIn(('publish_dir', published_dir.resolve()), events)

    def test_posix_backslash_destination_leaf_is_refused_before_staging(self):
        if os.name == 'nt':
            return
        archive = self.write(zip_bytes([('file', b'content')]))
        source = self.tree('source', {'file': b'content'})
        missing = self.root / 'missing'
        invalid = missing / 'a\\b'
        for dest in (invalid, str(invalid), f'{invalid}/', missing / '\\'):
            with self.subTest(operation='extract-api', dest=dest):
                self.refuses('ARCHIVE_DESTINATION', archives.extract, archive, dest, allow_empty_stage=False)
                self.assertFalse(missing.exists())
        for raw in (invalid, f'{invalid}/'):
            with self.subTest(operation='extract-cli', dest=raw):
                code, output, errors = self.run_cli('extract', archive, raw)
                self.assertEqual((code, output, json.loads(errors)['error']['code']), (2, '', 'ARCHIVE_DESTINATION'))
                self.assertFalse(missing.exists())
        with self.subTest(operation='pack-api'):
            self.refuses('RIG_PATH', archives.pack, source, missing / 'a\\b.zip', allow_empty_stage=False)
            self.assertFalse(missing.exists())
        with self.subTest(operation='pack-cli'):
            code, output, errors = self.run_cli('pack', source, missing / 'a\\b.zip')
            self.assertEqual((code, output, json.loads(errors)['error']['code']), (2, '', 'RIG_PATH'))
            self.assertFalse(missing.exists())
        # A backslash in a POSIX parent folder is still allowed when the leaf is valid.
        parent_with_backslash = self.root / 'dir\\with' / 'out'
        result = archives.extract(archive, parent_with_backslash)
        self.assertEqual(result['files'][0]['path'], 'file')
        self.assertEqual((parent_with_backslash / 'file').read_bytes(), b'content')

    def test_windows_invalid_destinations_are_refused_before_creating_parents(self):
        import atomic_publish as atomic
        import atomic_windows as windows
        archive = self.write(zip_bytes([('file', b'content')]))
        source = self.tree('win-invalid-source', {'file': b'content'})
        missing = self.root / 'missing'
        extract_targets = (
            missing / 'CON',
            missing / 'NUL .dir',
            missing / 'out.',
            f'{missing / "out."}{os.sep}',
            missing / 'out ',
            missing / 'out?',
            missing / 'COM\u00b9',
            missing / 'bad.' / 'out',
            'C:relative',
            '//server/share/missing/out',
        )
        pack_targets = (
            missing / 'COM\u00b9' / 'out.zip',
            missing / 'LPT\u00b9' / 'out.tar.gz',
            missing / 'NUL .dir' / 'out.zip',
            missing / 'bad.' / 'out.zip',
            'C:relative/out.zip',
            '//server/share/missing/out.zip',
        )
        if os.name == 'nt':
            extract_targets += (r'\\server\share\missing\out',)
            pack_targets += (r'\\server\share\missing\out.zip',)

        class _DrivePath:
            def __init__(self, raw):
                self._raw = os.fspath(raw)

            def absolute(self):
                if self._raw.startswith('//') or self._raw.startswith('\\\\'):
                    return PureWindowsPath(self._raw)
                if self._raw.startswith('/'):
                    return PureWindowsPath('C:\\' + self._raw.lstrip('/').replace('/', '\\'))
                return PureWindowsPath(self._raw)

        with contextlib.ExitStack() as stack:
            if os.name != 'nt':
                stack.enter_context(mock.patch.object(archives, '_is_windows', return_value=True))
                stack.enter_context(mock.patch.object(atomic, 'windows_private_stage_supported', return_value=True))
                stack.enter_context(mock.patch.object(windows, 'Path', _DrivePath))
                stack.enter_context(mock.patch.object(
                    windows, 'pinned_directory',
                    side_effect=AssertionError('staging started for invalid Windows destination')))
                # Confirm the drive adapter admits ordinary resolved destinations.
                self.assertEqual(windows.validate_destination(self.root / 'valid-out').name, 'valid-out')

            for target in extract_targets:
                with self.subTest(operation='extract', target=target):
                    self.refuses('ARCHIVE_DESTINATION', archives.extract, archive, target, allow_empty_stage=False)
                    self.assertFalse(missing.exists())
            for target in pack_targets:
                with self.subTest(operation='pack', target=target):
                    self.refuses('ARCHIVE_DESTINATION', archives.pack, source, target, allow_empty_stage=False)
                    self.assertFalse(missing.exists())
            for op, first, target in (('extract', archive, missing / 'out.'),
                                      ('pack', source, missing / 'COM\u00b9' / 'out.zip')):
                with self.subTest(operation=f'cli-{op}', target=target):
                    code, output, errors = self.run_cli(op, first, target)
                    self.assertEqual((code, output, json.loads(errors)['error']['code']),
                                     (2, '', 'ARCHIVE_DESTINATION'))
                    self.assertFalse(missing.exists())

    def test_windows_relative_parent_destinations(self):
        import atomic_publish as atomic
        import atomic_windows as windows

        workspace = self.root / 'win-rel'
        work = workspace / 'work'
        src = work / 'src'
        deep = work / 'sub'
        src.mkdir(parents=True)
        deep.mkdir(parents=True)
        (work / 'root.txt').write_bytes(b'root-data')
        (src / 'file.txt').write_bytes(b'src-data')

        class _DrivePath:
            def __init__(self, raw):
                self._raw = os.fspath(raw)

            def absolute(self):
                if self._raw.startswith('//') or self._raw.startswith('\\\\'):
                    return PureWindowsPath(self._raw)
                if self._raw.startswith('/'):
                    return PureWindowsPath('C:\\' + self._raw.lstrip('/').replace('/', '\\'))
                return PureWindowsPath(self._raw)

        @contextlib.contextmanager
        def fake_pin(parent):
            yield mock.Mock(path=Path(parent))

        @contextlib.contextmanager
        def fake_private_file(parent):
            stage_file = Path(parent) / '.win-rel-stage-file'
            fd = os.open(stage_file, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                def publish_to(dest):
                    os.rename(stage_file, dest)
                yield mock.Mock(fd=fd, publish_to=publish_to)
            finally:
                os.close(fd)
                stage_file.unlink(missing_ok=True)

        @contextlib.contextmanager
        def fake_private_stage(parent, **policies):
            stage_dir = Path(parent) / '.win-rel-stage-dir'
            stage_dir.mkdir()
            def publish_to(dest):
                os.rename(stage_dir, dest)
            yield mock.Mock(path=stage_dir, publish_to=publish_to)

        with contextlib.ExitStack() as stack:
            if os.name != 'nt':
                stack.enter_context(mock.patch.object(archives, '_is_windows', return_value=True))
                stack.enter_context(mock.patch.object(atomic, 'windows_private_stage_supported', return_value=True))
                stack.enter_context(mock.patch.object(windows, 'Path', _DrivePath))
                stack.enter_context(mock.patch.object(windows, 'pinned_directory', fake_pin))
                stack.enter_context(mock.patch.object(windows, 'private_file', fake_private_file))
                stack.enter_context(mock.patch.object(archives, 'windows_private_stage', fake_private_stage))

            with _chdir(work):
                packed_dot = archives.pack('.', '../deliverables.zip')
                self.assertTrue((workspace / 'deliverables.zip').is_file())
                packed_src = archives.pack('src', '../out.zip')
                self.assertTrue((workspace / 'out.zip').is_file())
                packed_nested = archives.pack('src', '../nested/out.tar.gz')
                self.assertTrue((workspace / 'nested' / 'out.tar.gz').is_file())

                extracted = archives.extract('../deliverables.zip', '../out', expected_sha256=packed_dot['sha256'])
                self.assertEqual(extracted['sha256'], packed_dot['sha256'])
                self.assertEqual((workspace / 'out' / 'root.txt').read_bytes(), b'root-data')
                self.assertEqual((workspace / 'out' / 'src' / 'file.txt').read_bytes(), b'src-data')

                extracted_nested = archives.extract('../out.zip', '../missing/out',
                                                    expected_sha256=packed_src['sha256'])
                self.assertEqual(extracted_nested['sha256'], packed_src['sha256'])
                self.assertEqual((workspace / 'missing' / 'out' / 'file.txt').read_bytes(), b'src-data')

                extracted_sep = archives.extract('../nested/out.tar.gz', f'../out-sep{os.sep}',
                                                 expected_sha256=packed_nested['sha256'])
                self.assertEqual(extracted_sep['sha256'], packed_nested['sha256'])
                self.assertEqual((workspace / 'out-sep' / 'file.txt').read_bytes(), b'src-data')

                if os.name == 'nt':
                    packed_bs = archives.pack('.', '..\\deliverables-bs.zip')
                    extracted_bs = archives.extract('..\\deliverables-bs.zip', '..\\out-bs',
                                                    expected_sha256=packed_bs['sha256'])
                    self.assertEqual(extracted_bs['sha256'], packed_bs['sha256'])
                    self.assertEqual((workspace / 'out-bs' / 'root.txt').read_bytes(), b'root-data')

                code, output, errors = self.run_cli('pack', '.', '../cli-deliverables.zip')
                self.assertEqual((code, errors), (0, ''))
                cli_packed = json.loads(output)
                code, output, errors = self.run_cli('extract', '../cli-deliverables.zip', '../cli-out',
                                                    '--sha256', cli_packed['sha256'])
                self.assertEqual((code, errors), (0, ''))
                self.assertEqual((workspace / 'cli-out' / 'root.txt').read_bytes(), b'root-data')

                # Invalid relative '..' destinations and drive-relative paths stay refused before creating parents.
                missing_bad = workspace / 'missing-bad'
                drive = work.drive or 'C:'
                invalid_extract = ('../missing-bad/out.', '../missing-bad/out ', '../missing-bad/bad./out',
                                   '../missing-bad/CON', f'{drive}../out', f'{drive}relative',
                                   'C:../out', 'C:relative')
                for target in dict.fromkeys(invalid_extract):
                    with self.subTest(operation='extract-invalid', target=target):
                        self.refuses('ARCHIVE_DESTINATION', archives.extract, '../out.zip', target,
                                     allow_empty_stage=False)
                        self.assertFalse(missing_bad.exists())
                invalid_pack = ('../missing-bad/COM\u00b9/out.zip', '../missing-bad/bad./out.zip',
                                f'{drive}../out.zip', f'{drive}relative/out.zip',
                                'C:../out.zip', 'C:relative/out.zip')
                if os.name == 'nt':
                    invalid_pack += (f'{drive}out.zip', 'C:out.zip')
                for target in dict.fromkeys(invalid_pack):
                    with self.subTest(operation='pack-invalid', target=target):
                        self.refuses('ARCHIVE_DESTINATION', archives.pack, 'src', target,
                                     allow_empty_stage=False)
                        self.assertFalse(missing_bad.exists())

            with _chdir(deep):
                packed_deep = archives.pack('../src', '../../deep-out.zip')
                self.assertTrue((workspace / 'deep-out.zip').is_file())
                extracted_deep = archives.extract('../../deep-out.zip', '../../deep-out',
                                                  expected_sha256=packed_deep['sha256'])
                self.assertEqual(extracted_deep['sha256'], packed_deep['sha256'])
                self.assertEqual((workspace / 'deep-out' / 'file.txt').read_bytes(), b'src-data')

    def test_staging_fails_closed_when_protected_staging_is_unavailable(self):
        import atomic_publish as atomic
        source = self.tree('source', {'a.txt': b'hello'})
        archive = self.write(zip_bytes([('a.txt', b'hello')]))
        out_dir = self.root / 'unsupported'
        out_dir.mkdir()
        if os.name == 'nt':
            import atomic_windows as windows
            windows._api.cache_clear()
            try:
                with mock.patch.object(windows, 'supported', return_value=False):
                    for op, args in ((archives.pack, (source, out_dir / 'missing' / 'o.zip')),
                                     (archives.extract, (archive, out_dir / 'missing' / 'out'))):
                        with self.assertRaises(OSError) as caught:
                            op(*args)
                        self.assertEqual(caught.exception.errno, errno.ENOTSUP)
            finally:
                windows._api.cache_clear()
        else:
            with mock.patch.object(atomic, 'private_stage_fd_supported', return_value=False):
                for op, args in ((archives.pack, (source, out_dir / 'missing' / 'o.zip')),
                                 (archives.extract, (archive, out_dir / 'missing' / 'out'))):
                    with self.assertRaises(OSError) as caught:
                        op(*args)
                    self.assertEqual(caught.exception.errno, errno.ENOTSUP)
        self.assertEqual(list(out_dir.iterdir()), [])

    def test_pack_refuses_nonportable_archive_names(self):
        source = self.tree('source', {'file': b'content'})
        for name in ('aux.zip', 'CON.tar.gz', 'bad?.tgz'):
            with self.subTest(name=name):
                self.refuses('RIG_PATH', archives.pack, source, self.root / name)

    def test_windows_device_archive_names_are_refused_before_creating_parents(self):
        source = self.tree('source', {'file': b'content'})
        reserved = (
            'COM\u00b9.zip', 'COM\u00b2.tar.gz', 'COM\u00b3.tgz',
            'LPT\u00b9.zip', 'LPT\u00b2.tgz', 'LPT\u00b3.tar.gz',
            'com\u00b9.zip', 'lpt\u00b2.tgz', 'COM0.zip', 'LPT0.tgz',
        )
        for index, name in enumerate(reserved):
            missing_pack = self.root / f'missing-pack-{index}'
            with self.subTest(operation='pack', name=name):
                self.refuses('RIG_PATH', archives.pack, source, missing_pack / name, allow_empty_stage=False)
                self.assertFalse(missing_pack.exists())
            missing_extract = self.root / f'missing-extract-{index}'
            with self.subTest(operation='extract-missing', name=name):
                self.refuses('RIG_PATH', archives.extract, self.root / name,
                             missing_extract / 'out', allow_empty_stage=False)
                self.assertFalse(missing_extract.exists())
        if os.name != 'nt':
            real_zip = self.write(zip_bytes([('file', b'content')]), 'COM\u00b9.zip')
            real_tgz = self.write(tar_bytes([('file', b'content')]), 'LPT\u00b2.tgz')
            for index, archive in enumerate((real_zip, real_tgz)):
                missing_existing = self.root / f'missing-existing-{index}'
                with self.subTest(operation='extract-existing', name=archive.name):
                    self.refuses('RIG_PATH', archives.extract, archive,
                                 missing_existing / 'out', allow_empty_stage=False)
                    self.assertFalse(missing_existing.exists())
            for index, (op, first, leaf) in enumerate((('pack', source, 'COM\u00b9.zip'),
                                                       ('extract', real_tgz, 'out'))):
                missing_cli = self.root / f'missing-cli-{index}'
                target = missing_cli / leaf
                with self.subTest(operation=f'cli-{op}', target=target):
                    code, output, errors = self.run_cli(op, first, target)
                    self.assertEqual((code, output, json.loads(errors)['error']['code']), (2, '', 'RIG_PATH'))
                    self.assertFalse(missing_cli.exists())
        for name in ('COM10.zip', 'LPT10.tgz'):
            with self.subTest(operation='allowed', name=name):
                packed = archives.pack(source, self.root / name)
                extracted = archives.extract(self.root / name, self.root / ('out-' + name),
                                             expected_sha256=packed['sha256'])
                self.assertEqual(extracted['files'][0]['path'], 'file')

    def test_windows_device_names_with_spaces_before_dot_are_refused(self):
        source = self.tree('space-source', {'file.txt': b'content'})
        member_cases = (
            'NUL .txt', 'NUL   .txt', 'CON .dir/file.txt', 'sub/COM\u00b9 .txt',
            'lpt0 .a.b', 'CONIN$ .txt', 'CONOUT$ .txt',
        )
        for index, member in enumerate(member_cases):
            for build in (zip_bytes, tar_bytes):
                with self.subTest(operation='extract-member', member=member, build=build.__name__):
                    self.refuses_archive('ARCHIVE_PATH', build([('ok.txt', b'ok'), (member, b'bad')]),
                                         destination=f'space-out-{index}-{build.__name__}')
            if os.name != 'nt':
                tree = self.tree(f'space-member-{index}', {member: b'bad'})
                for suffix in FORMATS:
                    with self.subTest(operation='pack-member', member=member, suffix=suffix):
                        self.refuses('ARCHIVE_PATH', archives.pack, tree,
                                     self.root / f'space-member-{index}{suffix}', allow_empty_stage=False)

        archive_cases = ('CON .zip', 'CON   .tar.gz', 'NUL .tgz', 'COM\u00b9 .zip', 'lpt0 .tgz', 'CONIN$ .zip')
        for index, name in enumerate(archive_cases):
            missing_pack = self.root / f'space-pack-missing-{index}'
            with self.subTest(operation='pack-archive-name', name=name):
                self.refuses('RIG_PATH', archives.pack, source, missing_pack / name, allow_empty_stage=False)
                self.assertFalse(missing_pack.exists())
            missing_extract = self.root / f'space-extract-missing-{index}'
            with self.subTest(operation='extract-archive-name-missing', name=name):
                self.refuses('RIG_PATH', archives.extract, self.root / name,
                             missing_extract / 'out', allow_empty_stage=False)
                self.assertFalse(missing_extract.exists())

        if os.name != 'nt':
            con_zip = self.write(zip_bytes([('file.txt', b'content')]), 'CON .zip')
            con_tgz = self.write(tar_bytes([('file.txt', b'content')]), 'CON .tar.gz')
            for index, archive in enumerate((con_zip, con_tgz)):
                missing_existing = self.root / f'space-existing-missing-{index}'
                with self.subTest(operation='extract-archive-name-existing', name=archive.name):
                    self.refuses('RIG_PATH', archives.extract, archive,
                                 missing_existing / 'out', allow_empty_stage=False)
                    self.assertFalse(missing_existing.exists())
            for index, (op, first, leaf) in enumerate((('pack', source, 'CON .zip'),
                                                       ('extract', con_zip, 'out'))):
                missing_cli = self.root / f'space-cli-missing-{index}'
                target = missing_cli / leaf
                with self.subTest(operation=f'cli-{op}', target=target):
                    code, output, errors = self.run_cli(op, first, target)
                    self.assertEqual((code, output, json.loads(errors)['error']['code']), (2, '', 'RIG_PATH'))
                    self.assertFalse(missing_cli.exists())

        # Non-device names with spaces before the first dot remain allowed.
        allowed_tree = self.tree('space-allowed', {'NULL .txt': b'ok', 'COM10 .txt': b'ok'})
        packed = archives.pack(allowed_tree, self.root / 'COM10 .zip')
        extracted = archives.extract(self.root / 'COM10 .zip', self.root / 'space-allowed-out',
                                     expected_sha256=packed['sha256'])
        self.assertEqual([entry['path'] for entry in extracted['files']], ['COM10 .txt', 'NULL .txt'])

    def test_pack_refuses_destination_under_source_case_alias(self):
        source = self.tree('Art', {'a.txt': b'hello'})
        (source / 'existing').mkdir()
        alias = self.root / 'art'
        if alias.exists() and alias.samefile(source):
            with _chdir(self.root):
                for target in (Path('art/release.zip'), Path('art/missing/release.zip'),
                               Path('art/existing/missing/release.zip')):
                    with self.subTest(target=target):
                        self.refuses('ARCHIVE_DESTINATION', archives.pack, 'Art', target, allow_empty_stage=False)
                        self.assertFalse(target.parent.exists() and target.parent.name == 'missing')
            return
        # Case-sensitive volume: distinct directories with different casing still work.
        alias.mkdir()
        for target in (alias / 'release.zip', alias / 'nested' / 'release.zip'):
            with self.subTest(distinct=target):
                result = archives.pack(source, target)
                self.assertTrue(target.is_file())
                self.assertEqual(result['files'][0]['path'], 'a.txt')
        self.assertFalse((source / 'release.zip').exists())
        # Simulate a case-insensitive POSIX volume where resolve() preserves both spellings.
        aliased_source = self.tree('Models', {'m.txt': b'data'})
        aliased_dir = self.root / 'models'
        (aliased_dir / 'existing').mkdir(parents=True)
        resolved_source = aliased_source.resolve()
        resolved_alias = aliased_dir.resolve()
        orig_stat = Path.stat

        def alias_stat(path, *args, **kwargs):
            return orig_stat(resolved_source if path == resolved_alias else path, *args, **kwargs)

        with mock.patch.object(Path, 'stat', alias_stat), _chdir(self.root):
            for target in (Path('models/release.zip'), Path('models/missing/release.zip'),
                           Path('models/existing/missing/release.zip')):
                with self.subTest(simulated=target):
                    self.refuses('ARCHIVE_DESTINATION', archives.pack, 'Models', target, allow_empty_stage=False)
                    self.assertFalse(target.parent.exists() and target.parent.name == 'missing')

    def test_pack_refuses_bind_mount_of_nested_source_directory(self):
        source = self.tree('art', {'work/frame.png': b'frame'})
        releases = source / 'work' / 'releases'
        releases.mkdir()
        exports = self.root / 'exports'
        exports.mkdir()
        mount = exports.resolve()
        original_stat = Path.stat

        # A bind mount keeps its own path and parents but shares directory identity.
        def mounted_stat(path, *args, **kwargs):
            return original_stat(releases if path == mount else path, *args, **kwargs)

        with mock.patch.object(Path, 'stat', mounted_stat):
            for target in (exports / 'one.zip', exports / 'new' / 'sub' / 'two.tar.gz'):
                with self.subTest(target=target):
                    self.refuses('ARCHIVE_DESTINATION', archives.pack, source, target, allow_empty_stage=False)

            # Only a higher ancestor of this destination aliases a scanned folder.
            (exports / 'existing').mkdir()
            (releases / 'existing').mkdir()
            self.refuses('ARCHIVE_DESTINATION', archives.pack, source,
                         exports / 'existing' / 'new' / 'three.tgz', allow_empty_stage=False)

    def test_invalid_inputs_are_refused_before_staging(self):
        missing = self.root / 'missing'
        with self.subTest(name=''), _chdir(self.tree('cwd', {'file': b'content'})):
            self.refuses('ARCHIVE_SOURCE', archives.pack, '', self.root / 'out.zip', allow_empty_stage=False)
        for name in ('aux.zip', 'bad?.tgz', 'bad\0.zip'):
            with self.subTest(name=name):
                code = 'ARCHIVE_PATH' if '\0' in name else 'RIG_PATH'
                self.refuses(code, archives.extract, self.root / name, missing / 'out', allow_empty_stage=False)
        self.refuses('RIG_MISSING_ASSET', archives.extract, self.root / 'absent.zip',
                     missing / 'out', allow_empty_stage=False)

    def test_destination_component_limits_are_checked_before_staging(self):
        archive = self.write(zip_bytes([('file', b'content')]))
        source = self.tree('source', {'file': b'content'})
        missing = self.root / 'missing'
        for action, arg, name in ((archives.pack, source, 'x' * 252 + '.zip'),
                                  (archives.extract, archive, 'x' * 256)):
            for target in (missing / name, missing / ('d' * 256) / 'out.zip'):
                with self.subTest(action=action.__name__, leaf=target.name):
                    self.refuses('ARCHIVE_DESTINATION', action, arg, target, allow_empty_stage=False)

    def test_unresolvable_parents_are_not_silently_collapsed(self):
        if os.name == 'nt':
            return  # Win32 collapses parent traversal before filesystem lookup.
        archive = self.write(zip_bytes([('file', b'right')]), 'release.zip')
        source = self.tree('source', {'file': b'content'})
        loop = self.root / 'loop'
        loop.symlink_to(loop)
        for index, parent in enumerate((self.root / 'absent' / '..', archive / '..', loop)):
            for op, arg, dest, code in (
                    ('pack', source, parent / f'out-{index}.zip', 'ARCHIVE_DESTINATION'),
                    ('extract', archive, parent / f'out-{index}', 'ARCHIVE_DESTINATION'),
                    ('extract', parent / archive.name, self.root / 'missing' / str(index), 'ARCHIVE_PATH')):
                with self.subTest(parent=parent, op=op, code=code):
                    before = set(self.root.iterdir())
                    status, output, errors = self.run_cli(op, arg, dest)
                    self.assertEqual((status, output), (2, ''))
                    self.assertEqual(json.loads(errors)['error']['code'], code)
                    self.assertEqual(set(self.root.iterdir()), before)

    def test_parent_after_directory_link(self):
        projects = self.root / 'projects'
        (projects / 'current').mkdir(parents=True)
        link = self.root / 'link'
        parent = link / '..'
        if os.name == 'nt':
            import _winapi
            _winapi.CreateJunction(str(projects / 'current'), str(link))
            self.addCleanup(os.rmdir, link)
            # Win32 normalizes .. before following junctions.
            selected, other = self.root, projects
        else:
            link.symlink_to(projects / 'current', target_is_directory=True)
            selected, other = projects, self.root
        self.assertTrue(parent.samefile(selected))
        source = self.tree('source', {'file': b'content'})
        with self.subTest(operation='pack'):
            archives.pack(source, parent / 'packed.zip')
            self.assertTrue((selected / 'packed.zip').is_file())
            self.assertFalse((other / 'packed.zip').exists())

        (other / 'release.zip').write_bytes(zip_bytes([('file', b'wrong')]))
        (selected / 'release.zip').write_bytes(zip_bytes([('file', b'right')]))
        with self.subTest(operation='read'):
            archives.extract(parent / 'release.zip', self.root / 'read')
            self.assertEqual((self.root / 'read/file').read_bytes(), b'right')
        with self.subTest(operation='publish'):
            archives.extract(selected / 'release.zip', parent / 'out')
            self.assertEqual((selected / 'out/file').read_bytes(), b'right')
            self.assertFalse((other / 'out').exists())

    def test_empty_folders_are_counted_not_stored(self):
        source = self.tree('source', {'a.txt': b'x'})
        (source / 'empty/inner').mkdir(parents=True)
        result = archives.pack(source, self.root / 'o.tgz')
        self.assertEqual((result['empty_folders_omitted'], len(result['files'])), (1, 1))
        self.refuses('ARCHIVE_EMPTY', archives.pack, source / 'empty', self.root / 'o.zip')

    def test_a_file_that_changes_while_it_is_packed_stops_the_archive(self):
        source = self.tree('source', {'a.bin': b'x' * 200_000})
        read = archives._HashingReader.read

        def grow(reader, size):
            with open(source / 'a.bin', 'ab') as stream:
                stream.write(b'more')
            return read(reader, size)

        for suffix in FORMATS:
            with mock.patch.object(archives._HashingReader, 'read', grow):
                self.refuses('RIG_PAYLOAD_CHANGED', archives.pack, source, self.root / ('o' + suffix))

    def test_an_archive_that_does_not_read_back_is_not_published(self):
        source = self.tree('source')
        read = archives._read
        with mock.patch.object(archives, '_read', lambda *args: dict(read(*args), files=[])):
            self.refuses('ARCHIVE_VERIFY', archives.pack, source, self.root / 'o.zip')

    # Extracting

    def test_round_trip_restores_content_and_repacks_to_the_same_bytes(self):
        source = self.tree('source')
        (source / 'a/b/c.json').chmod(0o755)
        for suffix in FORMATS:
            with self.subTest(suffix=suffix):
                packed = archives.pack(source, self.root / ('o' + suffix))
                out = self.root / ('out' + suffix)
                result = archives.extract(self.root / ('o' + suffix), out, expected_sha256=packed['sha256'])
                self.assertEqual({path.relative_to(out).as_posix(): path.read_bytes()
                                  for path in out.rglob('*') if path.is_file()}, CONTENT)
                self.assertEqual({key: packed[key] for key in result}, result)
                self.assertEqual([record['path'] for record in result['files'] if record['executable']],
                                 [] if os.name == 'nt' else ['a/b/c.json'])
                self.assertEqual(archives.pack(out, self.root / ('again' + suffix))['sha256'], packed['sha256'])
                self.refuses('ARCHIVE_EXISTS', archives.extract, self.root / ('o' + suffix), out)
        # The inventory digest does not depend on the format.
        self.assertEqual(archives.pack(source, self.root / 'x.tgz')['inventory_sha256'],
                         archives.pack(source, self.root / 'x.zip')['inventory_sha256'])

    def test_expected_digest_is_enforced(self):
        payload = zip_bytes([('a.txt', b'x')])
        self.refuses_archive('ARCHIVE_HASH', payload, expected_sha256='0' * 64)
        for value in ('', 'A' * 64, '0' * 63, 0, b'0' * 64):
            self.refuses_archive('ARCHIVE_HASH', payload, expected_sha256=value)

    def test_unsafe_member_names_are_refused(self):
        names = ['../up.txt', 'a/../../up.txt', '/absolute.txt', '//host/share', './a', 'a//b', 'a\\..\\b', 'C:/x',
                 'a.txt:stream', 'NUL', 'com1.txt', 'trailing.', 'trailing /x', 'e\u0301.txt', 'n' * 256,
                 'd/' * 512 + 'x', 'line\nbreak', 'LONGFI~1.TXT', 'dir/LONGDI~1/file',
                 ('é' * 127 + '/') * 4 + 'ééx']
        for name in names:
            for build in (zip_bytes, tar_bytes):
                with self.subTest(name=name[:20], build=build.__name__):
                    self.refuses_archive('ARCHIVE_PATH', build([('ok.txt', b'ok'), (name, b'bad')]))
        # zipfile would cut this name at the NUL and hide the rest.
        payload = zip_bytes([('good.txt_evil', b'x')]).replace(b'good.txt_evil', b'good.txt\0evil')
        self.refuses_archive('ARCHIVE_PATH', payload)

    def test_colliding_member_names_are_refused(self):
        for names in (('a', 'a'), ('a.txt', 'A.TXT'), ('stra\u00dfe', 'STRASSE'), ('a', 'a/b'), ('a/b', 'a'),
                      ('dir/x', 'DIR/y'), ('ab.txt', 'a\u200db.txt'), ('dir/ab/x', 'dir/A\u200dB/y'),
                      ('\u0390.txt', '\u03aa\u0301.txt')):
            for build in (zip_bytes, tar_bytes):
                with self.subTest(names=names, build=build.__name__):
                    self.refuses_archive('ARCHIVE_COLLISION', build([(name, b'') for name in names]))

    def test_links_and_special_members_are_refused(self):
        for mode in (stat.S_IFLNK | 0o777, stat.S_IFIFO | 0o644, stat.S_IFDIR | 0o755, stat.S_IFCHR | 0o644):
            self.refuses_archive('ARCHIVE_TYPE', zip_bytes([('member', b'../target', mode)]))
        for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE, tarfile.CHRTYPE, tarfile.BLKTYPE,
                     tarfile.DIRTYPE, tarfile.CONTTYPE, b'Z'):
            with self.subTest(kind=kind):
                self.refuses_archive('ARCHIVE_TYPE', tar_bytes(
                    [('ok.txt', b'ok'), ('member', b'', dict(type=kind, linkname='../../target'))]))
        sparse = {'GNU.sparse.map': '0,1', 'GNU.sparse.size': str(2 ** 40), 'GNU.sparse.numblocks': '1'}
        self.refuses_archive('ARCHIVE_TYPE', tar_bytes([('sparse', b'x', dict(pax_headers=sparse))]))
        encrypted = bytearray(zip_bytes([('a.txt', b'x')]))
        encrypted[encrypted.index(b'PK\x01\x02') + 8] |= 1
        self.refuses_archive('ARCHIVE_TYPE', bytes(encrypted))
        self.refuses_archive('ARCHIVE_TYPE', zip_bytes([('a.txt', b'x')], compression=zipfile.ZIP_LZMA))

    def test_extraction_limits(self):
        for build in (zip_bytes, tar_bytes):
            with self.subTest(build=build.__name__):
                many = build([(f'{index}.txt', b'') for index in range(6)])
                archives.extract(self.write(many), self.root / build.__name__, max_files=6)
                self.refuses_archive('ARCHIVE_LIMIT', many, max_files=5)
                large = build([('a', b'x' * 60), ('b', b'x' * 60)])
                self.refuses_archive('ARCHIVE_LIMIT', large, max_bytes=119)
                deep = build([('/'.join(f'{index}-{level}' for level in range(9)), b'') for index in range(3)])
                self.refuses_archive('ARCHIVE_LIMIT', deep, max_files=3)
        self.refuses_archive('ARCHIVE_LIMIT', bytes(200_000), max_files=1, max_bytes=1)
        # Zeros after the end marker expand without belonging to any member.
        self.refuses_archive('ARCHIVE_LIMIT', tar_bytes([('a', b'x')], tail=bytes(2 ** 20)), max_files=1, max_bytes=1)

    def test_malformed_zip_directories_are_refused(self):
        payload = zip_bytes([('a.txt', b'one'), ('b.txt', b'two')])
        end = payload.rindex(b'PK\x05\x06')

        def patched(layout, offset, *values):
            result = bytearray(payload)
            struct.pack_into(layout, result, offset, *values)
            return bytes(result)

        second = payload.rindex(b'PK\x01\x02')
        cases = {'forged counts': patched('<2H', end + 8, 1, 1), 'forged disk count': patched('<H', end + 8, 1),
                 'second disk': patched('<2H', end + 4, 1, 1), 'shared data': patched('<L', second + 42, 0),
                 'prefix': b'MZ' + payload, 'suffix': payload + b'x', 'no directory': payload[:end],
                 'empty file': b'', 'text': b'hello'}
        for label, value in cases.items():
            with self.subTest(label=label):
                self.refuses_archive('ARCHIVE_INVALID', value)

    def test_zipfile_cannot_be_sent_to_an_unchecked_directory(self):
        good, evil = zip_bytes([('good', b'1')]), zip_bytes([('evil', b'2')])
        start = good.index(b'PK\x01\x02')
        end = good.index(b'PK\x05\x06')
        size = end - start

        def directory(source, offset, comment=b''):
            entry = bytearray(source[start:end])
            struct.pack_into('<H', entry, 32, len(comment))
            struct.pack_into('<L', entry, 42, offset)
            return bytes(entry) + comment

        def trailer(length, offset):
            return struct.pack('<4s4H2LH', b'PK\x05\x06', 0, 0, 1, 1, length, offset, 0)

        # zipfile trusts the end of the directory over its stated offset.
        padded = good[:start] + bytes(size) + evil[:start]
        shifted = padded + directory(good, 0) + directory(evil, start) + trailer(size, len(padded))
        # A ZIP64 record hidden in the last comment points to a directory in that comment.
        members = evil[:start] + good[:start]
        inner = len(members) + size
        comment = (directory(evil, 0)
                   + struct.pack('<4sQ2H2L4Q', b'PK\x06\x06', 44, 45, 45, 0, 0, 1, 1, size, inner)
                   + struct.pack('<4sLQL', b'PK\x06\x07', 0, inner + size, 1))
        zip64 = members + directory(good, start, comment) + trailer(size + len(comment), len(members))
        longest = zip64[:-2] + struct.pack('<H', 65535) + b'x' * 65535
        for label, payload in (('shifted', shifted), ('zip64', zip64), ('long comment', longest)):
            with self.subTest(label=label):
                self.refuses_archive('ARCHIVE_INVALID', payload)

    def test_zip64_locator_is_checked_before_zipfile_with_a_maximum_comment(self):
        for has_locator in (False, True):
            stream = io.BytesIO()
            with zipfile.ZipFile(stream, 'w') as archive:
                info = zipfile.ZipInfo('a.txt')
                if has_locator:
                    # This locator ends the directory entry, immediately before the end record.
                    info.comment = struct.pack('<4sLQL', b'PK\x06\x07', 0, 0, 1)
                archive.writestr(info, b'one')
                archive.comment = b'x' * 65535
            if has_locator:
                with mock.patch('zipfile.ZipFile', side_effect=AssertionError('opened ZIP with a ZIP64 locator')):
                    self.refuses_archive('ARCHIVE_INVALID', stream.getvalue())
            else:
                result = archives.extract(self.write(stream.getvalue()), self.root / 'with-comment')
                self.assertEqual(result['files'][0]['path'], 'a.txt')

    def test_zip_prefix_is_refused_even_when_offsets_include_it(self):
        stream = io.BytesIO(b'MZ')
        stream.seek(0, os.SEEK_END)
        with zipfile.ZipFile(stream, 'w') as archive:
            archive.writestr('a.txt', b'one')
        self.refuses_archive('ARCHIVE_INVALID', stream.getvalue())

    def test_the_directory_is_counted_before_zipfile_reads_it(self):
        payload = zip_bytes([(f'{index}.txt', b'') for index in range(6)])
        with mock.patch('zipfile.ZipFile', side_effect=AssertionError('parsed an unchecked directory')):
            self.refuses_archive('ARCHIVE_LIMIT', payload, max_files=5)

    def test_zip_directory_size_is_bounded_before_zipfile_reads_it(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as archive:
            info = zipfile.ZipInfo('a.txt')
            info.comment = b'x' * 8192
            archive.writestr(info, b'one')
        with mock.patch('zipfile.ZipFile', side_effect=AssertionError('parsed an oversized directory')):
            self.refuses_archive('ARCHIVE_LIMIT', stream.getvalue(), max_files=1)

    def test_zip_end_signature_inside_commentless_end_record_is_accepted(self):
        # Central directory offset 101010256 (0x06054b50) encodes as b'PK\x05\x06'.
        target_offset = 0x06054b50
        name = b'a'
        local_header_size = 30 + len(name)
        data_size = target_offset - local_header_size
        crc, remaining, zeros = 0, data_size, bytes(65536)
        while remaining:
            chunk = min(remaining, len(zeros))
            crc = zlib.crc32(zeros[:chunk], crc)
            remaining -= chunk
        local_header = (struct.pack('<4sHHHHHLLLHH', b'PK\x03\x04', 20, 0, zipfile.ZIP_STORED,
                                    0, 0x0021, crc, data_size, data_size, len(name), 0) + name)
        self.assertEqual(len(local_header), local_header_size)

        def build_sparse(entry_comment=b'', trailer_override=None):
            directory = (struct.pack('<4sHHHHHHLLLHHHHHLL', b'PK\x01\x02', (3 << 8) | 20, 20, 0,
                                     zipfile.ZIP_STORED, 0, 0x0021, crc, data_size, data_size,
                                     len(name), 0, len(entry_comment), 0, 0,
                                     (stat.S_IFREG | 0o644) << 16, 0) + name + entry_comment)
            eocd = (trailer_override if trailer_override is not None else
                    struct.pack('<4s4H2LH', b'PK\x05\x06', 0, 0, 1, 1, len(directory), target_offset, 0))
            total = target_offset + len(directory) + len(eocd)
            return _SparseStream(total, [(0, local_header), (target_offset, directory + eocd)]), total, eocd

        stream, total, eocd = build_sparse()
        self.assertEqual(eocd[-6:-2], b'PK\x05\x06')
        self.assertEqual(eocd[-2:], b'\x00\x00')
        archives._check_zip_directory(stream, max_files=1)

        # Verify read-back / inspection end to end (same path pack() uses to verify its output).
        stream.seek(0)

        @contextlib.contextmanager
        def open_sparse(_parent, _name):
            yield stream, mock.Mock(st_size=total)

        with mock.patch.object(archives, 'open_payload', open_sparse):
            result = archives._read(Path('sparse.zip'), 1, data_size)
        self.assertEqual(result['format'], 'zip')
        self.assertEqual(len(result['files']), 1)
        self.assertEqual(result['files'][0]['path'], 'a')
        self.assertEqual(result['files'][0]['bytes'], data_size)

        # A ZIP64 locator immediately before the commentless EOCD at this offset is still refused.
        locator = struct.pack('<4sLQL', b'PK\x06\x07', 0, 0, 1)
        locator_stream, _, _ = build_sparse(entry_comment=locator)
        with mock.patch('zipfile.ZipFile', side_effect=AssertionError('opened ZIP with a ZIP64 locator')):
            with self.assertRaises(RigError) as caught:
                archives._check_zip_directory(locator_stream, max_files=1)
        self.assertEqual(caught.exception.report['code'], 'ARCHIVE_INVALID')

        # A forged commentless EOCD appended inside an archive comment is refused on the selected record.
        forged_tail = struct.pack('<4s4H2LH', b'PK\x05\x06', 0, 0, 1, 1, 0, 0, 0)
        forged_eocd = (struct.pack('<4s4H2LH', b'PK\x05\x06', 0, 0, 1, 1, 47, target_offset, len(forged_tail))
                       + forged_tail)
        forged_stream, _, _ = build_sparse(trailer_override=forged_eocd)
        with mock.patch('zipfile.ZipFile', side_effect=AssertionError('opened ZIP with forged comment EOCD')):
            with self.assertRaises(RigError) as caught:
                archives._check_zip_directory(forged_stream, max_files=1)
        self.assertEqual(caught.exception.report['code'], 'ARCHIVE_INVALID')

    def test_zip_writer_avoids_spurious_zip64_locator_at_header_offset(self):
        target_offset = 0x07064b50  # 117,853,008 encodes as b'PK\x06\x07' in little endian.
        real_zipfile = zipfile.ZipFile

        def write_at_offset(last_name, offset):
            stream = _SparseBuffer()
            opened = []

            def capture_zip(*args, **kwargs):
                archive = real_zipfile(*args, **kwargs)
                opened.append(archive)
                return archive

            with mock.patch.object(archives.zipfile, 'ZipFile', side_effect=capture_zip):
                with archives._zip_writer(stream, archives.ZIP_EPOCH) as add:
                    add('first.txt', False, 5, io.BytesIO(b'first'))
                    opened[0].start_dir = offset
                    stream.seek(offset)
                    add(last_name, False, 4, io.BytesIO(b'last'))
            return stream

        for name in ('0123456789abcdef', 'caf\u00e9_0123456789'):
            self.assertEqual(len(name.encode('utf-8')), 16)
            with self.subTest(name=name):
                stream = write_at_offset(name, target_offset)
                second = write_at_offset(name, target_offset)
                stream.seek(target_offset)
                second.seek(target_offset)
                self.assertEqual(stream.read(), second.read())

                archives._check_zip_directory(stream, max_files=2)
                stream.seek(0)
                with zipfile.ZipFile(stream) as archive:
                    infos = archive.infolist()
                    self.assertEqual([info.filename for info in infos], ['first.txt', name])
                    self.assertEqual(infos[-1].header_offset, target_offset)
                    self.assertNotEqual(infos[-1].comment, b'')

                total = stream.seek(0, os.SEEK_END)
                stream.seek(0)

                @contextlib.contextmanager
                def open_sparse(_parent, _name):
                    yield stream, mock.Mock(st_size=total)

                with mock.patch.object(archives, 'open_payload', open_sparse):
                    result = archives._read(Path('collision.zip'), 2, archives.MAX_BYTES)
                self.assertEqual(result['format'], 'zip')
                self.assertEqual(
                    [(entry['path'], entry['bytes'], entry['sha256']) for entry in result['files']],
                    sorted([
                        ('first.txt', 5, hashlib.sha256(b'first').hexdigest()),
                        (name, 4, hashlib.sha256(b'last').hexdigest()),
                    ]),
                )

        # Adjacent non-colliding offsets keep an empty central directory comment.
        for offset in (target_offset - 1, target_offset + 1):
            with self.subTest(non_colliding_offset=offset):
                stream = write_at_offset('0123456789abcdef', offset)
                archives._check_zip_directory(stream, max_files=2)
                stream.seek(0)
                with zipfile.ZipFile(stream) as archive:
                    self.assertEqual(archive.infolist()[-1].comment, b'')

        # Reader guard remains active when an actual ZIP64 locator precedes the EOCD.
        guarded = _SparseBuffer()
        with zipfile.ZipFile(guarded, 'w') as archive:
            info = zipfile.ZipInfo('a.txt')
            info.comment = struct.pack('<4sLQL', b'PK\x06\x07', 0, 0, 1)
            archive.writestr(info, b'one')
        with mock.patch('zipfile.ZipFile', side_effect=AssertionError('opened ZIP with a ZIP64 locator')):
            with self.assertRaises(RigError) as caught:
                archives._check_zip_directory(guarded, max_files=1)
        self.assertEqual(caught.exception.report['code'], 'ARCHIVE_INVALID')

    def test_failed_posix_extraction_leaves_wrapper_empty_without_dir_fd_rmtree(self):
        if os.name == 'nt':
            return
        import atomic_publish as atomic

        original_rmtree = atomic.shutil.rmtree

        def py310_rmtree(path, ignore_errors=False, onerror=None):
            return original_rmtree(path, ignore_errors=ignore_errors, onerror=onerror)

        py310_rmtree.avoids_symlink_attacks = getattr(original_rmtree, 'avoids_symlink_attacks', False)

        source = self.tree('py310-source', {'sub/ok.txt': b'ok'})
        zip_dup = zip_bytes([('a/b/first.txt', b'1'), ('a/c/second.txt', b'2'), ('a/b/first.txt', b'3')])
        tar_dup = tar_bytes([('a/b/first.txt', b'1'), ('a/c/second.txt', b'2'), ('a/b/first.txt', b'3')])
        valid_zip = zip_bytes([('nested/file.txt', b'hello')])

        with mock.patch.object(atomic.shutil, 'rmtree', py310_rmtree):
            with self.subTest(case='zip-collision'):
                self.refuses_archive('ARCHIVE_COLLISION', zip_dup, destination='out-zip-dup')
            with self.subTest(case='tar-collision'):
                self.refuses_archive('ARCHIVE_COLLISION', tar_dup, destination='out-tar-dup')
            with self.subTest(case='wrong-sha256'):
                self.refuses_archive('ARCHIVE_HASH', valid_zip, destination='out-hash', expected_sha256='0' * 64)
            with self.subTest(case='pack-verify-failure'):
                read = archives._read
                with mock.patch.object(archives, '_read', lambda *args: dict(read(*args), files=[])):
                    self.refuses('ARCHIVE_VERIFY', archives.pack, source, self.root / 'bad-pack.zip')
            with self.subTest(case='racing-destination'):
                race_dir = self.root / 'race-py310'
                race_dir.mkdir()
                race_dest = race_dir / 'out'
                original_read = archives._read

                def create_racer(*args, **kwargs):
                    result = original_read(*args, **kwargs)
                    race_dest.mkdir()
                    return result

                with mock.patch.object(archives, '_read', side_effect=create_racer):
                    with self.assertRaises(FileExistsError):
                        archives.extract(self.write(valid_zip, 'race.zip'), race_dest)
                wrappers = [p for p in race_dir.iterdir() if p.name.startswith('.archive-')]
                self.assertEqual(len(wrappers), 1)
                self.assertEqual(list(wrappers[0].iterdir()), [])

        # Descriptor-relative tree removal must never follow a symlink to an external folder.
        outside = self.tree('outside-keep', {'keep.txt': b'untouched'})
        stage_root = self.root / 'cleanup-root'
        stage_root.mkdir()
        (stage_root / 'payload' / 'deep' / 'dir').mkdir(parents=True)
        (stage_root / 'payload' / 'deep' / 'dir' / 'file.txt').write_bytes(b'data')
        (stage_root / 'payload' / 'deep' / 'link').symlink_to(outside)
        root_fd = os.open(stage_root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            archives._remove_tree_fd(root_fd, 'payload')
        finally:
            os.close(root_fd)
        self.assertEqual(list(stage_root.iterdir()), [])
        self.assertEqual((outside / 'keep.txt').read_bytes(), b'untouched')

    def test_damaged_members_are_refused(self):
        stored = bytearray(zip_bytes([('a.txt', b'payload')]))
        stored[stored.index(b'payload')] ^= 1
        self.refuses_archive('ARCHIVE_INVALID', bytes(stored))
        short = bytearray(zip_bytes([('a.txt', b'x' * 100)], compression=zipfile.ZIP_DEFLATED))
        struct.pack_into('<L', short, 22, 5000)
        struct.pack_into('<L', short, short.index(b'PK\x01\x02') + 24, 5000)  # Declares more than it holds.
        self.refuses_archive('ARCHIVE_INVALID', bytes(short))
        packed = tar_bytes([('a.txt', b'payload' * 1000)])
        self.refuses_archive('ARCHIVE_INVALID', packed[:-8] + bytes(4) + packed[-4:])
        self.refuses_archive('ARCHIVE_INVALID', packed[:len(packed) // 2])
        self.refuses_archive('ARCHIVE_INVALID', gzip.compress(b'not a tar' * 200))

    def test_zip_local_metadata_must_agree_with_the_directory(self):
        original = zip_bytes([('entry', b'content')])
        for label, offset in (('encrypted', 6), ('method', 8), ('crc', 14),
                              ('compressed size', 18), ('size', 22)):
            with self.subTest(label=label):
                data = bytearray(original)
                data[offset] ^= 1
                self.refuses_archive('ARCHIVE_INVALID', data, destination=label)

    def test_zip_deferred_and_extended_sizes_match_the_directory(self):
        class NonSeekable(io.BytesIO):
            def seek(self, *args):
                raise io.UnsupportedOperation()

        for deferred, extended in ((True, False), (True, True), (False, True)):
            with self.subTest(deferred=deferred, extended=extended):
                stream = NonSeekable() if deferred else io.BytesIO()
                with zipfile.ZipFile(stream, 'w', zipfile.ZIP_DEFLATED) as writer:
                    with writer.open('entry', 'w', force_zip64=extended) as member:
                        member.write(b'content')
                    info = writer.getinfo('entry')
                data = bytearray(stream.getvalue())
                label = f'{deferred}-{extended}'
                destination = self.root / label
                archives.extract(self.write(data), destination)
                self.assertEqual((destination / 'entry').read_bytes(), b'content')
                if extended:
                    # Leave one ZIP64 marker and both extra-field sizes intact.
                    for field, offset, actual in (('compressed', 18, info.compress_size),
                                                  ('uncompressed', 22, info.file_size)):
                        with self.subTest(field=field):
                            mixed = data.copy()
                            struct.pack_into('<L', mixed, offset, actual)
                            target = self.root / f'{label}-{field}'
                            archives.extract(self.write(mixed), target)
                            self.assertEqual((target / 'entry').read_bytes(), b'content')
                            struct.pack_into('<L', mixed, offset, actual + 1)
                            self.refuses_archive('ARCHIVE_INVALID', mixed, destination=f'bad-{label}-{field}')
                # Corrupt the descriptor CRC or the size in the ZIP64 extra field.
                offset = data.index(b'PK\x07\x08') + 4 if deferred else 30 + len('entry') + 4
                data[offset] ^= 1
                self.refuses_archive('ARCHIVE_INVALID', data, destination='bad-' + label)

    def test_directory_and_sparse_metadata_cannot_label_regular_files(self):
        entry = bytearray(zip_bytes([('entry', b'content')]))
        entry[entry.index(b'PK\x01\x02') + 38] |= 0x10  # DOS directory attribute
        with self.subTest(kind='DOS directory'):
            self.refuses_archive('ARCHIVE_TYPE', entry, destination='directory')
        for fields in ({'GNU.sparse.realsize': '1'}, {'GNU.sparse.name': 'other'},
                       {'SCHILY.filetype': 'sparse'}):
            with self.subTest(fields=fields):
                self.refuses_archive('ARCHIVE_TYPE', tar_bytes([('file', b'x', dict(pax_headers=fields))]),
                                     destination=next(iter(fields)))

    def test_tar_pax_must_not_silently_rewrite_malformed_metadata(self):
        for fields, code in (({'path': 'folder/'}, 'ARCHIVE_PATH'), ({'size': 'bad'}, 'ARCHIVE_INVALID')):
            with self.subTest(fields=fields):
                self.refuses_archive(code, tar_bytes([('file', b'', dict(pax_headers=fields))]), destination=code)

    def test_zip_members_larger_than_declared_are_refused(self):
        for method in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            for declared in (0, 10, archives.CHUNK):
                with self.subTest(method=method, declared=declared):
                    prefix = b'x' * declared
                    payload = bytearray(zip_bytes([('a.txt', prefix + b'more')], compression=method))
                    crc = zlib.crc32(prefix)
                    # The size and CRC match only a prefix of the member's decoded bytes.
                    struct.pack_into('<L', payload, 14, crc)
                    struct.pack_into('<L', payload, 22, declared)
                    directory = payload.index(b'PK\x01\x02')
                    struct.pack_into('<L', payload, directory + 16, crc)
                    struct.pack_into('<L', payload, directory + 24, declared)
                    self.refuses_archive('ARCHIVE_INVALID', bytes(payload), destination=f'out-{method}-{declared}')

    def test_zip_deflate_must_finish_within_its_declared_compressed_size(self):
        for size in (0, 10, archives.CHUNK):
            data = b'x' * size
            original = zip_bytes([('a.txt', data)], compression=zipfile.ZIP_DEFLATED)
            directory = original.index(b'PK\x01\x02')
            start = 30 + len('a.txt')
            encoder = zlib.compressobj(wbits=-zlib.MAX_WBITS)
            unfinished = encoder.compress(data) + encoder.flush(zlib.Z_SYNC_FLUSH)
            finished = original[start:directory]
            cases = [('unfinished', unfinished), ('trailing bytes', finished + b'extra')]
            if not size:
                cases.append(('missing stream', b''))
            for label, compressed in cases:
                with self.subTest(size=size, label=label):
                    payload = bytearray(original[:start] + compressed + original[directory:])
                    new_directory = start + len(compressed)
                    struct.pack_into('<L', payload, 18, len(compressed))
                    struct.pack_into('<L', payload, new_directory + 20, len(compressed))
                    struct.pack_into('<L', payload, len(payload) - 6, new_directory)
                    self.refuses_archive('ARCHIVE_INVALID', payload, destination=f'out-{size}-{label}')

    def test_tar_requires_a_full_zero_end_block_after_the_last_member(self):
        first = gzip.decompress(tar_bytes([('ok.txt', b'ok')]))[:1024]
        for size in (0, 4096):
            with self.subTest(damaged_member_size=size):
                following = bytearray(gzip.decompress(tar_bytes([('later.txt', bytes(size))])))
                following[148:156] = b'000000\0 '
                self.refuses_archive('ARCHIVE_INVALID', gzip.compress(first + following), destination=f'out-{size}')
        for label, tail in (('junk header', b'x' * 512 + bytes(1024)),
                            ('short end block', bytes(511)), ('missing end block', b'')):
            with self.subTest(label=label):
                self.refuses_archive('ARCHIVE_INVALID', gzip.compress(first + tail), destination=f'out-{label}')

    def test_hostile_tar_headers_are_refused(self):
        self.refuses_archive('ARCHIVE_INVALID', tar_bytes([('a', b'x')], tail=bytes(1024) + b'hidden'))
        self.refuses_archive('ARCHIVE_INVALID', tar_bytes([('a', b'x', dict(pax_headers={'comment': 'x' * 100_000}))]))
        self.refuses_archive('ARCHIVE_INVALID', tar_bytes([('n' * 100_000, b'x')], format=tarfile.GNU_FORMAT))
        self.refuses_archive('ARCHIVE_EMPTY', tar_bytes([]))
        # A negative size would send the reader back to the same header for ever.
        for kind in (tarfile.REGTYPE, tarfile.XHDTYPE):
            info = tarfile.TarInfo('a')
            info.type = kind
            header = bytearray(info.tobuf(tarfile.GNU_FORMAT))
            header[124:136] = b'\xff' * 10 + b'\xfc\x00'
            header[148:156] = b' ' * 8
            header[148:156] = b'%06o\0 ' % sum(header)
            with self.subTest(kind=kind):
                with self.assertRaises(RigError):
                    archives.extract(self.write(gzip.compress(bytes(header) + bytes(1024))), self.root / 'out')
                self.assertFalse((self.root / 'out').exists())

    def test_sparse_tar_members_are_refused_before_parsing_extent_maps(self):
        cases = (
            ('_proc_sparse', {'type': tarfile.GNUTYPE_SPARSE}),
            ('_proc_gnusparse_00', {'pax_headers': {'GNU.sparse.size': '1'}}),
            ('_proc_gnusparse_01', {'pax_headers': {'GNU.sparse.map': '0,1'}}),
            ('_proc_gnusparse_10', {'pax_headers': {'GNU.sparse.major': '1', 'GNU.sparse.minor': '0'}}),
        )
        for parser, attributes in cases:
            with self.subTest(parser=parser):
                payload = tar_bytes([('ok.txt', b'ok'), ('sparse.txt', b'1', attributes)])
                with mock.patch.object(tarfile.TarInfo, parser, side_effect=AssertionError('parsed sparse extents')):
                    self.refuses_archive('ARCHIVE_TYPE', payload)

    def test_tar_extended_metadata_limit_covers_chains_and_persistent_global_headers(self):
        fields = {'comment': 'x' * (archives.CHUNK // 2)}
        info = tarfile.TarInfo('second.txt')
        info.pax_headers = fields
        local_header = info.tobuf()[:-tarfile.BLOCKSIZE]
        global_header = tarfile.TarInfo.create_pax_global_header(fields)
        first = gzip.decompress(tar_bytes([('first.txt', b'1')]))[:2 * tarfile.BLOCKSIZE]
        second = gzip.decompress(tar_bytes([('second.txt', b'2' * (2 * archives.CHUNK))]))
        valid = gzip.compress(local_header + first + local_header + second)
        result = archives.extract(self.write(valid), self.root / 'valid')
        self.assertEqual([entry['path'] for entry in result['files']], ['first.txt', 'second.txt'])
        for label, tar in (('chained', first + local_header + local_header + second),
                           ('persistent', global_header + first + global_header + second)):
            with self.subTest(label=label):
                self.refuses_archive('ARCHIVE_INVALID', gzip.compress(tar), destination=f'out-{label}')

    # Command line

    def run_cli(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = archives.main([str(value) for value in args])
        return code, output.getvalue(), errors.getvalue()

    def test_command_line(self):
        source = self.tree('source')
        os.environ['SOURCE_DATE_EPOCH'] = '1700000000'
        code, output, _ = self.run_cli('pack', source, self.root / 'o.tar.gz')
        packed = json.loads(output)
        self.assertEqual((code, packed['ok'], packed['mtime'], packed['archive']), (0, True, 1700000000, 'o.tar.gz'))
        code, output, errors = self.run_cli('extract', self.root / 'o.tar.gz', self.root / 'out', '--sha256', '0' * 64)
        self.assertEqual((code, output, json.loads(errors)['error']['code']), (2, '', 'ARCHIVE_HASH'))
        code, output, _ = self.run_cli('extract', self.root / 'o.tar.gz', self.root / 'out',
                                       '--sha256', packed['sha256'])
        self.assertEqual((code, json.loads(output)['inventory_sha256']), (0, packed['inventory_sha256']))
        self.assertEqual((self.root / 'out/model.glb').read_bytes(), CONTENT['model.glb'])
        self.write(b'a file', 'file')
        code, output, errors = self.run_cli('pack', source, self.root / 'file/o.zip')
        self.assertEqual((code, output, json.loads(errors)['ok']), (2, '', False))

    def test_receipt_write_failure_reports_committed_output(self):
        source = self.tree('source', {'note.txt': b'hello'})
        expected = archives.pack(source, self.root / 'reference' / 'packed.zip')
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors), mock.patch.object(sys.stdout, 'write', side_effect=OSError('full')):
            code = archives.main(['pack', str(source), str(self.root / 'packed.zip')])
        report = json.loads(errors.getvalue())
        self.assertEqual((code, report['ok'], report['error']['code']), (2, False, 'ARCHIVE_IO'))
        self.assertTrue(report['committed'])
        self.assertEqual(report['receipt'], expected)

    def test_unavailable_stdout_reports_receipt_for_both_commands(self):
        source = self.tree('source', {'note.txt': b'hello'})
        archive = self.root / 'input.zip'
        archives.pack(source, archive)
        for stream_type in ('missing', 'closed'):
            for command in ('pack', 'extract'):
                with self.subTest(stream=stream_type, command=command):
                    stream = None if stream_type == 'missing' else io.StringIO()
                    if stream is not None:
                        stream.close()
                    destination = self.root / f'{command}-{stream_type}'
                    if command == 'pack':
                        destination = destination.with_suffix('.zip')
                    input_path = source if command == 'pack' else archive
                    errors = io.StringIO()
                    with mock.patch.object(sys, 'stdout', stream), contextlib.redirect_stderr(errors):
                        code = archives.main([command, str(input_path), str(destination)], standalone=True)
                    report = json.loads(errors.getvalue())
                    self.assertEqual((code, report['ok'], report['committed'], report['error']['code']),
                                     (2, False, True, 'ARCHIVE_IO'))
                    receipt = report['receipt']
                    self.assertTrue(receipt['ok'])
                    archive_path = destination if command == 'pack' else archive
                    self.assertEqual(receipt['sha256'], hashlib.sha256(archive_path.read_bytes()).hexdigest())
                    if command == 'extract':
                        self.assertEqual((destination / 'note.txt').read_bytes(), b'hello')

    def test_buffered_receipt_flush_failure_keeps_stderr_as_json(self):
        source = self.tree('source', {'note.txt': b'hello'})
        archive = self.root / 'input.zip'
        archives.pack(source, archive)
        script = Path(archives.__file__).resolve()
        env = os.environ.copy()
        env.pop('PYTHONUNBUFFERED', None)
        sinks = ['pipe']
        if Path('/dev/full').exists():
            sinks.append('full')
        for sink_type in sinks:
            packed = self.root / f'packed-{sink_type}.zip'
            extracted = self.root / f'extracted-{sink_type}'
            cases = (('pack', source, packed, packed), ('extract', archive, extracted, archive))
            for command, input_path, destination, archive_path in cases:
                with self.subTest(command=command, sink=sink_type), contextlib.ExitStack() as stack:
                    if sink_type == 'full':
                        sink = stack.enter_context(open('/dev/full', 'wb'))
                    else:
                        read_fd, write_fd = os.pipe()
                        os.close(read_fd)
                        sink = stack.enter_context(os.fdopen(write_fd, 'wb'))
                    process = subprocess.run(
                        [sys.executable, str(script), command, str(input_path), str(destination)],
                        stdout=sink, stderr=subprocess.PIPE, env=env, timeout=30)
                    self.assertEqual(process.returncode, 2, process.stderr.decode(errors='replace'))
                    report = json.loads(process.stderr)
                    self.assertEqual((report['ok'], report['committed'], report['error']['code']),
                                     (False, True, 'ARCHIVE_IO'))
                    receipt = report['receipt']
                    self.assertTrue(receipt['ok'])
                    self.assertEqual(receipt['sha256'], hashlib.sha256(archive_path.read_bytes()).hexdigest())
                    if command == 'extract':
                        self.assertEqual((destination / 'note.txt').read_bytes(), b'hello')

    def test_help_names_the_zlib_dependency_and_inventory_digest(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as caught:
            archives.main(['--help'])
        self.assertEqual(caught.exception.code, 0)
        self.assertIn('zlib', output.getvalue())
        self.assertIn('inventory_sha256', output.getvalue())


class InventoryArchiveTests(unittest.TestCase):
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
                archives.pack(a, names, first, kind)
                archives.pack(b, reversed(names), second, kind)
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

    def test_pack_call_forms_preserve_their_publication_contracts(self):
        source = self.tree('source')
        destination = self.base / 'out.zip'
        receipt = archives.pack(source=source, destination=destination)
        self.assertEqual([item['path'] for item in receipt['files']], ['dir/café.txt', 'run.sh'])
        self.assertIsNone(archives.pack(root=source, names=['run.sh'], destination=destination, format='zip'))
        with zipfile.ZipFile(destination) as archive:
            self.assertEqual(archive.namelist(), ['run.sh'])

    def test_defaults_and_invalid_epochs(self):
        root = self.tree('a')
        with mock.patch.dict(os.environ, {}, clear=True):
            archives.pack(root, ['run.sh'], self.base / 'a.zip', 'zip')
            archives.pack(root, ['run.sh'], self.base / 'a.tar.gz', 'tar.gz')
        with zipfile.ZipFile(self.base / 'a.zip') as z:
            self.assertEqual(z.infolist()[0].date_time, (1980, 1, 1, 0, 0, 0))
        with tarfile.open(self.base / 'a.tar.gz') as t:
            self.assertEqual(t.getmembers()[0].mtime, 0)
        for epoch in ('-1', 'bad', '999999999999999999999'):
            with mock.patch.dict(os.environ, {'SOURCE_DATE_EPOCH': epoch}):
                with self.assertRaises(ValueError):
                    archives.pack(root, ['run.sh'], self.base / 'invalid.zip', 'zip')

    def test_rejects_invalid_inventory_and_limits(self):
        root = self.tree('a')
        (root / 'Case').write_bytes(b'x')
        (root / 'case').write_bytes(b'y')
        cases = [['../escape'], ['/absolute'], ['dir\\café.txt'], ['run.sh', 'run.sh'], ['Case', 'case'], ['dir'], ['run.sh/child'], ['C:/file'], ['a//b']]
        for names in cases:
            with self.subTest(names=names), self.assertRaises((ValueError, OSError)):
                archives.pack(root, names, self.base / 'bad.zip', 'zip')
        for name in ('CON', 'file.', 'bad?name'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                archives.pack(root, [name], self.base / 'bad.zip', 'zip')
        with self.assertRaises(ValueError):
            archives.pack(root, ['run.sh', 'dir/café.txt'], self.base / 'bad.zip', 'zip', max_members=1)
        with self.assertRaises(ValueError):
            archives.pack(root, ['run.sh'], self.base / 'bad.zip', 'zip', max_bytes=1)
        try:
            (root / 'link').symlink_to(root / 'run.sh')
            (root / 'linked-dir').symlink_to(root / 'dir', target_is_directory=True)
        except (OSError, NotImplementedError):
            return
        for name in ('link', 'linked-dir/café.txt'):
            with self.subTest(name=name), self.assertRaises((ValueError, OSError)):
                archives.pack(root, [name], self.base / 'bad.zip', 'zip')

    def test_unicode_collision(self):
        root = self.base / 'root'
        root.mkdir()
        (root / 'é').write_bytes(b'x')
        (root / 'e\u0301').write_bytes(b'y')
        with self.assertRaises(ValueError):
            archives.pack(root, ['é', 'e\u0301'], self.base / 'bad.zip', 'zip')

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
                        archives.pack(root, names, self.base / 'bad', kind)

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
                            archives.pack(root, names, destination, kind)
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
                        archives.pack(root, [long_name, short_name], destination, kind)
                    self.assertEqual(destination.read_bytes(), b'unchanged')

    def test_reserved_device_names_in_all_components(self):
        root = self.tree('a')
        for stem in ('COM¹', 'COM²', 'COM³', 'LPT¹', 'LPT²', 'LPT³', 'CONIN$', 'CONOUT$'):
            for name in (stem + '.txt', stem.lower() + '.data/file.txt'):
                for kind in ('zip', 'tar.gz'):
                    with self.subTest(name=name, kind=kind), self.assertRaisesRegex(ValueError, 'not portable'):
                        archives.pack(root, [name], self.base / 'bad', kind)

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
                        archives.pack(root, [name], destination, kind)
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
                    archives, '_name_keys', side_effect=AssertionError('collision check')
                ):
                    with self.assertRaisesRegex(ValueError, 'too long'):
                        archives.pack(root, [name], destination, kind)
                    self.assertEqual(destination.read_bytes(), b'unchanged')

    def test_normalized_name_limits_inclusive(self):
        root = self.tree('a')
        name = 'x/' + '/'.join(['a' * 255] * 3 + ['b' * 254])
        self.assertEqual(len(name.encode()), 1024)
        with self.assertRaises(FileNotFoundError):
            archives.pack(root, [name], self.base / 'out', 'zip')

    def test_collision_keys_are_scoped_to_the_parent(self):
        root = self.tree('a')
        (root / 'dir/run.sh').write_bytes(b'one')
        (root / 'other').mkdir()
        (root / 'other/RUN.SH').write_bytes(b'two')
        names = ['dir/run.sh', 'other/RUN.SH', 'dir/café.txt']
        archives.pack(root, names, self.base / 'out', 'zip')
        with zipfile.ZipFile(self.base / 'out') as z:
            self.assertEqual(z.namelist(), sorted(names))
        with self.assertRaisesRegex(ValueError, 'colliding'):
            archives.pack(root, names + ['dir/RUN.SH'], self.base / 'out', 'zip')

    def test_rejects_hard_links(self):
        root = self.tree('a')
        os.link(root / 'run.sh', root / 'other')
        for names in (['run.sh'], ['other'], ['run.sh', 'other']):
            for kind in ('zip', 'tar.gz'):
                with self.subTest(names=names, kind=kind), self.assertRaisesRegex(ValueError, 'links'):
                    archives.pack(root, names, self.base / 'bad', kind)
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
                    archives.pack(root, ['run.sh'], dest, kind)
        self.assertEqual(source.read_bytes(), b'#!/bin/sh\n')

    def test_junction_detection_at_root_and_in_path(self):
        root = self.tree('a')
        for junction, name in ((root, 'run.sh'), (root / 'dir', 'dir/café.txt')):
            with self.subTest(junction=junction), mock.patch.object(
                Path, 'is_junction', lambda path: path == junction, create=True
            ), self.assertRaisesRegex(ValueError, 'link'):
                archives.pack(root, [name], self.base / 'bad', 'zip')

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
                    archives.pack(base, [name], self.base / 'bad', kind)


if __name__ == '__main__':
    unittest.main()
