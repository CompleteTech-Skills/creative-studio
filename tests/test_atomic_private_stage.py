"""Portable shared-publication contracts: required discovery has no Linux skips."""
import errno
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import atomic_publish as atomic


class PortablePublicationTests(unittest.TestCase):
    def test_default_legacy_rename_is_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'source';target=root/'target'
            source.write_bytes(b'legacy source');atomic._rename_no_replace(source,target)
            self.assertEqual(target.read_bytes(),b'legacy source');self.assertFalse(source.exists())
            source.write_bytes(b'preserve source')
            with self.assertRaises(FileExistsError):atomic._rename_no_replace(source,target)
            self.assertEqual(source.read_bytes(),b'preserve source');self.assertEqual(target.read_bytes(),b'legacy source')

    def test_null_byte_in_either_path_is_refused_before_any_change(self):
        # The system call stops at the null byte, so 'out\0tail' would become 'out'.
        for occupied in (False,True):
            for convert in (str,Path,os.fsencode):
                for source_tail,target_tail in (('','\0tail'),('\0tail',''),('','\0tail/nested')):
                    with (self.subTest(occupied=occupied,convert=convert.__name__,source=source_tail,target=target_tail),
                          tempfile.TemporaryDirectory() as directory):
                        root=Path(directory);(root/'source').write_bytes(b'staged')
                        expected={'source':b'staged'}
                        if occupied:(root/'out').write_bytes(b'existing');expected['out']=b'existing'
                        with self.assertRaisesRegex(ValueError,'null byte') as caught:
                            atomic._rename_no_replace(convert(str(root/'source')+source_tail),
                                                      convert(str(root/'out')+target_tail))
                        self.assertNotIn(str(root),str(caught.exception))
                        self.assertEqual({p.name:p.read_bytes() for p in root.iterdir()},expected)

    def test_mutable_path_is_normalized_once_for_each_publication_mode(self):
        class ChangingPath(type(Path())):
            def __fspath__(self):
                self.calls += 1
                return self.clean if self.calls == 1 else self.clean + '\0tail'

        for mode in ('posix', 'relative', 'windows'):
            for changed in ('source', 'target'):
                with self.subTest(mode=mode, changed=changed):
                    path = ChangingPath(changed)
                    path.clean, path.calls = changed, 0
                    source = path if changed == 'source' else 'source'
                    target = path if changed == 'target' else 'target'
                    operation = mock.Mock(return_value=0)
                    library = mock.Mock(renameat2=operation)
                    kwargs = dict(source_dir_fd=3, destination_dir_fd=4) if mode == 'relative' else {}
                    with (mock.patch.object(atomic.os, 'name', 'nt' if mode == 'windows' else 'posix'),
                          mock.patch.object(atomic.sys, 'platform', 'linux'),
                          mock.patch.object(atomic.os, 'fstat', return_value=mock.Mock(st_mode=0o040700)),
                          mock.patch.object(atomic.os, 'rename') as windows_rename,
                          mock.patch.object(atomic.ctypes, 'CDLL', return_value=library)):
                        atomic._rename_no_replace(source, target, **kwargs)
                    self.assertEqual(path.calls, 1)
                    if mode == 'windows':
                        windows_rename.assert_called_once_with('source', 'target')
                    else:
                        self.assertEqual(operation.call_args.args[1::2], (b'source', b'target'))

    def test_unsupported_capability_never_creates_staging_or_falls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'original').write_text('user data')
            with mock.patch.object(atomic,'private_stage_supported',return_value=False):
                with self.assertRaises(OSError) as error:
                    with atomic.private_stage(0):self.fail('unsupported stage yielded')
                self.assertEqual(error.exception.errno,errno.ENOTSUP)
                with self.assertRaises(OSError) as error:
                    with atomic.pinned_directory(root):self.fail('unsupported directory yielded')
                self.assertEqual(error.exception.errno,errno.ENOTSUP)
            self.assertEqual(sorted(p.name for p in root.iterdir()),['original'])
            self.assertEqual((root/'original').read_text(),'user data')

    def test_actual_platform_capability_contract_without_skips(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            if atomic.private_stage_supported():
                with atomic.pinned_directory(root) as parent:
                    with atomic.private_stage(parent) as (stage,fd):
                        self.assertEqual(stage,Path('/proc/self/fd')/str(fd))
                        (stage/'owned').write_text('temporary');actual=Path(os.readlink(stage))
                self.assertTrue(actual.is_dir());self.assertEqual(list(actual.iterdir()),[])
            else:
                with self.assertRaises(OSError) as caught:
                    with atomic.private_stage(0):self.fail('unsupported stage yielded')
                self.assertEqual(caught.exception.errno,errno.ENOTSUP)
                self.assertEqual(list(root.iterdir()),[])

    def test_helper_import_has_no_optional_runtime_dependencies(self):
        scripts=str(Path(__file__).resolve().parents[1]/'scripts')
        code='import sys; sys.path.insert(0,sys.argv[1]); import atomic_publish; assert not any(n in sys.modules for n in ("PIL","numpy","cv2","bpy"))'
        result=subprocess.run([sys.executable,'-c',code,scripts],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)


if __name__=='__main__':unittest.main()
