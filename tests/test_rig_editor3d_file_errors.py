"""File diagnostics and descriptor ownership at Editor3D admission boundaries."""
import errno
import io
import json
import os
from pathlib import Path
import tempfile
import traceback
import unittest
from unittest.mock import patch

import editor3d_adapters
import editor3d_contracts
from rig_errors import RigError

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = json.loads((ROOT / 'examples/editor3d-contracts/asset.json').read_text())['native']


class Editor3DFileErrors(unittest.TestCase):
    def test_native_system_errors_do_not_expose_root(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / REFERENCE['file']['path']
            for number in (errno.EACCES, errno.EIO, errno.ENOSPC):
                with self.subTest(number=number), patch.object(editor3d_adapters, 'safe_path', return_value=path), \
                     patch.object(editor3d_adapters.os, 'open', side_effect=OSError(number, os.strerror(number), str(path))):
                    try:
                        editor3d_adapters.verify_native_reference(REFERENCE, folder)
                    except RigError as error:
                        formatted = traceback.format_exc()
                        report = error.report
                        message = str(error)
                        self.assertIsNone(error.__cause__)
                        self.assertIsNone(error.__context__)
                    else:
                        self.fail('Expected a file error')
                    self.assertEqual(report['code'], 'EDITOR3D_FILE')
                    self.assertEqual(report['asset'], REFERENCE['file']['path'])
                    self.assertIn(os.strerror(number), message)
                    self.assertIn(os.strerror(number), str(report))
                    self.assertNotIn(folder, message)
                    self.assertNotIn(folder, str(report))
                    self.assertNotIn(folder, formatted)

    def test_drift_diagnostics_name_both_generated_files(self):
        files = editor3d_contracts.generated_files()
        for target in files:
            with self.subTest(target=target), patch.object(editor3d_contracts, 'generated_files', return_value={target: files[target] + 'drift'}):
                with self.assertRaises(RigError) as raised:
                    editor3d_contracts.main(['--check'])
                self.assertEqual(raised.exception.report['code'], 'EDITOR3D_DRIFT')
                self.assertEqual(raised.exception.report['asset'], target.relative_to(ROOT).as_posix())

    def test_fdopen_failure_closes_both_readers_descriptors(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'manifest.json'
            path.write_text('{}')
            for reader in ('document', 'native'):
                descriptors = []
                def fail_fdopen(fd, *args, **kwargs):
                    descriptors.append(fd)
                    raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
                with self.subTest(reader=reader), patch.object(os, 'fdopen', side_effect=fail_fdopen), \
                     patch.object(editor3d_adapters, 'safe_path', return_value=path):
                    with self.assertRaises(RigError):
                        if reader == 'document':
                            editor3d_contracts.load_document(path)
                        else:
                            editor3d_adapters.verify_native_reference(REFERENCE, folder)
                    self.assertEqual(len(descriptors), 1)
                    with self.assertRaises(OSError):
                        os.fstat(descriptors[0])

    def test_directory_input_does_not_leak_open_descriptor(self):
        real_open = os.open
        descriptors = []
        def record_open(*args, **kwargs):
            fd = real_open(*args, **kwargs)
            descriptors.append(fd)
            return fd
        with tempfile.TemporaryDirectory() as folder, patch.object(os, 'open', side_effect=record_open):
            with self.assertRaises(RigError):
                editor3d_contracts.load_document(folder)
            for fd in descriptors:
                with self.assertRaises(OSError):
                    os.fstat(fd)

    def test_fdopen_failure_after_raw_stream_creation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'manifest.json'
            path.write_text('{}')
            for reader in ('document', 'native'):
                descriptors = []
                def fail_after_raw(fd, mode, **kwargs):
                    descriptors.append(fd)
                    with io.FileIO(fd, mode, closefd=kwargs.get('closefd', True)):
                        raise MemoryError('buffer allocation failed')
                with self.subTest(reader=reader), patch.object(os, 'fdopen', side_effect=fail_after_raw), \
                     patch.object(editor3d_adapters, 'safe_path', return_value=path):
                    with self.assertRaisesRegex(MemoryError, 'buffer allocation failed'):
                        if reader == 'document':
                            editor3d_contracts.load_document(path)
                        else:
                            editor3d_adapters.verify_native_reference(REFERENCE, folder)
                    self.assertEqual(len(descriptors), 1)
                    with self.assertRaises(OSError):
                        os.fstat(descriptors[0])


if __name__ == '__main__':
    unittest.main()
