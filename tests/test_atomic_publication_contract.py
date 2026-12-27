"""Documentation and delivery contracts for exclusive publication."""
import ast
import os
from pathlib import Path
import unittest
from unittest import mock

import test_atomic_unsupported


ROOT = Path(__file__).resolve().parents[1]


class PublicationContractTests(unittest.TestCase):
    def test_drive_limitation_is_described_as_unsupported_operation(self):
        text = ' '.join((ROOT / 'references/atomic-publication.md').read_text(encoding='utf-8').split())
        self.assertIn('When the drive explicitly rejects the operation as unsupported, choose a folder on another drive', text)
        self.assertIn('glibc can return `EINVAL` for a missing `renameat2` system call', text)
        self.assertIn('Switching drives can help only if the system supports exclusive rename', text)

    def test_windows_delivery_has_no_skips_for_posix_only_tests(self):
        path = ROOT / 'tests/test_atomic_unsupported.py'
        module = ast.parse(path.read_text(encoding='utf-8'))
        cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == 'UnsupportedRenameTests')
        names = ('test_darwin_enotsup_reports_drive_for_both_rename_operations',
                 'test_missing_system_operation_does_not_recommend_another_drive')
        for name in names:
            with self.subTest(name=name):
                method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
                self.assertFalse(method.decorator_list, 'platform decorators can create unexpected Windows skips')
                result = unittest.TestResult()
                with mock.patch.object(os, 'name', 'nt'):
                    test_atomic_unsupported.UnsupportedRenameTests(name).run(result)
                self.assertEqual(result.testsRun, 1)
                self.assertTrue(result.wasSuccessful())
                self.assertEqual(result.skipped, [])
