"""Simulated Windows privilege errors; no test here needs a real link or is skipped."""
import errno
import io
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import symlink_fixtures
import test_production_bundle
import test_style_catalog

PRIVATE = 'private-account'


def refuse(winerror):
    def symlink_to(self, target, target_is_directory=False):
        error = OSError(errno.EINVAL, 'A required privilege is not held by the client', PRIVATE)
        error.winerror = winerror  # Linux and macOS never set this themselves.
        raise error
    return patch.object(Path, 'symlink_to', symlink_to)


class SymlinkFixtureTests(unittest.TestCase):
    def test_windows_flag_matches_platform(self):
        self.assertEqual(symlink_fixtures.WINDOWS, os.name == 'nt')

    def create(self):
        symlink_fixtures.symlink_or_skip(self, Path(PRIVATE) / 'link', Path(PRIVATE) / 'target')

    def run_case(self, case):
        return unittest.TextTestRunner(stream=io.StringIO()).run(case)

    def test_missing_windows_privilege_skips_without_naming_a_path(self):
        with patch.object(symlink_fixtures, 'WINDOWS', True), refuse(1314):
            with self.assertRaises(unittest.SkipTest) as skipped:
                self.create()
        self.assertEqual(str(skipped.exception), symlink_fixtures.SKIP_REASON)
        self.assertIn('Windows symlink creation privilege', str(skipped.exception))
        self.assertNotIn(PRIVATE, str(skipped.exception))

    def test_every_other_failure_is_raised(self):
        # A skip here would hide a broken fixture, above all on Linux and macOS.
        for windows, winerror in ((True, 5), (True, None), (False, 1314), (False, None)):
            with self.subTest(windows=windows, winerror=winerror):
                with patch.object(symlink_fixtures, 'WINDOWS', windows), refuse(winerror):
                    try:
                        self.create()
                    except OSError as error:
                        self.assertEqual(error.winerror, winerror)
                    except unittest.SkipTest:
                        self.fail('Only a missing Windows privilege may skip a symlink fixture.')
                    else:
                        self.fail('The refused symlink was reported as created.')

    def test_style_catalog_skips_only_its_link_and_still_checks_the_directory(self):
        case = test_style_catalog.CatalogIntegrityTests(
            'test_loader_rejects_directories_and_symlinks_before_reading_json')
        registry = test_style_catalog.registry
        with patch.object(symlink_fixtures, 'WINDOWS', True), refuse(1314), \
                patch.object(registry, 'load_catalog', wraps=registry.load_catalog) as load:
            result = self.run_case(case)
        self.assertEqual((result.errors, result.failures), ([], []))
        self.assertEqual([reason for _, reason in result.skipped], [symlink_fixtures.SKIP_REASON])
        self.assertEqual([call.args[0].name for call in load.call_args_list], ['directory.json'])

    def test_links_created_inside_the_code_under_test_are_checked_first(self):
        case = test_production_bundle.ProductionBundleTests(
            'test_bundle_creation_preserves_a_destination_link_racing_normalization')
        with patch.object(symlink_fixtures, 'WINDOWS', True), refuse(1314):
            result = self.run_case(case)
        self.assertEqual((result.errors, result.failures), ([], []))
        self.assertEqual([reason for _, reason in result.skipped], [symlink_fixtures.SKIP_REASON])

    def test_posix_never_skips_a_converted_test(self):
        case = test_style_catalog.CatalogIntegrityTests(
            'test_loader_rejects_directories_and_symlinks_before_reading_json')
        with patch.object(symlink_fixtures, 'WINDOWS', False), refuse(1314):
            result = self.run_case(case)
        self.assertEqual((len(result.errors), result.skipped), (1, []))


if __name__ == '__main__':
    unittest.main()
