"""Direct project usage reports preserve exact local version pins."""
import io
import json
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from asset_library import AssetLibrary
from asset_library_versions import AssetVersions, ScopedResolver
from rig_errors import RigError
from test_asset_library_versions import VersionFixture

from asset_library_usage import inspect_usage, main


class UsageReportTests(unittest.TestCase):
    def setUp(self):
        self.fixture = VersionFixture()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.library = self.fixture.library
        self.versions = self.fixture.versions
        self.first = self.library.register(self.fixture.manifest, self.fixture.sources)
        self.second = self.versions.create(
            self.fixture.newer(self.first), self.fixture.sources, previous=self.first)
        self.resolver = ScopedResolver([('shared', self.library)], project_library='shared')

    def bind(self, project, slot, reference, revision):
        return self.resolver.bind(project, slot,
            dict(library='shared', reference=reference), expected_revision=revision)

    def test_groups_exact_pins_and_reports_slot_replacement_and_lifecycle(self):
        self.versions.promote(self.first, expected_revision=0)
        self.versions.promote(self.second, expected_revision=1)
        self.bind('scene-a', 'mesh', self.first, 0)
        self.bind('scene-a', 'mesh', self.second, 1)
        self.bind('scene-b', 'mesh', self.first, 0)

        before = {project: self.resolver.bindings(project)
                  for project in ('scene-a', 'scene-b')}
        report = inspect_usage(self.resolver, ['scene-a', 'scene-b'])
        after = {project: self.resolver.bindings(project)
                 for project in ('scene-a', 'scene-b')}
        self.assertEqual(after, before)
        self.assertEqual(report['coverage'], 'supplied-projects-only')
        self.assertEqual(report['projects_supplied'], ['scene-a', 'scene-b'])
        by_ref = {group['reference']['version']: group for group in report['groups']}
        self.assertEqual([use['project'] for use in by_ref['1.0.0']['uses']], ['scene-b'])
        self.assertEqual([use['project'] for use in by_ref['1.0.1']['uses']], ['scene-a'])
        self.assertEqual(by_ref['1.0.1']['uses'][0]['revision'], 2)
        self.assertTrue(report['identities']['triangle']['differing_versions'])

        self.versions.rollback('triangle', expected_revision=2)
        self.versions.deprecate(self.second, expected_revision=3, reason='Retired for report test')
        lifecycle_report = inspect_usage(self.resolver, ['scene-a'])
        use = lifecycle_report['groups'][0]['uses'][0]
        self.assertEqual(use['selected_version'], '1.0.1')
        self.assertTrue(use['deprecated'])

    def test_empty_project_is_not_an_unused_asset_and_list_is_bounded(self):
        report = inspect_usage(self.resolver, ['empty-project'])
        self.assertEqual(report['groups'], [])
        self.assertEqual(report['projects'][0]['slots'], {})
        self.assertEqual(report['unused'], [self.first, self.second])
        with self.assertRaises(RigError):
            inspect_usage(self.resolver, ['empty-project'] * 1025)

    def test_missing_payload_is_unresolved_not_unused(self):
        self.versions.promote(self.first, expected_revision=0)
        self.bind('scene', 'mesh', self.first, 0)
        original = self.resolver.load

        def broken(binding):
            if binding['reference'] == self.first:
                raise RigError('LIBRARY_MISSING', 'Missing test payload.')
            return original(binding)

        self.resolver.load = broken
        report = inspect_usage(self.resolver, ['scene'])
        self.assertEqual(len(report['unresolved']), 1)
        self.assertEqual(report['unresolved'][0]['project'], 'scene')
        self.assertEqual(report['unresolved'][0]['error_code'], 'LIBRARY_MISSING')
        self.assertEqual(report['projects'][0]['slots']['mesh']['error_code'], 'LIBRARY_MISSING')
        self.assertEqual(report['unused'], [self.second])

    def test_missing_library_uses_scope_fallback(self):
        self.bind('scene', 'mesh', self.first, 0)
        state = self.resolver.bindings('scene')
        self.resolver.libraries.pop('shared')
        with patch.object(self.resolver, 'bindings', return_value=state):
            report = inspect_usage(self.resolver, ['scene'])
        self.assertEqual(report['unresolved'][0]['error_code'], 'LIBRARY_VERSION_SCOPE')
        self.assertEqual(report['projects'][0]['slots']['mesh']['error_code'], 'LIBRARY_VERSION_SCOPE')

    def test_cli_reports_rig_error_and_value_error_fallback(self):
        args = ['--library', 'shared=unused', '--project-library', 'shared',
                '--project-id', 'scene', '--project-id', 'scene']
        for error, expected in [(RigError('PROJECTS', 'Invalid projects.'), 'PROJECTS'),
                                (ValueError('Invalid input.'), 'USAGE')]:
            with self.subTest(expected=expected), patch('asset_library_usage.AssetLibrary', side_effect=error):
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    self.assertEqual(main(args), 2)
                self.assertEqual(json.loads(stderr.getvalue())['error'], expected)


if __name__ == '__main__':
    unittest.main()
