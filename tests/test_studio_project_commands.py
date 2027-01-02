"""Integration coverage for studio-project commands on the Studio dispatcher."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DISPATCHER = ROOT / 'scripts' / 'studio.py'


def project(targets, project_id='sample'):
    return {'schema_version': 1, 'kind': 'studio-project', 'project_id': project_id,
            'targets': targets}


def target(identifier='source', *, depends=(), inputs=(), outputs=('out/result',)):
    return {'id': identifier, 'stage': 'opencad', 'depends_on': list(depends),
            'inputs': list(inputs), 'outputs': list(outputs),
            'resources': {'max_memory_bytes': 1024, 'max_seconds': 60}}


class StudioProjectCommandTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'project workspace with spaces'
        self.root.mkdir()
        self.other_cwd = Path(self.temp.name) / 'caller directory with spaces'
        self.other_cwd.mkdir()

    def run_studio(self, *args):
        return subprocess.run([sys.executable, str(DISPATCHER), *args], cwd=self.other_cwd,
                              capture_output=True, text=True, check=False)

    def write_project(self, name, targets, *, project_id='sample', files=None):
        folder = self.root / name
        folder.mkdir()
        for relative, content in (files or {}).items():
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        path = folder / 'project with spaces.json'
        path.write_text(json.dumps(project(targets, project_id)), encoding='utf-8')
        return path

    def test_help_advertises_supported_project_options(self):
        result = self.run_studio('--help')
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ('diff', 'build'):
            self.assertIn(command, result.stdout)
        for option in ('--old', '--new', '--json', '--file', '--dry-run'):
            self.assertIn(option, result.stdout)

    def test_capabilities_advertises_project_commands_and_options(self):
        result = self.run_studio('capabilities')
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        commands = data['commands']
        self.assertTrue(commands['diff']['available'])
        self.assertTrue(commands['build']['available'])
        for name, options in (('diff', ('--old', '--new', '--json')),
                              ('build', ('--file', '--target', '--jobs', '--dry-run'))):
            advertised = commands[name].get('options', commands[name].get('supported_options'))
            self.assertIsNotNone(advertised, f'{name} options are not advertised')
            for option in options:
                self.assertTrue(any(option in item for item in advertised),
                                f'{option} is not advertised for {name}')

    def test_build_dry_run_json_and_diff_clean_run_from_other_cwd(self):
        specs = [target(inputs=['input file.txt'])]
        old = self.write_project('old tree', specs, project_id='old',
                                 files={'input file.txt': b'stable input'})
        new = self.write_project('new tree', specs, project_id='new',
                                 files={'input file.txt': b'stable input'})
        diff = self.run_studio('diff', '--old', str(old), '--new', str(new), '--json')
        self.assertEqual(diff.returncode, 0, diff.stderr)
        report = json.loads(diff.stdout)
        self.assertEqual(report['old_project_id'], 'old')
        self.assertEqual(report['new_project_id'], 'new')
        self.assertEqual(report['targets'][0]['status'], 'clean')

        build = self.run_studio('build', '--file', str(old), '--dry-run')
        self.assertEqual(build.returncode, 0, build.stderr)
        plan = json.loads(build.stdout)
        self.assertEqual(plan['order'], ['source'])
        self.assertIn('stages', plan)

    def test_invalid_graph_and_missing_target_keep_child_failure(self):
        cyclic = self.write_project('cycle', [target('a', depends=['b']),
                                              target('b', depends=['a'], outputs=('out/b',))])
        invalid = self.run_studio('build', '--file', str(cyclic), '--dry-run')
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn('cyclic', invalid.stderr.lower())
        self.assertNotIn('Traceback', invalid.stderr + invalid.stdout)

        valid = self.write_project('valid', [target()])
        missing = self.run_studio('build', '--file', str(valid), '--target', 'absent', '--dry-run')
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn('target', missing.stderr.lower())
        self.assertNotIn('Traceback', missing.stderr + missing.stdout)

    def test_build_execution_request_says_only_planning_is_available(self):
        source = self.write_project('execution request', [target()])
        result = self.run_studio('build', '--file', str(source))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('only', result.stderr.lower())
        self.assertIn('planning', result.stderr.lower())


if __name__ == '__main__':
    unittest.main()
