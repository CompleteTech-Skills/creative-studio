"""Splitting the regression scope over processes must never lose or hide a test."""
from functools import partial
import multiprocessing
from pathlib import Path
import re
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import verify_public_delivery as gate
import test_rig_gate as rig_gate

PASSING = '''
import unittest
class Passing(unittest.TestCase):
    def test_one(self): print('line from {name}')
    def test_two(self): pass
'''


class ShardedRegressionTests(unittest.TestCase):
    def test_scene3d_catalog_equivalence_stays_in_3d_gates(self):
        catalog = 'test_rig_scene3d_catalog.py'
        old_name = 'test_scene3d_catalog_equivalence.py'
        self.assertNotIn(old_name, gate.regression_modules('2d'))
        self.assertNotIn(catalog, gate.regression_modules('2d'))
        self.assertIn(catalog, rig_gate.GROUPS['interoperability'])
        self.assertIn('test_rig_scene3d_catalog',
                      (ROOT / '.github/workflows/scene3d-service.yml').read_text(encoding='utf-8'))
        discovered = []
        def discover(_directory, pattern):
            discovered.append(pattern)
            return unittest.TestSuite()
        with patch.object(sys, 'argv', ['test_rig_gate.py', 'compatibility']), \
                patch.object(sys, 'path', list(sys.path)), \
                patch.object(unittest.defaultTestLoader, 'discover', side_effect=discover):
            self.assertEqual(rig_gate.main(), 0)
        self.assertNotIn(old_name, discovered)
        self.assertNotIn(catalog, discovered)
        self.assertIn('class CatalogEquivalenceTests', (ROOT / 'tests' / catalog).read_text(encoding='utf-8'))

    def test_pointcloud_icp_is_in_model3d_not_2d(self):
        tests = ROOT / 'tests'
        name = 'test_model3d_pointcloud_icp.py'
        self.assertIn(name, [path.name for path in tests.glob('test_model3d_*.py')])
        self.assertNotIn(name, gate.regression_modules('2d'))
        self.assertNotIn('test_pointcloud_icp.py', gate.regression_modules('2d'))

    def test_pointcloud_acceptance_is_in_model3d_not_2d(self):
        tests = ROOT / 'tests'
        name = 'test_model3d_pointcloud_acceptance.py'
        self.assertIn(name, [path.name for path in tests.glob('test_model3d_*.py')])
        self.assertNotIn(name, gate.regression_modules('2d'))
        self.assertFalse((tests / 'test_pointcloud_acceptance.py').exists())

    def run_gate(self, files, **options):
        """Run synthetic test files through the real worker processes."""
        with tempfile.TemporaryDirectory(prefix='hatch-shards-') as temporary:
            root = Path(temporary).resolve()
            tests, destination = root / 'tests', root / 'out'
            tests.mkdir()
            destination.mkdir()
            for name, source in files.items():
                (tests / name).write_text(source, encoding='utf-8')
            # Discovery imports these files here as well; leave no trace of them.
            try:
                with patch.object(sys, 'path', list(sys.path)), \
                        patch.object(gate, 'EXCLUSIVE_MODULES', options.pop('alone', frozenset())):
                    report = gate.run_tests(destination, directory=tests, **options)
            finally:
                for name in files:
                    sys.modules.pop(name.removesuffix('.py'), None)
            self.assertEqual([path.name for path in destination.iterdir()], ['tests.log'])
            log = (destination / 'tests.log').read_text(encoding='utf-8')
            self.assertEqual(report['log_sha256'], gate.file_sha(destination / 'tests.log'))
        return report, log

    def passing(self, *names):
        return {f'test_shard_{name}.py': PASSING.format(name=name) for name in names}

    def test_log_order_and_results_do_not_depend_on_the_workers(self):
        files = self.passing('a', 'b', 'c', 'd', 'e')
        # The first file finishes last, so completion order differs from file order.
        files['test_shard_a.py'] = 'import time\n' + files['test_shard_a.py'].replace('pass\n', 'time.sleep(1)\n')
        logs = []
        for workers, alone in ((1, ()), (4, ('test_shard_b.py',))):
            report, log = self.run_gate(files, workers=workers, alone=frozenset(alone))
            self.assertTrue(report['ok'], report)
            self.assertEqual((report['run'], report['workers'], report['not_started']), (10, workers, []))
            self.assertEqual(sorted(report['module_seconds']), sorted(files))
            logs.append(re.sub(r'in \d+\.\d{3}s', 'in Xs', log))
        self.assertEqual(logs[0], logs[1])
        self.assertEqual(re.findall('line from (.)', logs[0]), list('abcde'))
        self.assertTrue(logs[0].endswith('Ran 10 tests in Xs\n\nOK\n'), logs[0])

    def test_failure_error_skip_and_unexpected_success_each_fail_the_gate(self):
        body = 'import unittest\nclass Case(unittest.TestCase):\n    {}\n'
        cases = {
            'failure': "def test_bad(self): self.fail('seen failure')",
            'error': "def test_bad(self): raise RuntimeError('seen error')",
            'skip': "def test_bad(self): self.skipTest('seen skip')",
            'class skip': "@classmethod\n    def setUpClass(cls): raise unittest.SkipTest('seen class skip')\n"
                          "    def test_bad(self): pass",
            'success': "@unittest.expectedFailure\n    def test_bad(self): pass",
        }
        for kind, source in cases.items():
            with self.subTest(kind=kind):
                report, log = self.run_gate({**self.passing('a'), 'test_shard_z.py': body.format(source)}, workers=2)
                self.assertFalse(report['ok'])
                self.assertEqual(report['failures'], int(kind == 'failure'))
                self.assertEqual(report['errors'], int(kind == 'error'))
                self.assertEqual(len(report['unexpected_skips']), int('skip' in kind))
                self.assertIn('seen ' + kind if kind != 'success' else 'UNEXPECTED SUCCESS: test_shard_z', log)
        with self.subTest(kind='allowed skip'), patch.object(
                gate, 'OPTIONAL_NATIVE_KRITA', 'test_shard_z.Case.test_bad'):
            report, _ = self.run_gate({'test_shard_z.py': body.format(cases['skip'])}, workers=2)
            self.assertTrue(report['ok'], report)
            self.assertEqual(len(report['skipped']), 1)

    def test_windows_dopesheet_skips_require_specific_platform_limits(self):
        cases = gate._cases(gate.load_module('test_storyboard_dopesheet.py'))
        ids = {case.id().split('.')[-1]: case.id() for case in cases}
        fifo = {'test': ids['test_project_rejects_fifo_without_waiting_for_writer'],
                'reason': 'Requires named pipes'}
        links = {'test': ids['test_project_rejects_internal_file_and_directory_symlinks'],
                 'reason': 'Creating symlinks requires Windows privileges'}
        clip_links = {'test': gate.WINDOWS_NO_SYMLINK_PRIVILEGE, 'reason': 'no symlink privilege'}
        fifo_tests = [{'test': name, 'reason': 'named pipes require POSIX'}
                      for name in gate.WINDOWS_NO_FIFO_TESTS]
        other = dict(links, test=ids['test_production_manifest_size_limit'])
        wrong = [dict(fifo, reason='unrelated'), dict(links, reason='unrelated'), other]
        for system, skipped, unexpected in (
                (SimpleNamespace(name='nt'), [fifo, links], []),
                (SimpleNamespace(name='nt'), [fifo, links, clip_links, *fifo_tests], []),
                (SimpleNamespace(name='nt', mkfifo=object()), [fifo, links, *fifo_tests], [fifo, *fifo_tests]),
                (SimpleNamespace(name='nt'), [fifo, links] + wrong, wrong),
                (SimpleNamespace(name='posix'), [fifo, links, *fifo_tests], [fifo, links, *fifo_tests])):
            system.environ = {}
            summary = gate._merge_results([], {}, {}, {})
            summary['skipped'] = skipped
            with self.subTest(system=system, skipped=skipped), patch.object(gate, 'os', system), \
                    patch.object(gate, '_merge_results', return_value=summary):
                report, _ = self.run_gate({}, workers=1)
                self.assertEqual(report['unexpected_skips'], unexpected)
                self.assertEqual(report['ok'], not unexpected)

    def test_only_windows_allows_platform_specific_particle_and_clip_skips(self):
        cases = list(gate._cases(gate.load_module('test_vfx2d_particles.py')))
        names = {'test_a_missing_parent_that_becomes_a_symlink_is_refused',
                 'test_missing_parents_are_created_inside_the_pinned_ancestor'}
        skips = [{'test': case.id(), 'reason': 'requires POSIX'} for case in cases
                 if case.id().split('.')[-1] in names]
        clips = list(gate._cases(gate.load_module('test_vector_clip2d_contracts.py')))
        skips.extend({'test': case.id(), 'reason': 'no symlink privilege'} for case in clips
                     if case.id().endswith('.test_symbolic_links_and_link_loops_are_refused'))
        self.assertEqual(len(skips), 3)
        other = {'test': 'test_vfx2d_particles.HostileInputTests.test_existing_output_is_never_replaced',
                 'reason': 'unexpected'}
        for system, skipped, unexpected in (('nt', skips, []), ('nt', skips + [other], [other]),
                                            ('posix', skips, skips)):
            summary = gate._merge_results([], {}, {}, {})
            summary['skipped'] = skipped
            with self.subTest(system=system, skipped=skipped), \
                    patch.object(gate, 'os', SimpleNamespace(name=system, environ={})), \
                    patch.object(gate, '_merge_results', return_value=summary):
                report, _ = self.run_gate({}, workers=1)
                self.assertEqual(report['unexpected_skips'], unexpected)
                self.assertEqual(report['ok'], not unexpected)

    def test_only_windows_allows_the_two_posix_storyboard_skips(self):
        cases = list(gate._cases(gate.load_module('test_storyboard_sheet.py')))
        names = {'test_fifo_inputs_do_not_block', 'test_replacement_with_symlink_is_rejected'}
        skips = [{'test': case.id(), 'reason': 'requires POSIX'} for case in cases
                 if case.id().split('.')[-1] in names]
        self.assertEqual(len(skips), 2)
        other = {'test': 'test_storyboard_sheet.StoryboardTest.test_invalid_records',
                 'reason': 'unexpected'}
        for system, skipped, unexpected in (('nt', skips, []), ('nt', skips + [other], [other]),
                                            ('posix', skips, skips)):
            summary = gate._merge_results([], {}, {}, {})
            summary['skipped'] = skipped
            with self.subTest(system=system, skipped=skipped), \
                    patch.object(gate, 'os', SimpleNamespace(name=system, environ={})), \
                    patch.object(gate, '_merge_results', return_value=summary):
                report, _ = self.run_gate({}, workers=1)
                self.assertEqual(report['unexpected_skips'], unexpected)
                self.assertEqual(report['ok'], not unexpected)

    def test_only_windows_without_mkfifo_allows_fifo_skips(self):
        atlas_cases = list(gate._cases(gate.load_module('test_studio_qa_cli_integration.py')))
        style_cases = list(gate._cases(gate.load_module('test_style_catalog.py')))
        skips = [
            {'test': case.id(), 'reason': 'named pipes require POSIX'}
            for case in style_cases + atlas_cases
            if case.id().split('.')[-1] in {
                'test_loader_rejects_named_pipes_without_blocking',
                'test_idle_fifo_returns_invalid_without_blocking',
            }
        ]
        self.assertEqual(len(skips), 2)
        other = {
            'test': 'test_studio_qa_cli_integration.AtlasCliIntegration.test_exact_thresholds_pass_and_keep_evidence_scope',
            'reason': 'unexpected',
        }
        cases = (
            ('nt', False, skips, []),
            ('nt', False, skips + [other], [other]),
            ('nt', True, skips, skips),
            ('posix', False, skips, skips),
            ('posix', True, skips, skips),
        )
        for system, has_mkfifo, skipped, unexpected in cases:
            summary = gate._merge_results([], {}, {}, {})
            summary['skipped'] = skipped
            fake_os = SimpleNamespace(name=system, environ={})
            if has_mkfifo:
                fake_os.mkfifo = object()
            with self.subTest(system=system, has_mkfifo=has_mkfifo, skipped=skipped), \
                    patch.object(gate, 'os', fake_os), \
                    patch.object(gate, '_merge_results', return_value=summary):
                report, _ = self.run_gate({}, workers=1)
                self.assertEqual(report['unexpected_skips'], unexpected)
                self.assertEqual(report['ok'], not unexpected)

    def test_module_that_cannot_be_imported_fails_the_gate(self):
        report, log = self.run_gate({**self.passing('a'), 'test_shard_z.py': 'import no_such_module_here\n'}, workers=2)
        self.assertFalse(report['ok'])
        self.assertEqual((report['run'], report['errors']), (3, 1))
        self.assertIn('no_such_module_here', report['failure_details'][0]['traceback'])
        self.assertIn('no_such_module_here', log)

    def test_crashed_worker_fails_the_gate_and_names_the_module(self):
        crash = PASSING.format(name='crash').replace('pass\n', '__import__("os")._exit(0)\n')
        files = {**self.passing('a', 'z'), 'test_shard_m.py': crash}
        report, log = self.run_gate(files, workers=1)
        self.assertFalse(report['ok'])
        self.assertEqual(report['run'], 2)
        details = {item['test']: item['traceback'] for item in report['failure_details']}
        self.assertIn('its worker process died', details['test_shard_m.py'])
        self.assertIn('stopped in test_shard_m.py', details['test_shard_z.py'])
        self.assertEqual(len(report['not_started']), 4)
        self.assertIn('test_two (test_shard_m.Passing.test_two) ... \ntest_shard_m.py did not finish', log)

    def test_hung_worker_is_stopped_at_the_time_limit(self):
        hang = PASSING.format(name='hang').replace('pass\n', '__import__("time").sleep(600)\n')
        stopped, kill = [], multiprocessing.process.BaseProcess.kill

        def slow_kill(process):  # Windows also returns before the process is gone.
            stopped.append(process)
            threading.Timer(.3, kill, (process,)).start()
        with patch.object(multiprocessing.process.BaseProcess, 'kill', slow_kill):
            report, _ = self.run_gate({'test_shard_h.py': hang}, workers=1, time_limit=2)
            # Windows can't delete a log that a dying worker still has open.
            self.assertEqual([process.is_alive() for process in stopped], [False])
        self.assertFalse(report['ok'])
        self.assertLess(report['seconds'], 60)
        self.assertIn('still running at the time limit', report['failure_details'][0]['traceback'])

    def test_worker_that_runs_other_tests_than_expected_fails_the_gate(self):
        report = {'ok': True, 'run': 1, 'started': ['m.C.test_new'], 'failures': [], 'errors': [], 'skipped': [],
                  'unexpected_successes': []}
        merged = gate._merge_results(['test_m.py'], {'test_m.py': ['m.C.test_old']}, {'test_m.py': report}, {})
        self.assertFalse(merged['ok'])
        self.assertEqual(merged['not_started'], ['m.C.test_old'])
        self.assertIn('m.C.test_new', merged['errors'][0]['traceback'])

    def test_plan_uses_every_module_once_and_is_balanced(self):
        self.assertEqual(gate.plan_shards({'a': 10, 'b': 90, 'c': 30, 'd': 50, 'e': 40}, 2), [['b', 'c'], ['a', 'd', 'e']])
        self.assertEqual(gate.plan_shards({'only': 3}, 6), [['only']])
        modules = dict.fromkeys(gate.regression_modules(), 20)
        for workers in range(1, 7):
            shards = gate.plan_shards(modules, workers)
            self.assertEqual(sorted(name for shard in shards for name in shard), sorted(modules))
            self.assertEqual(len(shards), workers)
            self.assertEqual(shards, gate.plan_shards(dict(reversed(modules.items())), workers))

    def test_scenes_run_side_by_side_and_one_failure_fails_the_render(self):
        together, seen = threading.Barrier(len(gate.SCENES), timeout=30), []

        def scene(project, destination, scene_id, frames, seconds, *, compact, video):
            together.wait()  # Breaks unless every scene has its own thread.
            if scene_id == broken:
                raise ValueError('changed frame in ' + scene_id)
            return {'frames': frames}

        for broken in (None, gate.SCENES[1][0]):
            with self.subTest(broken=broken), tempfile.TemporaryDirectory(prefix='hatch-scenes-') as temporary, \
                    patch.object(gate, 'verify_scene', scene):
                render = partial(gate.render_delivery, Path(temporary), Path(temporary), compact=False, video=False,
                                 checkpoint=lambda reports: seen.append(list(reports)))
                if broken:
                    with self.assertRaisesRegex(ValueError, 'changed frame in ' + broken):
                        render()
                else:
                    self.assertEqual(list(render()), [name for name, _, _ in gate.SCENES])
        first, second = (name for name, _, _ in gate.SCENES)
        self.assertEqual(seen, [[first], [first, second], [first]])

    def test_costs_only_order_the_work_and_may_be_outdated(self):
        with patch.object(gate, 'MODULE_SECONDS', {'gone.py': 900, 'slow.py': 51.0, 'also_slow.py': 46.5}):
            self.assertEqual(gate.plan_shards({'also_slow.py': 1, 'many.py': 100, 'slow.py': 1}, 2),
                             [['slow.py'], ['also_slow.py', 'many.py']])

    def test_each_system_plans_with_its_own_costs(self):
        windows, posix = gate.WINDOWS_MODULE_SECONDS, gate.POSIX_MODULE_SECONDS
        self.assertIs(gate.MODULE_SECONDS, windows if sys.platform == 'win32' else posix)
        modules = dict.fromkeys(gate.regression_modules(), 20)
        for table in (windows, posix):
            slowest = sorted(table, key=table.get, reverse=True)
            for workers in range(gate.MIN_TEST_WORKERS, gate.MAX_TEST_WORKERS + 1):
                with self.subTest(slowest=slowest[0], workers=workers), \
                        patch.object(gate, 'MODULE_SECONDS', table):
                    shards = gate.plan_shards(modules, workers)
                    self.assertEqual(sorted(name for shard in shards for name in shard), sorted(modules))
                    # The slowest files must not wait for each other.
                    for shard in shards:
                        self.assertLessEqual(len(set(shard) & set(slowest[:workers])), 1)

    def test_every_module_that_must_run_alone_still_exists(self):
        modules = set(gate.regression_modules())
        self.assertIn(Path(__file__).name, modules)
        self.assertEqual(gate.EXCLUSIVE_MODULES - modules, set())


if __name__ == '__main__':
    unittest.main()
