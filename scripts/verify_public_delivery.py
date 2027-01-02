#!/usr/bin/env python3
"""Reproduce the public delivery gates using only this checkout's pinned inputs.

The default restores the production project and verifies a portable archive.
--tests runs every 2D regression; --test-scope all also includes optional 3D
regressions and requires their tools. Test files are shared between worker
processes; --test-workers 1 runs them one after another. --render validates both
complete films and editor handoffs. --video additionally requires working
FFmpeg/ffprobe. --compact keeps
all frame/audio checks but retains only reports, storyboards, movies and one
layered drawing per scene; complete editor handoffs are exercised in normal mode.
No provider, new TTS recording or artistic approval is requested or inferred.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import contextlib
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import unittest

from PIL import __version__ as pillow_version

from production_contracts import load_project
from production_delivery import restore_pilot, verify_delivery
from production_sources import _new_destination
import production_workflow as workflow

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / 'examples/production-pilot'
TESTS = ROOT / 'tests'
SCENES = (('seed-exchange', 432, 36), ('garden-promise', 264, 22))  # Name, frames, seconds.
# Workers for the regression scope: at least 4, because most of the time goes to
# waiting for child processes, and at most 6.
MIN_TEST_WORKERS, MAX_TEST_WORKERS = 4, 6
REGRESSION_SECONDS = 25 * 60  # Below the 45 minute CI job limit, so a hang is reported.
STOP_SECONDS = 30  # Longest wait for killed workers to be gone.
# These tests give a real child process 0.2 to 3 seconds, so a busy computer could
# fail them. They run one at a time after the shared work is done.
EXCLUSIVE_MODULES = frozenset({'test_decomposition_analysis.py', 'test_silent_video.py'})
# Rough costs that balance the workers. They never decide what runs: a file that
# is not listed counts by its number of tests, and an outdated number only costs
# time. report.json has the measured value for every file under module_seconds.
# Windows has its own table, because other files are the slow ones there.
DEFAULT_TEST_SECONDS = 0.1
POSIX_MODULE_SECONDS = {
    'test_workflow.py': 44, 'test_schemas_and_compatibility.py': 41,
    'test_style_catalog.py': 39, 'test_director_contracts.py': 28,
    'test_state_integration.py': 24, 'test_capabilities.py': 24,
    'test_demonstrations.py': 21, 'test_director_budget_native.py': 9,
    'test_decomposition_review.py': 8, 'test_decomposition_assisted.py': 7,
    'test_decomposition_integrity.py': 7, 'test_decomposition_cli.py': 6,
    'test_director_budget_recovery.py': 6, 'test_silent_video_diagnostic_boundaries.py': 6,
}
WINDOWS_MODULE_SECONDS = {  # Files of at least 10 seconds.
    'test_state_integration.py': 182, 'test_capabilities.py': 176,
    'test_demonstrations.py': 158, 'test_workflow.py': 158,
    'test_schemas_and_compatibility.py': 140, 'test_playback_extended.py': 82,
    'test_style_catalog.py': 74, 'test_director_budget_native.py': 65,
    'test_production_workflow.py': 32, 'test_decomposition_reuse.py': 29,
    'test_director_budget_recovery.py': 25, 'test_decomposition_review.py': 24,
    'test_in_process_tools.py': 22, 'test_decomposition_assisted.py': 21,
    'test_decomposition_integrity.py': 20, 'test_production_preview.py': 20,
    'test_director_contracts.py': 15, 'test_production_render.py': 14,
    'test_decomposition.py': 14, 'test_production_sources.py': 13,
    'test_decomposition_cli.py': 12, 'test_decomposition_layers.py': 11,
    'test_asset_library.py': 11, 'test_asset_library_versions.py': 11,
}
MODULE_SECONDS = WINDOWS_MODULE_SECONDS if os.name == 'nt' else POSIX_MODULE_SECONDS
OPTIONAL_NATIVE_KRITA = (
    'test_production_adapter.ProductionAdapterTests.'
    'test_actual_local_krita_import_export_and_layer_roundtrip')
WINDOWS_POSIX_ONLY_PARTICLE_TESTS = (
    'test_vfx2d_particles.HostileInputTests.test_a_missing_parent_that_becomes_a_symlink_is_refused',
    'test_vfx2d_particles.HostileInputTests.test_missing_parents_are_created_inside_the_pinned_ancestor',
)
WINDOWS_POSIX_ONLY_STORYBOARD_TESTS = (
    'test_storyboard_sheet.StoryboardTest.test_fifo_inputs_do_not_block',
    'test_storyboard_sheet.StoryboardTest.test_replacement_with_symlink_is_rejected',
)
WINDOWS_NO_SYMLINK_PRIVILEGE = (
    'test_vector_clip2d_contracts.CommandTests.test_symbolic_links_and_link_loops_are_refused')
WINDOWS_NO_FIFO = (
    'test_style_catalog.CatalogIntegrityTests.'
    'test_loader_rejects_named_pipes_without_blocking')
WINDOWS_NO_FIFO_TESTS = (
    WINDOWS_NO_FIFO,
    'test_studio_qa_cli_integration.AtlasCliIntegration.'
    'test_idle_fifo_returns_invalid_without_blocking',
)


def default_workers():
    return max(MIN_TEST_WORKERS, min(MAX_TEST_WORKERS, os.cpu_count() or 1))


def write_json(path, value):
    path = Path(path)
    # Keep the last valid checkpoint if a disk fills during a later write.
    payload = (json.dumps(value, sort_keys=True, indent=2) + '\n').encode('utf-8')
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def checkout_snapshot():
    names = subprocess.run(['git', '-C', str(ROOT), 'ls-files', '-z', '--cached', '--others',
                            '--exclude-standard'], check=True, capture_output=True).stdout
    paths = sorted(set(os.fsdecode(name) for name in names.split(b'\0') if name))
    return {name: file_sha(ROOT / name) for name in paths if (ROOT / name).is_file()}


def regression_modules(scope='2d', directory=TESTS):
    """Name every test file of a scope; a new test file needs no registration."""
    if scope not in ('2d', 'all'):
        raise ValueError('unknown regression scope: ' + str(scope))
    directory = Path(directory)
    names = []
    for path in sorted(directory.glob('test_*.py')):
        if scope == '2d' and path.name.startswith(('test_rig_', 'test_model3d_', 'test_render3d_', 'test_animation3d_')):
            continue
        names.append(path.name)
    return names


def load_module(name, directory=TESTS):
    """Discover one test file. An import failure becomes a test that errors."""
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    return unittest.TestLoader().discover(str(directory), pattern=name)


def build_regression_suite(scope='2d'):
    """Select modules before import so 2D delivery needs no optional 3D tools."""
    suite = unittest.TestSuite()
    for name in regression_modules(scope):
        suite.addTests(load_module(name))
    return suite


def _cases(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _cases(item)
        else:
            yield item


def plan_shards(modules, workers):
    """Longest processing time first: heaviest module to the least loaded worker.

    modules maps a file name to its number of tests. The plan depends only on
    the arguments and the operating system's cost table, so the same checkout
    always groups modules the same way on the same system.
    """
    def cost(name):
        return MODULE_SECONDS.get(name, modules[name] * DEFAULT_TEST_SECONDS)
    shards = [[] for _ in range(max(1, min(workers, len(modules))))]
    loads = [0.0] * len(shards)
    for name in sorted(modules, key=lambda name: (-cost(name), name)):
        target = loads.index(min(loads))
        shards[target].append(name)
        loads[target] += cost(name)
    return [sorted(shard) for shard in shards]


class ModuleResult(unittest.TextTestResult):
    """Remember which tests started and where the per-test lines end."""

    def startTestRun(self):
        super().startTestRun()
        self.started, self.lines_end = [], 0

    def startTest(self, test):
        self.started.append(test.id())
        super().startTest(test)

    def stopTestRun(self):
        super().stopTestRun()
        self.stream.flush()
        self.lines_end = self.stream.tell()


def run_module(name, directory, log):
    """Worker entry point: run one test file and return plain, picklable facts."""
    suite = load_module(name, directory)
    started = time.monotonic()
    with Path(log).open('w', encoding='utf-8', newline='\n') as stream:
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            result = unittest.TextTestRunner(stream=stream, verbosity=2,
                                             resultclass=ModuleResult).run(suite)

    def details(entries):
        return [{'test': test.id(), 'description': result.getDescription(test), 'traceback': text}
                for test, text in entries]
    return {'ok': result.wasSuccessful(), 'run': result.testsRun, 'started': result.started,
            'failures': details(result.failures), 'errors': details(result.errors),
            'skipped': [{'test': test.id(), 'reason': reason} for test, reason in result.skipped],
            'unexpected_successes': [test.id() for test in result.unexpectedSuccesses],
            'lines_end': result.lines_end, 'seconds': round(time.monotonic() - started, 3)}


def _run_shards(shards, directory, logs, deadline):
    """Give each shard its own single-process pool, so a crash names its module.

    Returns (results, incomplete). Whatever a crashed or hung worker did not
    finish is reported as incomplete, never silently left out.
    """
    results, incomplete = {}, {}
    context = multiprocessing.get_context('spawn')  # What Windows and macOS use; same everywhere.
    pools = [ProcessPoolExecutor(max_workers=1, mp_context=context) for _ in shards]
    pending = [[(name, pool.submit(run_module, name, str(directory), str(logs / (name + '.log'))))
                for name in shard] for pool, shard in zip(pools, shards)]
    everything = [future for shard in pending for _, future in shard]
    try:
        _, late = wait(everything, timeout=max(0, deadline - time.monotonic()))
    except BaseException:
        late = everything
        raise
    finally:
        if late:
            children = multiprocessing.active_children()
            for child in children:
                child.kill()
            gone = time.monotonic() + STOP_SECONDS
            for child in children:  # Windows keeps a dying worker's log file open.
                child.join(max(0, gone - time.monotonic()))
        for pool in pools:
            pool.shutdown(wait=not late, cancel_futures=True)
    for shard in pending:
        stopped_in = None
        for name, future in shard:
            if stopped_in is None and future not in late:
                error = future.exception()
                if error is None:
                    results[name] = future.result()
                    continue
                if not isinstance(error, BrokenProcessPool):
                    incomplete[name] = ('the runner failed: ' + ''.join(
                        traceback.format_exception(error)).rstrip())
                    continue
                stopped_in, reason = name, 'its worker process died'
            elif stopped_in is None:
                stopped_in, reason = name, 'it was still running at the time limit'
            else:
                incomplete[name] = 'never ran because the same worker stopped in ' + stopped_in
                continue
            incomplete[name] = 'did not finish: ' + reason
    return results, incomplete


def run_tests(destination, *, scope='2d', workers=None, directory=TESTS,
              time_limit=REGRESSION_SECONDS):
    """Missing required dependencies and unexpected skips fail the delivery gate.

    Test files are spread over worker processes. Files whose tests allow a child
    process only a very short time run afterwards, one at a time. The log and the
    report follow file name order, whichever worker finishes first.
    """
    os.environ['HATCH_DECOMPOSITION_BROWSER_TEST'] = '1'
    workers = default_workers() if workers is None else workers
    started = time.monotonic()
    names = regression_modules(scope, directory)
    # Discover here too: the workers must start exactly these tests, or the gate fails.
    expected = {name: [test.id() for test in _cases(load_module(name, directory))] for name in names}
    shared = {name: len(expected[name]) for name in names if name not in EXCLUSIVE_MODULES}
    shards = plan_shards(shared, workers) if shared else []
    alone = [name for name in names if name in EXCLUSIVE_MODULES]
    results, incomplete = {}, {}
    with tempfile.TemporaryDirectory(prefix='.test-logs-', dir=destination,
                                     ignore_cleanup_errors=True) as temporary:
        logs = Path(temporary)
        for group in (shards, [alone] if alone else []):
            done, unfinished = _run_shards(group, directory, logs, started + time_limit)
            results.update(done)
            incomplete.update(unfinished)
        seconds = round(time.monotonic() - started, 3)
        summary = _merge_results(names, expected, results, incomplete)
        _write_tests_log(destination / 'tests.log', names, logs, results, summary, seconds)
    skipped = summary['skipped']
    allowed = {OPTIONAL_NATIVE_KRITA}
    allowed_pairs = set()
    if os.name == 'nt':
        allowed.update(WINDOWS_POSIX_ONLY_PARTICLE_TESTS)
        allowed.update(WINDOWS_POSIX_ONLY_STORYBOARD_TESTS)
        allowed.add(WINDOWS_NO_SYMLINK_PRIVILEGE)
        dopesheet = 'test_storyboard_dopesheet.DopesheetTests.'
        # The symlink test reports this reason only for Windows error 1314.
        allowed_pairs.add((dopesheet + 'test_project_rejects_internal_file_and_directory_symlinks',
                           'Creating symlinks requires Windows privileges'))
        if not hasattr(os, 'mkfifo'):
            allowed.update(WINDOWS_NO_FIFO_TESTS)
            allowed_pairs.add((dopesheet + 'test_project_rejects_fifo_without_waiting_for_writer',
                               'Requires named pipes'))
    unexpected = [item for item in skipped if item['test'] not in allowed
                  and (item['test'], item['reason']) not in allowed_pairs]
    return {'ok': summary['ok'] and not unexpected, 'scope': scope,
            'run': summary['run'], 'failures': len(summary['failures']),
            'errors': len(summary['errors']), 'skipped': skipped,
            'unexpected_skips': unexpected, 'not_started': summary['not_started'],
            'seconds': seconds, 'workers': len(shards),
            'module_seconds': {name: results[name]['seconds'] for name in names if name in results},
            'log': 'tests.log', 'log_sha256': file_sha(destination / 'tests.log'),
            'failure_details': [{'test': item['test'], 'traceback': item['traceback']}
                                for item in summary['failures'] + summary['errors']]}


def _merge_results(names, expected, results, incomplete):
    """Combine module results in file name order and account for every test."""
    merged = {'run': 0, 'failures': [], 'errors': [], 'skipped': [], 'unexpected_successes': [],
              'not_started': []}
    for name in names:
        result = results.get(name)
        started = Counter()
        if result is None:
            merged['errors'].append({'test': name, 'description': name, 'traceback': incomplete[name] + '\n'})
        else:
            started = Counter(result['started'])
            merged['run'] += result['run']
            for key in ('failures', 'errors', 'skipped', 'unexpected_successes'):
                merged[key] += result[key]
        merged['not_started'] += sorted((Counter(expected[name]) - started).elements())
        extra = sorted((started - Counter(expected[name])).elements())
        if extra:
            merged['errors'].append({'test': name, 'description': name,
                                     'traceback': 'started undiscovered tests: ' + ', '.join(extra) + '\n'})
    merged['ok'] = (all(result['ok'] for result in results.values()) and not incomplete
                    and not merged['errors'] and not merged['not_started'])
    return merged


def _write_tests_log(path, names, logs, results, summary, seconds):
    """Write one log in the layout of a single unittest run."""
    with path.open('w', encoding='utf-8', errors='backslashreplace', newline='\n') as log:
        for name in names:
            part = logs / (name + '.log')
            if part.is_file():  # A crashed worker leaves the lines it had written.
                data = part.read_bytes()
                if name in results:
                    data = data[:results[name]['lines_end']]
                log.write(data.decode('utf-8', 'replace'))
                if name not in results:
                    log.write('\n' + name + ' did not finish\n')
        log.write('\n')
        for flavour, items in (('ERROR', summary['errors']), ('FAIL', summary['failures'])):
            for item in items:
                log.write('=' * 70 + '\n' + flavour + ': ' + item['description'] + '\n'
                          + '-' * 70 + '\n' + item['traceback'] + '\n')
        for test in summary['unexpected_successes']:
            log.write('UNEXPECTED SUCCESS: ' + test + '\n')
        for test in summary['not_started']:
            log.write('NOT STARTED: ' + test + '\n')
        counts = [(key, len(summary[name])) for key, name in (
            ('failures', 'failures'), ('errors', 'errors'), ('skipped', 'skipped'),
            ('unexpected successes', 'unexpected_successes'), ('not started', 'not_started'))]
        noted = ', '.join(f'{key}={count}' for key, count in counts if count)
        log.write('-' * 70 + f"\nRan {summary['run']} tests in {seconds:.3f}s\n\n"
                  + ('OK' if summary['ok'] else 'FAILED') + (f' ({noted})' if noted else '') + '\n')


def archive_roundtrip(project, destination):
    archive = destination / 'portable-project.zip'
    exported = workflow.archive_project(project, archive)
    original = json.loads((project / 'production-workflow.json').read_bytes())
    with tempfile.TemporaryDirectory(prefix='.archive-check-', dir=destination) as temporary:
        restored_path = Path(temporary) / 'project'
        restored = workflow.restore_project(archive, restored_path)
        state = json.loads((restored_path / 'production-workflow.json').read_bytes())
        if state['reviews'] != original['reviews']:
            raise ValueError('portable archive changed the historical review records')
        load_project(restored_path)
    return {'verified': True, 'sha256': exported['sha256'],
            'file_count': exported['file_count'], 'path': archive.name,
            'review_records_preserved': len(original['reviews']),
            'restoration_event_appended': True, 'renderer_changed': restored['renderer_changed'],
            'external_integration_verified': False}


def verify_scene(project, destination, scene_id, frames, seconds, *, compact, video):
    """Render one production scene, check that a repeat reuses it, and export it."""
    from production_adapter import export_editor_handoff, export_openraster, validate_handoff
    from production_render import contact_sheet, render_scene, render_shot, validate_render, mux_video
    bundle = load_project(project)  # Scenes run side by side, so none shares a loaded project.
    evidence = destination / 'evidence'

    def progress(event):
        done = event.get('completed', 0)
        if done == 1 or done == event.get('total') or done % 120 == 0:
            # One write per line keeps lines whole while two scenes report.
            sys.stdout.write(json.dumps({'render_progress': {'scene': scene_id, **event}}) + '\n')
            sys.stdout.flush()

    render = project / 'renders' / scene_id
    first = render_scene(bundle, scene_id, render, track_layers=not compact, progress=progress)
    valid = validate_render(render)
    if (valid['frame_count'] != frames or valid['duration'] != {'numerator': seconds, 'denominator': 1}
            or valid['sample_count'] != seconds * 48000 or first['fixture']):
        raise ValueError('production scene frame/audio contract differs: ' + scene_id)
    # Resume must reuse every frame, preserve each raster hash and preserve
    # the persisted manifest. Counters themselves are intentionally transient.
    second = render_scene(bundle, scene_id, render, track_layers=not compact)
    repeated = validate_render(render)
    if (second['operation'] != {'rendered_frames': 0, 'reused_frames': frames}
            or valid != repeated or first['frames'] != second['frames']):
        raise ValueError('repeat render differs or failed to reuse verified frames: ' + scene_id)
    sheet = contact_sheet(render, evidence / (scene_id + '.png'))
    summary = {'validation': valid, 'initial_operation': first['operation'],
               'repeat_operation': second['operation'], 'deterministic_resume': True,
               'storyboard_sha256': sheet['sha256'], 'track_layers': not compact,
               'frame_hashes': [entry['sha256'] for entry in first['frames']],
               'audio_sha256': first['audio']['sha256'],
               'visual_review_performed': False, 'new_approval_recorded': False}
    shutil.copyfile(render / 'render-manifest.json', evidence / (scene_id + '-manifest.json'))
    if video:
        movie = mux_video(render)
        shutil.copyfile(render / movie['path'], evidence / (scene_id + '.mp4'))
        summary['video'] = movie
    if compact:
        # A real production frame tests raster layer export without retaining
        # hundreds of auxiliary layer PNGs on a space-constrained workstation.
        shot = first['shots'][0]['id']
        drawing_render = destination / ('drawing-' + scene_id)
        render_shot(bundle, shot, drawing_render, max_frames=1, track_layers=True)
        summary['drawing'] = export_openraster(
            drawing_render, 0, evidence / (scene_id + '.ora'))
        summary['editor_handoff'] = {'performed': False,
            'reason': 'Compact mode verifies a layered drawing; run without --compact for complete editor handoffs.'}
        shutil.rmtree(drawing_render)
        shutil.rmtree(render)
        summary['full_render_files_retained'] = False
    else:
        handoff = destination / 'editor-handoffs' / scene_id
        exported = export_editor_handoff(render, handoff)
        summary['editor_handoff'] = validate_handoff(handoff)
        summary['editor_handoff']['drawings'] = exported['drawings']
        summary['full_render_files_retained'] = True
    return summary


def render_delivery(project, destination, *, compact, video, checkpoint, workers=len(SCENES)):
    """Verify the scenes side by side; each one writes only its own files."""
    (destination / 'evidence').mkdir()
    reports = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {scene_id: pool.submit(verify_scene, project, destination, scene_id, frames, seconds,
                                         compact=compact, video=video)
                   for scene_id, frames, seconds in SCENES}
        for scene_id, future in futures.items():
            reports[scene_id] = future.result()
            checkpoint(reports)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True, help='New directory for reports and reconstructed outputs')
    parser.add_argument('--tests', action='store_true', help='Run the selected regression scope with strict skip accounting')
    parser.add_argument('--test-scope', choices=('2d', 'all'), default='2d',
                        help='2d includes every existing delivery test; all also requires optional 3D dependencies/tools')
    parser.add_argument('--test-workers', type=int, default=default_workers(),
                        help='Processes that share the regression scope (default: %(default)s on this computer)')
    parser.add_argument('--render', action='store_true', help='Render both entire production scenes')
    parser.add_argument('--video', action='store_true', help='Require and validate H.264/AAC movies as well')
    parser.add_argument('--compact', action='store_true', help='Keep reports and media; remove completed frame trees')
    args = parser.parse_args()
    if args.video and not args.render:
        parser.error('--video requires --render')
    if args.test_workers < 1:
        parser.error('--test-workers must be at least 1')
    for name in ('HATCH_PRODUCTION_PILOT', 'HATCH_PRODUCTION_PILOT_ROOT'):
        if os.environ.get(name):
            parser.error(name + ' must be unset; verification uses only the public checkout')
    destination = _new_destination(args.destination)
    if destination == ROOT or destination.is_relative_to(PILOT):
        parser.error('verification output must be outside the retained public pilot')
    destination.mkdir(parents=True)
    revision = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], check=True,
                              capture_output=True, text=True).stdout.strip()
    report = {'schema_version': 1, 'kind': 'hatch-public-delivery-verification', 'status': 'running',
              'revision': revision, 'python': platform.python_version(), 'pillow': pillow_version,
              'platform': platform.system(), 'fixture': False, 'private_asset_override': False,
              'options': {'tests': args.tests, 'test_scope': args.test_scope,
                          'render': args.render, 'video': args.video, 'compact': args.compact},
              'provider_called': False, 'tts_called': False, 'new_approval_recorded': False}
    report['checkout_files_sha256'] = checkout_snapshot()
    report['worktree_dirty'] = bool(subprocess.run(
        ['git', '-C', str(ROOT), 'status', '--porcelain'], check=True,
        capture_output=True, text=True).stdout.strip())
    report_path = destination / 'report.json'
    write_json(report_path, report)
    try:
        print('Verifying all public bundles, provenance and historical evidence.', flush=True)
        report['inventory'] = verify_delivery(PILOT)
        write_json(report_path, report)
        print('Restoring the production project and verifying portable archive roundtrip.', flush=True)
        project = destination / 'project'
        report['restoration'] = restore_pilot(PILOT, project)
        report['archive'] = archive_roundtrip(project, destination)
        write_json(report_path, report)
        if args.tests:
            print('Running the complete ' + args.test_scope + ' regression scope; detailed progress is in tests.log.', flush=True)
            report['tests'] = run_tests(destination, scope=args.test_scope, workers=args.test_workers)
            write_json(report_path, report)
            if not report['tests']['ok']:
                raise ValueError('required regression failed or skipped; inspect report.json and tests.log')
        if args.render:
            def checkpoint(scenes):
                report['scenes'] = scenes
                write_json(report_path, report)
            report['scenes'] = render_delivery(project, destination, compact=args.compact,
                                                video=args.video, checkpoint=checkpoint)
        if checkout_snapshot() != report['checkout_files_sha256']:
            raise ValueError('checkout changed while validation was running; freeze inputs and rerun')
        report['checkout_unchanged'] = True
        report['status'] = 'passed'
        # A compact run is useful evidence but does not claim the complete CI gate.
        report['complete_delivery_gate'] = args.tests and args.render and not args.compact
        write_json(report_path, report)
        print(str(report_path), flush=True)
        return 0
    except Exception as exc:
        report.update(status='failed', error=str(exc), traceback=traceback.format_exc(), complete_delivery_gate=False)
        try:
            write_json(report_path, report)
        except OSError as checkpoint_error:
            print('Could not write failure checkpoint; prior valid report retained: ' + str(checkpoint_error),
                  file=sys.stderr)
        print(str(report_path), file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
