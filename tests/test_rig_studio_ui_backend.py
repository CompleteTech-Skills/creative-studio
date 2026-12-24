"""The rig viewer's renderer choice: WebGL 2, or WebGPU with a recorded fallback."""
import base64
from contextlib import redirect_stderr
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rig import dispatch, parser
from rig_browser import verify_backends
from rig_errors import RigError
from rig_test_helpers import fixture
from rig_viewer import BACKENDS, DEFAULT_BACKEND, create_review_ui

VIEWER = ROOT / 'assets/rig-viewer'


class ReviewBundleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.rig = fixture(self.root)

    def backend(self, name):
        return json.loads((self.root / name / 'review.json').read_bytes())['backend']

    def test_bundle_records_the_choice(self):
        create_review_ui(self.rig, self.root / 'default')
        self.assertEqual(self.backend('default'), 'webgl2')
        for name in BACKENDS:
            create_review_ui(self.rig, self.root / name, backend=name)
            self.assertEqual(self.backend(name), name)
        self.assertEqual((self.root / 'auto/renderer-backend.js').read_bytes(), (VIEWER / 'renderer-backend.js').read_bytes())

    def test_unknown_choice_is_refused_before_anything_is_written(self):
        for value in ('', 'WebGPU', 'private-value', None, True, 1, ['auto'], {'auto': 1}):
            with self.subTest(value=value), self.assertRaises(RigError) as caught:
                create_review_ui(self.rig, self.root / 'refused', backend=value)
            self.assertEqual(caught.exception.report['code'], 'RIG_VIEWER_BACKEND')
            self.assertNotIn('private-value', json.dumps(caught.exception.report))
            self.assertFalse((self.root / 'refused').exists())

    def test_command_line_choice(self):
        base = ['review-ui', '--run-dir', str(self.rig.root), '--destination']
        for arguments, expected in (([], 'webgl2'), (['--backend', 'auto'], 'auto'), (['--backend', 'webgpu'], 'webgpu')):
            name = 'cli' + ''.join(arguments)
            dispatch(parser().parse_args([*base, str(self.root / name), *arguments]))
            self.assertEqual(self.backend(name), expected)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            parser().parse_args([*base, 'x', '--backend', 'webgl'])

    @unittest.skipUnless(os.environ.get('HATCH_RIG_BROWSER_TEST') == '1',
                         'Enable HATCH_RIG_BROWSER_TEST=1 for the Three.js browser integration.')
    def test_browser_requests(self):
        from rig_browser import verify_browser
        create_review_ui(self.rig, self.root / 'auto', backend='auto')
        report = verify_browser(self.rig, self.root / 'auto')
        self.assertTrue(report['ok'])
        self.assertEqual(report['backends']['webgl2']['backend'], 'webgl2')
        auto = report['backends']['auto']
        self.assertEqual(auto['fallbackReason'] is None, auto['backend'] == 'webgpu')


class FakePage:
    """Answers like a viewer page, so the browser check itself can be checked without a browser."""
    def __init__(self, browser):
        self.browser, self.handlers = browser, {}

    def on(self, event, handler):
        self.handlers[event] = handler

    def goto(self, url):
        self.request = url.partition('?backend=')[2]
        for kind, text, source in self.browser.console:
            self.handlers['console'](SimpleNamespace(type=kind, text=text, location={'url': source}))

    def wait_for_function(self, expression, timeout):
        if self.browser.stuck:
            raise TimeoutError

    def evaluate(self, expression, argument=None):
        if argument is None:
            return self.request in BACKENDS or self.browser.unknown_refused
        return deepcopy(self.browser.results[self.request])

    def locator(self, selector):
        return SimpleNamespace(inner_text=lambda: self.browser.message)

    def close(self):
        pass


class BrowserCheckTests(unittest.TestCase):
    def setUp(self):
        def picture(alpha):
            stream = io.BytesIO()
            Image.new('RGBA', (2, 2), (9, 9, 9, alpha)).save(stream, format='PNG')
            return 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode()
        self.picture = picture
        shared = dict(backend='webgl2', telemetry=dict(drawCalls=3), lights=[['HemisphereLight'], ['DirectionalLight']], picture=picture(255))
        reason = 'No WebGPU adapter is available.'
        self.browser = SimpleNamespace(
            console=[('warning', 'slow', ''), ('error', '404', 'http://127.0.0.1:1/favicon.ico')], stuck=False,
            unknown_refused=True, message='Unknown renderer backend.', results={
                'webgl2': dict(shared, requestedBackend='webgl2', fallbackReason=None, status='WebGL 2', capabilities=dict(webgpu=None)),
                'auto': dict(shared, requestedBackend='auto', fallbackReason=reason, status=f'WebGL 2 ({reason})', capabilities=dict(webgpu={}))})
        self.browser.new_page = lambda **options: FakePage(self.browser)

    def check(self):
        return verify_backends(self.browser, 'http://127.0.0.1:1/', 'walk')

    def test_consistent_viewer_passes_without_keeping_pictures(self):
        report = self.check()
        self.assertEqual(report['auto']['backend'], 'webgl2')
        self.assertNotIn('picture', json.dumps(report))
        # On a machine with WebGPU the two pictures come from different renderers, so only the scene must agree.
        self.browser.results['auto'].update(backend='webgpu', fallbackReason=None, picture=self.picture(200))
        self.assertEqual(self.check()['auto']['backend'], 'webgpu')

    def test_each_fault_is_refused(self):
        faults = {
            'console error': lambda b: b.console.append(('error', 'broken', 'http://127.0.0.1:1/viewer.js')),
            'never ready': lambda b: setattr(b, 'stuck', True),
            'unknown accepted': lambda b: setattr(b, 'unknown_refused', False),
            'unknown repeated': lambda b: setattr(b, 'message', 'No unknown-renderer here.'),
            'ignored request': lambda b: b.results['webgl2'].update(backend='webgpu'),
            'needless probe': lambda b: b.results['webgl2']['capabilities'].update(webgpu={}),
            'no reason': lambda b: b.results['auto'].update(fallbackReason=None),
            'hidden reason': lambda b: b.results['auto'].update(status='WebGL 2'),
            'other picture': lambda b: b.results['auto'].update(picture=self.picture(254)),
            'other lighting': lambda b: b.results['auto'].update(lights=[['HemisphereLight'], ['PointLight']]),
            'no lighting': lambda b: [result.update(lights=[]) for result in b.results.values()],
            'nothing drawn': lambda b: b.results['auto']['telemetry'].update(drawCalls=0),
            'empty picture': lambda b: [result.update(picture=self.picture(0)) for result in b.results.values()],
            'other request': lambda b: b.results['auto'].update(requestedBackend='webgl2')}
        for name, spoil in faults.items():
            with self.subTest(fault=name):
                self.setUp()
                spoil(self.browser)
                with self.assertRaises(RigError) as caught:
                    self.check()
                self.assertEqual(caught.exception.report['code'], 'RIG_BROWSER_BACKEND')


class ViewerSourceTests(unittest.TestCase):
    def test_vendored_files_match_their_inventory(self):
        vendor = VIEWER / 'vendor'
        listed = {item['path']: item['sha256'] for item in json.loads((vendor / 'manifest.json').read_bytes())['files']}
        actual = {path.relative_to(vendor).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in vendor.rglob('*') if path.is_file() and path.name != 'manifest.json'}
        self.assertEqual(listed, actual)
        # Both builds must share one core, or scene objects made with one are foreign to the other.
        for name in ('three.module.min.js', 'three.webgpu.min.js'):
            source = (vendor / 'build' / name).read_text(encoding='utf-8')
            self.assertEqual(set(re.findall(r'from\s*"([^"]+)"', source)), {'./three.core.min.js'}, name)

    def test_viewer_and_python_agree_and_stay_offline(self):
        source = (VIEWER / 'renderer-backend.js').read_text(encoding='utf-8')
        self.assertIn('BACKENDS=[' + ','.join(f"'{name}'" for name in BACKENDS) + ']', source)
        self.assertIn(f"DEFAULT_BACKEND='{DEFAULT_BACKEND}'", source)
        self.assertNotRegex(source, r'https?://')
        choices = next(action for action in parser()._subparsers._group_actions[0].choices['review-ui']._actions
                       if action.dest == 'backend')
        self.assertEqual((tuple(choices.choices), choices.default), (BACKENDS, DEFAULT_BACKEND))

    @unittest.skipUnless(shutil.which('node'), 'Node.js is needed to run the viewer code without a browser.')
    def test_renderer_choice_and_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            copy = Path(temporary) / 'viewer'
            shutil.copytree(VIEWER, copy)
            (copy / 'package.json').write_text('{"type": "module"}')
            run = subprocess.run(['node', str(ROOT / 'tests/studio_ui_backend_viewer.mjs'), str(copy)],
                                 capture_output=True, text=True, encoding='utf-8', timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr[-4000:])
        self.assertEqual(json.loads(run.stdout)['tests'], 10)


if __name__ == '__main__':
    unittest.main()
