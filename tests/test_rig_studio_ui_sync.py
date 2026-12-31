"""Bundle and browser playback contracts for unified studio review."""
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import sys
import threading
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rig_test_helpers import fixture
from studio_unified_review import create_unified_review

try:
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None
    PlaywrightError = Exception


class UnifiedStudioSyncBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rig = fixture(self.root, animated=True)
        self.profile = self.root / 'profile.json'
        self.profile.write_text(json.dumps({
            'schema_version': 1,
            'id': 'sync-contract',
            'layout': {'columns': 3, 'cell_width': 4, 'cell_height': 3},
            'states': [
                {'id': 'idle', 'frames': 3, 'durations': [80, 230, 410], 'purpose': 'idle timing',
                 'playback': {'mode': 'once'}},
                {'id': 'turn', 'frames': 1, 'durations': [125], 'purpose': 'turn timing',
                 'playback': {'mode': 'hold', 'hold_frame': 0}},
            ],
        }), encoding='utf-8')
        self.atlas = self.root / 'atlas.png'
        Image.new('RGBA', (12, 6), (30, 90, 140, 255)).save(self.atlas)
        self.bundle = self.root / 'bundle'

    def test_bundle_copies_local_sync_ui_and_keeps_same_origin_rig_viewer(self):
        source = ROOT / 'assets' / 'studio-unified-review'
        expected = ('index.html', 'sync.js')
        for name in expected:
            self.assertTrue((source / name).is_file(), f'missing source UI asset: {name}')

        create_unified_review(self.profile, self.atlas, self.rig.root,
                              {'idle': 'bend', 'turn': 'neutral'}, self.bundle)
        for name in expected:
            self.assertEqual((self.bundle / name).read_bytes(), (source / name).read_bytes())
        page = (self.bundle / 'index.html').read_text(encoding='utf-8')
        self.assertIn('sync.js', page)
        self.assertIn('review-ui/index.html', page)
        self.assertIn('<iframe', page.lower())

    def test_bundle_manifest_exposes_recorded_timing_for_playback_mapping(self):
        create_unified_review(self.profile, self.atlas, self.rig.root,
                              {'idle': 'bend', 'turn': 'neutral'}, self.bundle)
        manifest = json.loads((self.bundle / 'review.json').read_text(encoding='utf-8'))
        states = {entry['state']: entry for entry in manifest['states']}
        self.assertEqual(states['idle']['durations_ms'], [80, 230, 410])
        self.assertEqual(states['turn']['durations_ms'], [125])
        self.assertEqual(states['idle']['clip'], 'bend')
        self.assertEqual(states['idle']['mode'], 'once')
        self.assertFalse(states['idle']['loop'])
        self.assertEqual(states['turn']['mode'], 'hold')
        self.assertEqual(states['turn']['hold_frame'], 0)
        self.assertEqual(states['turn']['clip'], 'neutral')
        self.assertEqual(manifest['state_status'], {'idle': 'pending', 'turn': 'pending'})

    def test_viewer_loaded_before_atlas_is_evaluated_without_input(self):
        if sync_playwright is None:
            self.skipTest('Playwright is not installed')
        with sync_playwright() as playwright:
            if not Path(playwright.chromium.executable_path).is_file():
                self.skipTest('Chromium is not installed')
            create_unified_review(self.profile, self.atlas, self.rig.root,
                                  {'idle': 'bend', 'turn': 'neutral'}, self.bundle)
            release_atlas = threading.Event()
            self.addCleanup(release_atlas.set)
            bundle = str(self.bundle)

            class DelayedAtlasHandler(SimpleHTTPRequestHandler):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, directory=bundle, **kwargs)

                def do_GET(self):
                    if self.path == '/atlas.png':
                        release_atlas.wait(timeout=20)
                    super().do_GET()

            server = ThreadingHTTPServer(('127.0.0.1', 0), DelayedAtlasHandler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            try:
                browser = playwright.chromium.launch(args=['--enable-webgl', '--use-gl=angle', '--use-angle=swiftshader'])
            except PlaywrightError as error:
                self.skipTest(f'Chromium runtime dependencies are unavailable: {error.message.splitlines()[0]}')
            self.addCleanup(browser.close)
            page = browser.new_page()
            page.goto(f'http://127.0.0.1:{server.server_port}/index.html', wait_until='domcontentloaded')
            page.wait_for_function("document.querySelector('#rig-frame').contentWindow.hatchReady === true")
            page.evaluate("""() => {
                const child = document.querySelector('#rig-frame').contentWindow;
                window.rigCalls = [];
                for (const method of ['selectClip', 'evaluate']) {
                    const original = child.hatchReview[method];
                    child.hatchReview[method] = (...args) => {
                        window.rigCalls.push([method, ...args]);
                        return original(...args);
                    };
                }
            }""")
            release_atlas.set()
            page.wait_for_function("window.rigCalls.some(call => call[0] === 'evaluate' && call[1] === 0)")
            self.assertIn(['selectClip', 'bend'], page.evaluate('window.rigCalls'))
            self.assertFalse(page.locator('#missing-clip').is_visible())
            self.assertEqual(page.locator('#position').inner_text(), '0 ms')

    def test_localhost_playback_renders_sprite_and_rig_when_chromium_is_available(self):
        if sync_playwright is None:
            self.skipTest('Playwright is not installed')
        with sync_playwright() as playwright:
            if not Path(playwright.chromium.executable_path).is_file():
                self.skipTest('Chromium is not installed')
            create_unified_review(self.profile, self.atlas, self.rig.root,
                                  {'idle': 'bend', 'turn': 'neutral'}, self.bundle)
            handler = partial(SimpleHTTPRequestHandler, directory=str(self.bundle))
            server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            try:
                browser = playwright.chromium.launch(args=['--enable-webgl', '--use-gl=angle', '--use-angle=swiftshader'])
            except PlaywrightError as error:
                self.skipTest(f'Chromium runtime dependencies are unavailable: {error.message.splitlines()[0]}')
            self.addCleanup(browser.close)
            page = browser.new_page()
            errors = []
            page.on('console', lambda message: errors.append(message.text) if message.type == 'error' else None)
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto(f'http://127.0.0.1:{server.server_port}/index.html', wait_until='networkidle')
            page.wait_for_function("document.querySelector('#rig-frame').contentWindow.hatchReady === true")
            page.frame_locator('#rig-frame').locator('#viewport canvas').wait_for(state='visible')
            self.assertGreater(page.locator('#sprite').evaluate('(image) => image.naturalWidth'), 0)
            self.assertEqual(page.locator('#missing-clip').is_visible(), False)
            initial = page.locator('#sprite').evaluate('(image) => image.style.transform')
            page.locator('#play').click()
            page.wait_for_function("(initial) => document.querySelector('#sprite').style.transform !== initial", arg=initial)
            self.assertEqual(errors, [])


if __name__ == '__main__':
    unittest.main()
