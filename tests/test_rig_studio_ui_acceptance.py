"""Real Chromium acceptance for the shipped rig inspection display modes."""
import http.server
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_test_helpers import fixture
from rig_viewer import create_review_ui
from visual_regression import compare_images


class RigStudioDisplayAcceptance(unittest.TestCase):
    def test_inspection_modes_render_and_restore_in_chromium(self):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest('Playwright is unavailable')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rig = fixture(root)
            bundle = root / 'review-ui'
            create_review_ui(rig, bundle)
            requests, errors = [], []

            class Handler(http.server.SimpleHTTPRequestHandler):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, directory=str(bundle), **kwargs)

                def log_message(self, *_args):
                    pass

            server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(thread.join, 2)
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            with sync_playwright() as playwright:
                try:
                    browser = playwright.chromium.launch(headless=True)
                except Exception as exc:
                    self.skipTest(f'Chromium is unavailable: {exc}')
                page = browser.new_page(viewport={'width': 1280, 'height': 900}, device_scale_factor=1)
                page.on('request', lambda req: requests.append(req.url))
                page.on('pageerror', lambda exc: errors.append(str(exc)))
                page.goto(f'http://127.0.0.1:{server.server_port}/', wait_until='networkidle')
                page.wait_for_function('window.hatchReady === true', timeout=30000)
                canvas = page.locator('#viewport canvas')
                canvas.wait_for(state='visible')

                def capture(name):
                    path = root / f'{name}.png'
                    canvas.screenshot(path=str(path))
                    return path

                def meaningful_change(result):
                    return result['percent_pixels_over_threshold'] > 0.5

                shaded = capture('shaded')
                fixed_state = page.evaluate('''() => ({clip: document.querySelector('#clip').value,
                    time: window.hatchReview.time,
                    viewport: [document.querySelector('#viewport').clientWidth,
                               document.querySelector('#viewport').clientHeight]})''')
                unchanged = compare_images(shaded, capture('negative-control'))
                self.assertFalse(meaningful_change(unchanged),
                                 f'negative control unexpectedly passed: {unchanged}')
                for name in ('wireframe', 'skeleton', 'weights'):
                    page.locator('#wireframe').uncheck()
                    page.locator('#skeleton').uncheck()
                    page.locator('#weights').uncheck()
                    page.locator(f'#{name}').check()
                    page.wait_for_timeout(250)
                    result = compare_images(shaded, capture(name))
                    self.assertTrue(meaningful_change(result),
                                    f'{name} did not change a meaningful foreground area: {result}')
                    self.assertEqual(page.evaluate('''() => ({clip: document.querySelector('#clip').value,
                        time: window.hatchReview.time,
                        viewport: [document.querySelector('#viewport').clientWidth,
                                   document.querySelector('#viewport').clientHeight]})'''),
                        fixed_state, f'{name} changed the held clip, pose time, or camera')
                page.locator('#wireframe').uncheck()
                page.locator('#skeleton').uncheck()
                page.locator('#weights').uncheck()
                page.wait_for_timeout(250)
                restored = compare_images(shaded, capture('restored'))
                self.assertEqual(restored['mae'], 0, f'clearing display controls did not restore shaded view: {restored}')
                self.assertEqual(errors, [], f'uncaught JavaScript errors: {errors}')
                self.assertTrue(requests)
                self.assertTrue(all(url.startswith(f'http://127.0.0.1:{server.server_port}/') for url in requests),
                                f'non-loopback request observed: {requests}')


if __name__ == '__main__':
    unittest.main()
