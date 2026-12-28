"""Offline vector review generation and pixel sampling."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from vector_rig2d_preview import generate_review
from vector_nineslice import stretch
from vector_multidpi_bake import bake_multidpi
from test_vector_multidpi_bake import fixture


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.manifest = {'version': 1, 'rig_id': 'test', 'sheets': {}}
        for scale in (1, 2, 4):
            name = f'sheet@{scale}x.png'
            Image.new('RGBA', (5*scale, 4*scale), (20*scale, 30, 40, 255)).save(self.path / name)
            self.manifest['sheets'][str(scale)] = {'file': name, 'cell': {'x': 0, 'y': 0, 'width': 5*scale, 'height': 4*scale}}
        self.frame = self.path / 'frame.png'
        image = Image.new('RGBA', (5, 4))
        image.putdata([(x*31, y*53, x+y, 255) for y in range(4) for x in range(5)])
        image.save(self.frame)
        self.write_manifest()

    def write_manifest(self):
        (self.path / 'multidpi-manifest.json').write_text(json.dumps(self.manifest), encoding='utf8')

    def generate(self):
        return generate_review(self.path / 'multidpi-manifest.json', self.frame, (1, 1, 1, 1))

    def test_deterministic_standalone(self):
        a = self.generate()
        self.assertEqual(a, self.generate())
        self.assertIn(b'data:image/png;base64,', a)
        self.assertNotIn(b'<script src=', a)
        self.assertNotIn(b'http://', a)
        self.assertNotIn(b'https://', a)
        self.assertIn(b'<canvas', a)

    def test_accepts_baker_output(self):
        destination = self.path / 'baked'
        destination.mkdir()
        bake_multidpi(fixture(), [4, 1, 2], destination)
        html = generate_review(destination / 'multidpi-manifest.json', self.frame, (1, 1, 1, 1))
        self.assertIn(b'"size":[24,24]', html)

    def test_rejects_mismatched_sheets_and_paths(self):
        for mutate in ('dimensions', 'cell', 'path', 'missing'):
            with self.subTest(mutate=mutate):
                original = json.loads(json.dumps(self.manifest))
                if mutate == 'dimensions':
                    Image.new('RGBA', (9, 8)).save(self.path / 'sheet@2x.png')
                elif mutate == 'cell':
                    self.manifest['sheets']['2']['cell']['x'] = 1
                elif mutate == 'path':
                    self.manifest['sheets']['1']['file'] = '../frame.png'
                else:
                    del self.manifest['sheets']['4']
                self.write_manifest()
                with self.assertRaises(ValueError):
                    self.generate()
                self.manifest = original
                Image.new('RGBA', (10, 8)).save(self.path / 'sheet@2x.png')

    def test_margins(self):
        for margins in ((3, 1, 2, 1), (-1, 1, 1, 1), (1.5, 1, 1, 1)):
            with self.subTest(margins=margins), self.assertRaises(ValueError):
                generate_review(self.path / 'multidpi-manifest.json', self.frame, margins)

    def test_page_in_browser(self):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.skipTest('Playwright is unavailable')
        browsers = sorted((Path.home() / '.cache' / 'ms-playwright').glob('chromium-*/chrome-linux/chrome'))
        if not browsers:
            self.skipTest('Chromium is unavailable')
        page_path = self.path / 'review_vector2d.html'
        page_path.write_bytes(self.generate())
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=str(browsers[-1]), headless=True)
            page = browser.new_page()
            requests, errors = [], []
            page.on('request', lambda request: requests.append(request.url))
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto(page_path.as_uri())
            page.wait_for_function("document.getElementById('nine').width === 5")
            page.locator('#overview').hover(position={'x': 2, 'y': 2})
            self.assertIn('Logical point:', page.locator('#point').inner_text())
            for scale in (1, 2, 4):
                pixel = page.locator('#loupe' + str(scale)).evaluate("c => Array.from(c.getContext('2d').getImageData(90,90,1,1).data)")
                self.assertEqual(pixel, [20*scale, 30, 40, 255])
            page.locator('#width').fill('3')
            page.locator('#height').fill('3')
            page.locator('#height').press('Tab')
            pixels = page.locator('#nine').evaluate("c => Array.from(c.getContext('2d').getImageData(0,0,c.width,c.height).data)")
            self.assertEqual(pixels, list(stretch(Image.open(self.frame), (1, 1, 1, 1), (3, 3)).tobytes()))
            self.assertFalse([url for url in requests if url.startswith(('http:', 'https:'))])
            self.assertEqual(errors, [])
            browser.close()

    def test_browser_sampling_matches_stretch(self):
        # The Playwright package carries Node even when it is absent from PATH.
        try:
            import playwright
            node = str(Path(playwright.__file__).parent / 'driver' / ('node.exe' if sys.platform == 'win32' else 'node'))
        except ImportError:
            node = shutil.which('node')
        if not node or not Path(node).is_file():
            self.skipTest('Node is unavailable')
        html = self.generate().decode()
        script = html.split('<script>')[1].split('</script>')[0]
        image = Image.open(self.frame).convert('RGBA')
        pixels = list(image.tobytes())
        for size in ((3, 3), (8, 7), (4, 3), (5, 4)):
            js = script + '\nconsole.log(JSON.stringify(Array.from(ninePixels(' + json.dumps(pixels) + ',5,4,[1,1,1,1],' + str(size[0]) + ',' + str(size[1]) + '))));'
            result = subprocess.run([node, '-e', js], check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(result.stdout), list(stretch(image, (1, 1, 1, 1), size).tobytes()))
        js = script + '\nconsole.log(JSON.stringify([logicalPoint(0,0,100,80,5,4),logicalPoint(100,80,100,80,5,4),sheetPoint(4.9,3.9,4,20,16)]));'
        result = subprocess.run([node, '-e', js], check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(result.stdout), [[0, 0], [4.999999, 3.999999], [19, 15]])
