"""Tests for deterministic, self-contained review HTML bundles."""
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import unittest

from rig_test_helpers import fixture
from rig_viewer import create_review_ui


class StudioOfflineBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rig = fixture(self.root / 'rig')
        self.viewer = self.root / 'viewer'
        create_review_ui(self.rig, self.viewer)

    def bundle(self, destination):
        from studio_offline_bundle import bundle_review_ui
        return bundle_review_ui(self.viewer, destination)

    def test_repeated_bundles_are_byte_identical_and_keep_review_state(self):
        first, second = self.root / 'first.html', self.root / 'second.html'
        self.bundle(first)
        self.bundle(second)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        with self.assertRaises(FileExistsError):
            self.bundle(first)
        review = json.loads((self.viewer / 'review.json').read_text())
        html = first.read_text()
        self.assertIn(review['rig']['review']['status'], html)
        self.assertIn('hatchReady', html)
        self.assertNotIn('src="http', html)

    def test_hostile_review_text_cannot_end_an_embedded_script(self):
        review_path = self.viewer / 'review.json'
        review = json.loads(review_path.read_text())
        review['display_label'] = '</script><script>window.pwned=true</script>\u2028\u2029'
        review_path.write_text(json.dumps(review))
        output = self.root / 'hostile.html'
        self.bundle(output)
        text = output.read_text()
        self.assertNotIn('</script><script>window.pwned=true', text)
        self.assertIn('window.pwned', text)  # JSON string is present, encoded for script context.

    def test_missing_viewer_inputs_are_rejected(self):
        (self.viewer / 'character.glb').unlink()
        with self.assertRaises((ValueError, FileNotFoundError, OSError)):
            self.bundle(self.root / 'missing.html')

    def test_modified_viewer_html_is_rejected(self):
        index_path = self.viewer / 'index.html'
        trusted = index_path.read_bytes()
        for modified in (trusted.replace(b'</body>', b'<script>window.pwned=true</script></body>'),
                         b'<html><body>missing closing body'):
            with self.subTest(modified=modified[:40]):
                index_path.write_bytes(modified)
                with self.assertRaisesRegex(ValueError, 'Viewer HTML does not match the trusted checkout\\.'):
                    self.bundle(self.root / 'untrusted.html')
        index_path.write_bytes(trusted)

    def test_excessive_payload_is_rejected_before_publication(self):
        # One over the documented limit, without allocating an oversized fixture.
        from studio_offline_bundle import MAX_GLB_BYTES
        (self.viewer / 'character.glb').write_bytes(b'glTF' + b'\0' * MAX_GLB_BYTES)
        destination = self.root / 'too-large.html'
        with self.assertRaises((ValueError, OSError)):
            self.bundle(destination)
        self.assertFalse(destination.exists())

    def test_generated_rig_glb_is_embedded_in_single_html(self):
        output = self.root / 'generated.html'
        self.bundle(output)
        content = output.read_text()
        import base64
        encoded = base64.b64encode((self.viewer / 'character.glb').read_bytes()).decode('ascii')
        self.assertIn(encoded, content)
        self.assertFalse(any(path.is_file() for path in output.parent.iterdir()
                             if path != output and path.name.startswith('generated')))

    def test_minified_three_import_is_embedded_and_rewritten(self):
        output = self.root / 'modules.html'
        self.bundle(output)
        content = output.read_text()
        self.assertIn('vendor/build/three.core.min.js', content)
        self.assertNotIn('from"./three.core.min.js"', content)

    @unittest.skipUnless(shutil.which('node'), 'Node is needed to run the generated loader')
    def test_loader_replaces_quoted_dependencies_with_valid_urls(self):
        output = self.root / 'loader.html'
        self.bundle(output)
        html = output.read_text(encoding='utf-8')
        start = html.index('const hatchModules=')
        end = html.index('\nimport(hatchUrls[', start)
        loader = html[start:end]
        modules = json.loads(loader.split('const hatchModules=', 1)[1].split(';const hatchUrls=', 1)[0])
        dependency = re.compile(r'(["\'])__HATCH_DEP_(\d+)__\1')
        quotes = set()
        for module in modules:
            self.assertNotRegex(module['source'], r'\b(?:from\s*|import\s*)["\'](?:\./|\.\./)')
            quotes.update(match.group(1) for match in dependency.finditer(module['source']))
        self.assertEqual(quotes, {'"', "'"})

        harness = ('const captured=[];'
                   'class Blob {constructor(parts) {this.source=parts[0]}};'
                   'const URL={createObjectURL: blob => {'
                   'captured.push(blob.source); return "blob:test-"+(captured.length-1)}};\n'
                   + loader + '\nprocess.stdout.write(JSON.stringify(captured));')
        result = subprocess.run(['node', '-'], input=harness, text=True,
                                capture_output=True, check=True)
        actual = json.loads(result.stdout)
        self.assertEqual(len(actual), len(modules))
        for index, (module, source) in enumerate(zip(modules, actual)):
            # Examples in comments can mention a module that is not ready yet.
            expected = dependency.sub(
                lambda m: json.dumps('blob:test-' + m.group(2)) if int(m.group(2)) < index else 'undefined',
                module['source'])
            self.assertEqual(source, expected, module['name'])
            self.assertNotIn('__HATCH_DEP_', source)

    def test_mismatched_review_and_external_gltf_resources_are_rejected(self):
        review_path = self.viewer / 'review.json'
        original_review = review_path.read_bytes()
        review = json.loads(original_review)
        review['rig_sha256'] = '0' * 64
        review_path.write_text(json.dumps(review))
        with self.assertRaises(ValueError):
            self.bundle(self.root / 'mismatched.html')
        review_path.write_bytes(original_review)

        glb_path = self.viewer / 'character.glb'
        original_glb = glb_path.read_bytes()
        _, _, _, chunk_length = struct.unpack_from('<4sIII', original_glb)
        document = json.loads(original_glb[20:20 + chunk_length])
        document['images'] = [{'uri': 'https://example.invalid/texture.png'}]
        chunk = json.dumps(document, separators=(',', ':')).encode('utf-8')
        chunk += b' ' * (-len(chunk) % 4)
        remainder = original_glb[20 + chunk_length:]
        total_length = 12 + 8 + len(chunk) + len(remainder)
        glb_path.write_bytes(struct.pack('<4sII', b'glTF', 2, total_length)
                             + struct.pack('<II', len(chunk), 0x4E4F534A) + chunk + remainder)
        with self.assertRaises(ValueError):
            self.bundle(self.root / 'external.html')

    def test_file_url_opens_without_network_and_samples_a_bone_when_chromium_is_available(self):
        try:
            from playwright.sync_api import sync_playwright
        except Exception as error:
            self.skipTest(f'Playwright unavailable: {error}')
        output = self.root / 'browser.html'
        self.bundle(output)
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True, args=['--no-sandbox', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
                page = browser.new_page()
                failures = []
                page.route('**/*', lambda route: route.continue_() if route.request.url.startswith('file:') else route.abort())
                page.on('request', lambda request: failures.append(request.url) if not request.url.startswith('file:') else None)
                page.on('pageerror', lambda error: failures.append(str(error)))
                page.goto(output.as_uri(), wait_until='load')
                page.wait_for_function('window.hatchReady === true', timeout=30000)
                self.assertEqual(failures, [])
                self.assertGreater(page.locator('#bone option').count(), 0)
                page.select_option('#bone', label=page.locator('#bone option').nth(0).inner_text())
                sample = page.evaluate("() => { let point = null; window.hatchReview.scene.traverse(o => { if (o.isBone && !point) { o.updateWorldMatrix(true, false); point = o.position.toArray(); } }); return point; }")
                self.assertIsNotNone(sample)
                self.assertEqual(len(sample), 3)
                self.assertTrue(all(isinstance(value, (int, float)) for value in sample))
                browser.close()
        except Exception as error:
            message = str(error).lower()
            if "executable doesn't exist" in message or 'browsertype.launch' in message:
                self.skipTest(f'local Chromium unavailable: {error}')
            raise
