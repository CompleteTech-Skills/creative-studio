"""Offline panorama viewer generation and projection tests."""
import base64
import io
import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from camera3d_vr_blender import generate_viewer


def png(width=32, height=16):
    image = Image.new('RGB', (width, height))
    # Longitude bands labeled by distinct red values, including the seam.
    for x in range(width):
        for y in range(height):
            image.putpixel((x, y), (x, y, 0))
    output = io.BytesIO()
    image.save(output, format='PNG')
    return output.getvalue()


class ViewerTest(unittest.TestCase):
    def test_deterministic_offline_document(self):
        source = png()
        html = generate_viewer(source)
        self.assertEqual(html, generate_viewer(source))
        self.assertIn(base64.b64encode(source), html)
        self.assertNotRegex(html.decode(), r'(?i)https?://|<script[^>]+src=|<link\b|\bfetch\s*\(|XMLHttpRequest|WebSocket')
        self.assertIn(b'<canvas', html)
        jpeg = io.BytesIO()
        Image.new('RGB', (32, 16)).save(jpeg, format='JPEG')
        self.assertIn(base64.b64encode(jpeg.getvalue()), generate_viewer(jpeg.getvalue()))

    def test_invalid_and_bounded_images(self):
        source = png()
        for bad in (b'', b'not an image', source[:-12], png(31, 16),
                    b'x' * (16 * 1024 * 1024 + 1), png(8194, 1)):
            with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                generate_viewer(bad)
        # A valid header with excessive 2:1 dimensions must be rejected before decoding.
        oversized = Image.new('RGB', (8192, 4096))
        output = io.BytesIO()
        oversized.save(output, format='PNG')
        with self.assertRaises(ValueError):
            generate_viewer(output.getvalue())

    def test_javascript_projection_on_labeled_panorama(self):
        node = shutil.which('node')
        if not node:
            try:
                import playwright
                node = str(Path(playwright.__file__).parent / 'driver' / ('node.exe' if sys.platform == 'win32' else 'node'))
            except ImportError:
                self.skipTest('local JavaScript runtime unavailable')
        html = generate_viewer(png()).decode()
        script = re.search(r'<script>(.*?)</script>', html, re.S).group(1)
        # Execute the actual embedded math and sample the synthetic panorama's labels.
        pixels = list(Image.open(io.BytesIO(png())).convert('RGB').get_flattened_data())
        harness = 'const labels = ' + json.dumps(pixels) + r'''
const assert = require('assert');
const near = (a,b) => assert.ok(Math.abs(a-b)<1e-9, `${a} != ${b}`);
function label(yaw, pitch=0) {
  const uv = project(0,0,1, yaw,pitch,Math.PI/2);
  const x = Math.floor(((uv[0] % 1 + 1) % 1)*32), y = Math.floor(uv[1]*16);
  return labels[y*32+x].slice(0,2);
}
assert.deepStrictEqual(label(0), [16,8]);
assert.deepStrictEqual(label(Math.PI/2), [24,8]);
assert.deepStrictEqual(label(-Math.PI/2), [8,8]);
assert.deepStrictEqual(label(Math.PI), [0,8]);
assert.deepStrictEqual(label(-Math.PI), [0,8]);
assert.deepStrictEqual(label(2*Math.PI), [16,8]);
near(project(0,0,1,0,Math.PI/4,Math.PI/2)[1], .25);
near(project(1,0,1,0,0,Math.PI/2)[0], .625);
near(project(1,0,1,0,0,Math.PI/3)[0], 7/12);
near(wrapYaw(7*Math.PI), -Math.PI);
near(clampPitch(10), Math.PI/2);
near(clampPitch(-10), -Math.PI/2);
'''
        result = subprocess.run([node, '-e', script + '\n' + harness], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
