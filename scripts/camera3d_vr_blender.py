"""Generate a standalone perspective viewer for a 2:1 PNG or JPEG panorama.

Usage: python scripts/camera3d_vr_blender.py panorama.png review_pano360.html
The input is limited to 16 MiB, 8192 pixels per side and 16,777,216 pixels.
Images with nonidentity EXIF orientation are rejected.
The viewer uses the camera3d_pano Y-up, -Z-forward coordinate convention.
"""
import argparse
import base64
import io
from pathlib import Path

from PIL import Image, UnidentifiedImageError

_MAX_BYTES = 16 * 1024 * 1024
_MAX_SIDE = 8192
_MAX_PIXELS = 16_777_216

# The viewer uses a bounded software raster so it also works without WebGL.
_HTML = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Panorama review</title><style>
body{margin:0;background:#151515;color:#fff;font:16px sans-serif}main{max-width:1200px;margin:auto;padding:1rem}
canvas{display:block;width:100%;height:auto;touch-action:none;cursor:grab;background:#000}
canvas:active{cursor:grabbing}label{display:block;margin:.8rem 0}input{vertical-align:middle}
</style></head><body><main><h1>Panorama review</h1><p>Drag to look around. Adjust the field of view below.</p>
<canvas id="view" width="960" height="540" aria-label="Panorama perspective view"></canvas>
<label>Field of view <input id="fov" type="range" min="30" max="120" value="75"> <output id="degrees">75°</output></label>
<p id="status" role="status">Loading panorama…</p></main>
<script>
'use strict';
const TAU = 2 * Math.PI;
function wrapYaw(a) { return ((a + Math.PI) % TAU + TAU) % TAU - Math.PI; }
function clampPitch(a) { return Math.max(-Math.PI / 2, Math.min(Math.PI / 2, a)); }
// x and y are normalized viewport coordinates, y points up. FOV is vertical.
function project(x, y, aspect, yaw, pitch, fov) {
  const scale = Math.tan(fov / 2);
  const dx = x * aspect * scale, dy = y * scale;
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const vertical = dy * cp + sp;
  const forward = cp - dy * sp;
  const worldX = dx * cy + forward * sy;
  const worldZ = dx * sy - forward * cy;
  const longitude = Math.atan2(worldX, -worldZ);
  const latitude = Math.atan2(vertical, Math.hypot(worldX, worldZ));
  return [(longitude / TAU + .5 + 1) % 1, .5 - latitude / Math.PI];
}
if (typeof document !== 'undefined') {
  const canvas = document.getElementById('view'), context = canvas.getContext('2d');
  const fov = document.getElementById('fov'), degrees = document.getElementById('degrees');
  const status = document.getElementById('status');
  let yaw = 0, pitch = 0, pixels, imageWidth, imageHeight, pending = false;
  const image = new Image();
  function render() {
    pending = false;
    if (!pixels) return;
    const w = canvas.width, h = canvas.height, frame = context.createImageData(w, h);
    const angle = Number(fov.value) * Math.PI / 180;
    for (let row = 0; row < h; row++) {
      for (let col = 0; col < w; col++) {
        const uv = project(2 * (col + .5) / w - 1, 1 - 2 * (row + .5) / h, w / h, yaw, pitch, angle);
        const sx = Math.floor(uv[0] * imageWidth) % imageWidth;
        const sy = Math.max(0, Math.min(imageHeight - 1, Math.floor(uv[1] * imageHeight)));
        const src = (sy * imageWidth + sx) * 4, dst = (row * w + col) * 4;
        frame.data[dst] = pixels[src]; frame.data[dst + 1] = pixels[src + 1];
        frame.data[dst + 2] = pixels[src + 2]; frame.data[dst + 3] = pixels[src + 3];
      }
    }
    context.putImageData(frame, 0, 0);
  }
  function schedule() { if (!pending) { pending = true; requestAnimationFrame(render); } }
  image.onload = () => {
    imageWidth = image.naturalWidth; imageHeight = image.naturalHeight;
    const source = document.createElement('canvas'); source.width = imageWidth; source.height = imageHeight;
    const sourceContext = source.getContext('2d'); sourceContext.drawImage(image, 0, 0);
    pixels = sourceContext.getImageData(0, 0, imageWidth, imageHeight).data;
    status.textContent = 'Drag the image to look around.'; schedule();
  };
  image.onerror = () => { status.textContent = 'The panorama could not be loaded.'; };
  image.src = 'data:IMAGE_TYPE;base64,IMAGE_DATA';
  let drag = null;
  canvas.addEventListener('pointerdown', event => {
    drag = [event.clientX, event.clientY]; canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', event => {
    if (!drag) return;
    const sensitivity = Number(fov.value) * Math.PI / 180 / canvas.getBoundingClientRect().height;
    yaw = wrapYaw(yaw - (event.clientX - drag[0]) * sensitivity);
    pitch = clampPitch(pitch + (event.clientY - drag[1]) * sensitivity);
    drag = [event.clientX, event.clientY]; schedule();
  });
  canvas.addEventListener('pointerup', () => { drag = null; });
  canvas.addEventListener('pointercancel', () => { drag = null; });
  fov.addEventListener('input', () => { degrees.textContent = fov.value + '°'; schedule(); });
}
</script></body></html>
'''


def generate_viewer(image_bytes):
    """Validate a bounded encoded image and return deterministic UTF-8 HTML bytes."""
    if not isinstance(image_bytes, bytes) or not 0 < len(image_bytes) <= _MAX_BYTES:
        raise ValueError('image must be bytes within the 16 MiB limit')
    try:
        with Image.open(io.BytesIO(image_bytes), formats=('PNG', 'JPEG')) as image:
            width, height = image.size
            if (width < 1 or height < 1 or width > _MAX_SIDE or height > _MAX_SIDE
                    or width * height > _MAX_PIXELS or width != 2 * height
                    or getattr(image, 'n_frames', 1) != 1):
                raise ValueError('panorama must be a bounded, single-frame 2:1 image')
            image_type = {'PNG': 'image/png', 'JPEG': 'image/jpeg'}[image.format]
            image.verify()
        with Image.open(io.BytesIO(image_bytes), formats=('PNG', 'JPEG')) as image:
            image.load()
            if image.getexif().get(274, 1) != 1:
                raise ValueError('panorama EXIF orientation must be identity')
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError('invalid panorama image') from exc
    encoded = base64.b64encode(image_bytes).decode('ascii')
    return _HTML.replace('IMAGE_TYPE', image_type).replace('IMAGE_DATA', encoded).encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('output', type=Path, nargs='?', default=Path('review_pano360.html'))
    args = parser.parse_args()
    try:
        if args.output.samefile(args.image):
            parser.error('output must not identify the input image')
    except FileNotFoundError:
        pass  # A new output has no file identity yet.
    with args.image.open('rb') as source:
        data = source.read(_MAX_BYTES + 1)
    args.output.write_bytes(generate_viewer(data))


if __name__ == '__main__':
    main()
