#!/usr/bin/env python3
"""Create a standalone reviewer for vector_multidpi_bake output.

Call generate_review(manifest, frame_png, margins) for UTF-8 HTML bytes, or
run this file with MANIFEST FRAME LEFT TOP RIGHT BOTTOM OUTPUT. The output
must not already exist. Margins are whole source pixels, in that order.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image, ImageCms, UnidentifiedImageError
from rig_errors import open_payload
from vector_nineslice import _png_for_decode, _png_icc_profile, _prepare_png_conversion, _sides

MAX_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 16 * 1024 * 1024
MAX_SIDE = 4096


def _read(path, limit):
    path = Path(path)
    with open_payload(path.parent, path.name) as (stream, _):
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('Input exceeds byte limit.')
    return data


def _png(path, *, raw_rgba=False):
    data = _read(path, MAX_BYTES)
    try:
        data, transparency = _png_for_decode(data)
        with Image.open(io.BytesIO(data), formats=['PNG']) as image:
            width, height = image.size
            if (not 0 < width <= MAX_SIDE or not 0 < height <= MAX_SIDE
                    or width * height > MAX_PIXELS or getattr(image, 'n_frames', 1) != 1):
                raise ValueError('PNG dimensions or frame count exceed limits.')
            profile = _png_icc_profile(data, image.info)
            _prepare_png_conversion(data, image.info, transparency)
            # Untagged pixels are treated as sRGB. Reject other PNG color
            # declarations when no ICC transform is available.
            if not profile and 'srgb' not in image.info:
                gamma = image.info.get('gamma')
                chroma = image.info.get('chromaticity')
                srgb_chroma = (.3127, .329, .64, .33, .3, .6, .15, .06)
                if ((gamma is not None and abs(gamma - .45455) > .01)
                        or (chroma is not None and any(abs(a-b) > .001 for a, b in zip(chroma, srgb_chroma)))):
                    raise ValueError('Unsupported PNG color declaration.')
            rgba = image.convert('RGBA')
            if profile:
                try:
                    rgba = ImageCms.profileToProfile(rgba, profile,
                                                     ImageCms.createProfile('sRGB'), outputMode='RGBA')
                except (ImageCms.PyCMSError, OSError, TypeError, ValueError) as exc:
                    raise ValueError('Invalid or unsupported PNG ICC profile.') from exc
            if raw_rgba:
                # Canvas readback loses RGB precision at low alpha.
                return rgba.size, base64.b64encode(rgba.tobytes()).decode('ascii')
            # Embed only decoded pixels, without metadata or executable content.
            output = io.BytesIO()
            rgba.info.clear()
            rgba.save(output, format='PNG')
            return (width, height), base64.b64encode(output.getvalue()).decode('ascii')
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError('Invalid PNG.') from exc


def generate_review(manifest_path, frame_path, margins):
    """Return deterministic HTML bytes after validating all inputs."""
    manifest_path = Path(manifest_path)
    try:
        manifest = json.loads(_read(manifest_path, 65536))
        sheets = manifest['sheets']
        if manifest['version'] != 1 or not isinstance(sheets, dict):
            raise ValueError('Unsupported manifest.')
        encoded = {}
        total = 0
        base = None
        for scale in (1, 2, 4):
            entry = sheets[str(scale)]
            if entry['file'] != f'sheet@{scale}x.png':
                raise ValueError('Unexpected sheet filename.')
            size, png = _png(manifest_path.parent / entry['file'])
            cell = entry['cell']
            if cell != {'x': 0, 'y': 0, 'width': size[0], 'height': size[1]} or any(type(cell[k]) is not int for k in ('x', 'y', 'width', 'height')):
                raise ValueError('Sheet cell does not match image.')
            if scale == 1:
                base = size
            elif size != (base[0] * scale, base[1] * scale):
                raise ValueError('Sheet dimensions do not match scale.')
            total += size[0] * size[1]
            if total > MAX_PIXELS:
                raise ValueError('Sheets exceed pixel budget.')
            encoded[str(scale)] = png
        frame_size, frame = _png(frame_path, raw_rgba=True)
        margins = _sides(margins, frame_size, 'margins')
        if total + frame_size[0] * frame_size[1] > MAX_PIXELS:
            raise ValueError('Images exceed pixel budget.')
        # Controls are capped to bound canvas memory, while allowing all valid borders.
        if margins[0] + margins[2] + 1 > MAX_SIDE or margins[1] + margins[3] + 1 > MAX_SIDE:
            raise ValueError('Margins exceed preview limits.')
    except (KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError('Invalid multi-DPI manifest.') from exc
    payload = json.dumps({'sheets': encoded, 'frame': frame, 'size': base,
                          'frameSize': frame_size, 'margins': margins}, separators=(',', ':'))
    return (_HTML.replace('__PAYLOAD__', payload)).encode('utf-8')


_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vector 2D review</title><style>
body{font:16px system-ui,sans-serif;margin:2rem;background:#f4f4f4;color:#222} canvas{background:repeating-conic-gradient(#ddd 0 25%,#fff 0 50%) 0 0/16px 16px;image-rendering:pixelated;max-width:100%} .loupes{display:flex;flex-wrap:wrap;gap:1rem} label{display:inline-block;margin:1rem 1rem 1rem 0} #overview{cursor:crosshair} output{font-variant-numeric:tabular-nums}
.nine-scroll{overflow-x:auto} #nine{display:block;max-width:none}
</style></head><body><h1>Vector 2D review</h1>
<p>Move the pointer over the sheet to compare the same logical point at each independently rendered scale.</p>
<canvas id="overview" aria-label="1x sheet"></canvas><p id="point"></p>
<div class="loupes"><div>1x<br><canvas id="loupe1" width="192" height="192"></canvas></div><div>2x<br><canvas id="loupe2" width="192" height="192"></canvas></div><div>4x<br><canvas id="loupe4" width="192" height="192"></canvas></div></div>
<h2>Nine-slice</h2><p>Fixed corners; nearest-neighbor stretched edges and center. Dimensions are in pixels.</p>
<label>Width <input id="width" type="number" step="1"></label><label>Height <input id="height" type="number" step="1"></label>
<div class="nine-scroll"><canvas id="nine" aria-label="Resized nine-slice"></canvas></div>
<script>
function decodeFrame(encoded) {
  const bytes=atob(encoded), pixels=new Uint8Array(bytes.length);
  for(let i=0;i<bytes.length;i++) pixels[i]=bytes.charCodeAt(i);
  return pixels;
}
// Pure pixel mapping matches Pillow's nearest-neighbor center sampling.
function ninePixels(src, sw, sh, m, dw, dh) {
  const [l,t,r,b]=m, out=new Uint8ClampedArray(dw*dh*4);
  function axisMap(source, dest, start, end) {
    const indices=new Uint32Array(dest);
    const step=(source-start-end)/(dest-start-end);
    // Pillow accumulates from half a step within the cropped slice.
    // Multiplying by the index can round to a different pixel at ties.
    let pos=step/2;
    for(let i=0;i<start;i++) indices[i]=i;
    for(let i=start;i<dest-end;i++,pos+=step) indices[i]=start+Math.floor(pos);
    for(let i=dest-end;i<dest;i++) indices[i]=source-(dest-i);
    return indices;
  }
  const xs=axisMap(sw,dw,l,r), ys=axisMap(sh,dh,t,b);
  for(let y=0;y<dh;y++) for(let x=0;x<dw;x++) {
    const from=(ys[y]*sw+xs[x])*4, to=(y*dw+x)*4;
    for(let c=0;c<4;c++) out[to+c]=src[from+c];
  }
  return out;
}
function logicalPoint(x,y,w,h,bw,bh) {
  return [Math.max(0,Math.min(bw-0.000001,x*bw/w)),Math.max(0,Math.min(bh-0.000001,y*bh/h))];
}
function sheetPoint(x,y,s,w,h) { return [Math.min(w-1,Math.floor(x*s)),Math.min(h-1,Math.floor(y*s))]; }
if (typeof document !== 'undefined') {
const data=__PAYLOAD__, images={};
const load = (image, text) => new Promise((ok,fail)=>{image.onload=ok;image.onerror=fail;image.src='data:image/png;base64,'+text;});
Promise.all([1,2,4].map(s=>{images[s]=new Image();return load(images[s],data.sheets[s]);})).then(()=>{
  const [bw,bh]=data.size, overview=document.getElementById('overview');
  overview.width=bw;overview.height=bh;overview.getContext('2d').drawImage(images[1],0,0);
  function show(x,y) {
    document.getElementById('point').textContent='Logical point: '+x.toFixed(2)+', '+y.toFixed(2);
    for(const s of [1,2,4]) {
      const c=document.getElementById('loupe'+s), ctx=c.getContext('2d');
      ctx.clearRect(0,0,c.width,c.height);ctx.imageSmoothingEnabled=false;
      // Each loupe covers the same 12 by 12 logical pixels.
      ctx.drawImage(images[s],c.width/2-x*16,c.height/2-y*16,bw*16,bh*16);
      ctx.strokeStyle='#e22';ctx.beginPath();ctx.moveTo(96,89);ctx.lineTo(96,103);ctx.moveTo(89,96);ctx.lineTo(103,96);ctx.stroke();
    }
  }
  overview.addEventListener('pointermove',e=>{const r=overview.getBoundingClientRect();show(...logicalPoint(e.clientX-r.left,e.clientY-r.top,r.width,r.height,bw,bh));});
  show(bw/2,bh/2);
  const [sw,sh]=data.frameSize, [l,t,r,b]=data.margins;
  const pixels=decodeFrame(data.frame), output=document.getElementById('nine');
  const width=document.getElementById('width'),height=document.getElementById('height');
  width.min=l+r+1;height.min=t+b+1;width.max=4096;height.max=4096;width.value=sw;height.value=sh;
  function update() {
    const w=Math.max(+width.min,Math.min(+width.max,Math.floor(+width.value)||+width.min));
    const h=Math.max(+height.min,Math.min(+height.max,Math.floor(+height.value)||+height.min));
    width.value=w;height.value=h;output.width=w;output.height=h;
    const out=output.getContext('2d'), img=out.createImageData(w,h);
    img.data.set(ninePixels(pixels,sw,sh,data.margins,w,h));out.putImageData(img,0,0);
  }
  width.addEventListener('change',update);height.addEventListener('change',update);update();
}).catch(()=>{document.body.insertAdjacentText('beforeend','Unable to load embedded images.');});
}
</script></body></html>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest')
    parser.add_argument('frame')
    for name in ('left', 'top', 'right', 'bottom'):
        parser.add_argument(name, type=int)
    parser.add_argument('output')
    args = parser.parse_args()
    html = generate_review(args.manifest, args.frame, (args.left, args.top, args.right, args.bottom))
    with open(args.output, 'xb') as output:
        output.write(html)


if __name__ == '__main__':
    main()
