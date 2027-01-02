"""Trace a currently approved character decomposition to layered SVG."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from PIL import Image

from character_decomposition import _image, load_decomposition
from vector_svg import parse_svg
from vector_svg_trace import trace_svg

# Match the package's aggregate mask allocation ceiling. The tracer applies its
# tighter contour-work and total-pixel limits as a second admission check.
MAX_MASK_PIXELS = 64_000_000


def _approved(manifest):
    if manifest.get('review', {}).get('status') != 'approved':
        raise ValueError('decomposition review is not approved')
    components = manifest.get('components', [])
    if not components or any(c.get('review', {}).get('status') != 'approved' for c in components):
        raise ValueError('every decomposition component must be approved')


def trace_decomposition(run_dir, destination, *, epsilon_px=0.0):
    """Write one new SVG, using full-canvas source-alpha masks in draw order."""
    root = Path(run_dir).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()
    # load_decomposition performs the package schema, hashes, review signature,
    # and faithful reconstruction validation before any output is staged.
    manifest = load_decomposition(root, verify=True)
    _approved(manifest)
    width, height = manifest['canvas']['width'], manifest['canvas']['height']
    components = sorted(manifest['components'], key=lambda c: (c['z_index'], c['id']))
    if len(components) * width * height > MAX_MASK_PIXELS:
        raise ValueError('decomposition aggregate mask memory limit exceeded')
    layers = []
    for component in components:
        # Component assets are cropped to their validated source-space bbox.
        # Reinsert each checked crop's alpha at that offset before tracing.
        asset = _image(root, component['asset']).convert('RGBA')
        x0, y0, x1, y1 = component['bbox']
        if asset.size != (x1 - x0, y1 - y0):
            raise ValueError('decomposition component crop does not match its source bounds')
        alpha = Image.new('L', (width, height))
        alpha.paste(asset.getchannel('A'), (x0, y0))
        layers.append((component['id'], alpha))
    payload = trace_svg(layers, epsilon_px=epsilon_px)
    # Hardened parser is the publication gate; no file is created before it passes.
    parse_svg(payload)
    if destination.exists() or not destination.parent.is_dir():
        raise ValueError('SVG destination must be a new file in an existing directory')
    try:
        with destination.open('xb') as stream:
            stream.write(payload)
    except FileExistsError:
        raise ValueError('SVG destination must be a new file') from None
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--epsilon-px', type=float, default=0.0)
    args = parser.parse_args(argv)
    try:
        output = trace_decomposition(args.run_dir, args.output, epsilon_px=args.epsilon_px)
        print(f'Traced approved decomposition to {output.name}')
        return 0
    except (OSError, ValueError) as exc:
        print(f'vector-trace-decomposition: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
