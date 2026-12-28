"""Bake one validated vector puppet rest pose at independently rendered integer scales.

The destination is an existing directory. Each sheet contains one full-view-box
cell. Existing output files are never overwritten. No animation is evaluated.
"""
from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import tempfile

from rig_errors import RigError
from vector_rig2d_contracts import LIMITS, RIG, validate_contract
from vector_svg import (IDENTITY, LIMITS as SVG_LIMITS, Layer, Paint, Shape, Stroke,
                        Subpath, SvgDocument, _multiply, rasterize)

MAX_TOTAL_PIXELS = LIMITS['pixels']


def _fail(message):
    raise RigError('VECTOR_BAKE', message, stage='vector-multidpi-bake')


def _document(rig, width, height):
    bones = {bone['id']: bone for bone in rig['bones']}
    matrices = {}
    for bone in rig['bones']:
        chain, current = [], bone['id']
        while current is not None and current not in matrices:
            chain.append(current)
            current = bones[current]['parent']
        matrix = matrices[current] if current is not None else IDENTITY
        for name in reversed(chain):
            matrix = _multiply(matrix, bones[name]['matrix'])
            if not all(math.isfinite(x) and abs(x) <= 1e12 for x in matrix):
                _fail('The combined bone transform is too large.')
            matrices[name] = matrix

    layers = []
    for path in rig['paths']:
        subpaths = []
        for outline in path['outline']:
            vertices = outline['vertices']
            pairs = list(zip(vertices, vertices[1:]))
            if outline['closed']:
                pairs.append((vertices[-1], vertices[0]))
            segments = []
            for first, second in pairs:
                if first['handle_out'] == first['point'] and second['handle_in'] == second['point']:
                    segments.append((tuple(second['point']),))
                else:
                    segments.append((tuple(first['handle_out']), tuple(second['handle_in']), tuple(second['point'])))
            subpaths.append(Subpath(tuple(vertices[0]['point']), tuple(segments), outline['closed']))
        fill, stroke = path['fill'], path['stroke']
        paint = Paint(tuple(bytes.fromhex(fill['color'][1:])), fill['opacity']) if fill else None
        if stroke and stroke['width_mode'] != 'transform':
            _fail('Only transform stroke widths are supported.')
        line = (Stroke(tuple(bytes.fromhex(stroke['color'][1:])), stroke['opacity'], stroke['width'],
                       stroke['cap'], stroke['join'], stroke['miter_limit']) if stroke else None)
        shape = Shape(path['svg_id'], 'path', matrices[path['bone']], None, 1, tuple(subpaths),
                      paint, fill['rule'] if fill else 'nonzero', line)
        layers.append(Layer(path['id'], path['svg_id'], None, 'path', True, shape))
    return SvgDocument(width, height, tuple(rig['view_box']), (0.5, 0.5, False), 1, tuple(layers), (), '')


def bake_multidpi(rig, scales, destination):
    """Validate and render a rig; return the manifest also written in destination.

    One cell is the entire view box, rounded up to integer 1x dimensions. The
    view box fits centered without distortion. Limits apply to the sum of all
    output pixels before any rasterization or output creation.
    """
    validate_contract(rig)
    if rig['kind'] != RIG:
        _fail('Expected a vector puppet rig.')
    if rig['omitted_features'] or rig.get('extensions'):
        _fail('Rigs with omitted features or extensions cannot be baked.')
    if (not isinstance(scales, (list, tuple)) or not scales or len(scales) > LIMITS['scales']
            or any(type(s) is not int or not 1 <= s <= LIMITS['scale'] for s in scales)
            or len(set(scales)) != len(scales)):
        _fail('Scales must be distinct positive integers within the rig limits.')
    width, height = (math.ceil(x) for x in rig['view_box'][2:])
    sizes = [(width * s, height * s) for s in scales]
    if (any(max(w, h) > min(LIMITS['pixels_per_side'], SVG_LIMITS['pixels_per_side']) or
            w * h > SVG_LIMITS['pixels'] for w, h in sizes)
            or sum(w * h for w, h in sizes) > MAX_TOTAL_PIXELS):
        _fail('Requested sheets exceed the pixel budget.')
    document = _document(rig, width, height)
    destination = Path(destination)
    sheets = {str(s): dict(file=f'sheet@{s}x.png', cell=dict(x=0, y=0, width=w, height=h))
              for s, (w, h) in zip(scales, sizes)}
    manifest = dict(version=1, rig_id=rig['id'], sheets=sheets)
    names = [entry['file'] for entry in sheets.values()] + ['multidpi-manifest.json']
    if not destination.is_dir() or any((destination / name).exists() or (destination / name).is_symlink() for name in names):
        _fail('Destination must exist and output files must not already exist.')
    # Keep staging on the destination filesystem so exclusive hard-link
    # publication is atomic and never replaces an existing directory entry.
    with tempfile.TemporaryDirectory(prefix='.multidpi-', dir=destination) as staging:
        staging = Path(staging)
        for s, (w, h) in zip(scales, sizes):
            image = rasterize(document, width=w, height=h)
            output = io.BytesIO()
            image.save(output, format='PNG')
            (staging / sheets[str(s)]['file']).write_bytes(output.getvalue())
        (staging / names[-1]).write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        for name in names:
            os.link(staging / name, destination / name)
        # Do not unlink published names on failure: another writer may have
        # replaced them, and checking identity before unlinking would race.
    return manifest
