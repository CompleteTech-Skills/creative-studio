"""Bake a validated vector puppet rest pose or transform clip at integer scales.

The destination is an existing directory. Without a clip, each sheet contains
one full-view-box cell and retains the rest-only manifest format. With a clip
and explicit frames, every sampled frame pose is independently rasterized at
every scale and packed onto consistently ordered RGBA sheets. Existing output
files are never overwritten.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile

from PIL import Image

from animation3d_time import TICKS_PER_FRAME
from rig_errors import RigError
from vector_clip2d_contracts import frame_ticks
from vector_clip2d_pose import evaluate_pose
from vector_rig2d_bind import _world_matrices
from vector_rig2d_contracts import LIMITS, RIG, validate_contract
from vector_svg import (LIMITS as SVG_LIMITS, Layer, Paint, Shape, Stroke,
                        Subpath, SvgDocument, rasterize)

MAX_TOTAL_PIXELS = LIMITS['pixels']


def _fail(message):
    raise RigError('VECTOR_BAKE', message, stage='vector-multidpi-bake')


def _canonical_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(',', ':'),
                         ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def _source_sha256(digest, fallback):
    if digest is None:
        return _canonical_sha256(fallback)
    if not (isinstance(digest, str) and len(digest) == 64
            and all(ch in '0123456789abcdef' for ch in digest)):
        _fail('Source hash must be a lowercase SHA-256 hex digest.')
    return digest


def _ordered_frames(frames, clip):
    if not isinstance(frames, (list, tuple)) or not frames:
        _fail('Give one or more explicit frames when baking a clip.')
    if len(frames) > LIMITS['frames']:
        _fail('Requested frames exceed the frame limit.')
    max_tick = clip['duration_frames'] * TICKS_PER_FRAME
    seen = set()
    ordered = []
    for frame in frames:
        if type(frame) not in (int, float) or not math.isfinite(frame):
            _fail('Frames must be finite numbers.')
        try:
            tick = frame_ticks(frame)
        except (OverflowError, TypeError, ValueError):
            _fail('Frame must be within the clip duration.')
        if not 0 <= tick <= max_tick:
            _fail('Frame must be within the clip duration.')
        if tick in seen:
            _fail('Frames must resolve to distinct ticks.')
        seen.add(tick)
        normalized = 0.0 if type(frame) is float and frame == 0 else frame
        ordered.append((tick, normalized))
    ordered.sort(key=lambda item: item[0])
    return ordered


def _document(rig, width, height, poses=None):
    matrices = _world_matrices(rig['bones'], {} if poses is None else poses, fail=_fail)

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


def _check_budget(sizes):
    max_side = min(LIMITS['pixels_per_side'], SVG_LIMITS['pixels_per_side'])
    if (any(max(w, h) > max_side or w * h > SVG_LIMITS['pixels'] for w, h in sizes)
            or sum(w * h for w, h in sizes) > MAX_TOTAL_PIXELS):
        _fail('Requested sheets exceed the pixel budget.')


def _save_png(image, target):
    output = io.BytesIO()
    image.save(output, format='PNG')
    target.write_bytes(output.getvalue())


def bake_multidpi(rig, scales, destination, clip=None, frames=None, *, rig_sha256=None, clip_sha256=None):
    """Validate and render a rig; return the manifest also written in destination.

    One cell is the entire view box, rounded up to integer 1x dimensions. The
    view box fits centered without distortion. When clip and frames are given,
    every sampled pose is independently rasterized at every scale and packed
    into a proportional grid in ascending frame-tick order. Limits apply to the
    sum of all output pixels and aggregate work before any rasterization or
    output creation.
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
    if clip is None and frames is not None:
        _fail('Frames require a clip.')
    if clip is not None and frames is None:
        _fail('Give one or more explicit frames when baking a clip.')

    width, height = (math.ceil(x) for x in rig['view_box'][2:])
    if clip is None:
        sizes = [(width * s, height * s) for s in scales]
        _check_budget(sizes)
        document = _document(rig, width, height)
        sheets = {str(s): dict(file=f'sheet@{s}x.png', cell=dict(x=0, y=0, width=w, height=h))
                  for s, (w, h) in zip(scales, sizes)}
        manifest = dict(version=1, rig_id=rig['id'], sheets=sheets)
        documents = None
        cols = rows = 1
    else:
        ordered = _ordered_frames(frames, clip)
        cols = math.ceil(math.sqrt(len(ordered)))
        rows = math.ceil(len(ordered) / cols)
        sizes = [(cols * width * s, rows * height * s) for s in scales]
        _check_budget(sizes)
        documents = []
        for _, frame in ordered:
            poses = evaluate_pose(rig, clip, frame)
            documents.append(_document(rig, width, height, poses=poses))
        sheets = {}
        for s, (sw, sh) in zip(scales, sizes):
            cw, ch = width * s, height * s
            entries = [dict(index=i, frame=f, tick=t,
                            cell=dict(x=(i % cols) * cw, y=(i // cols) * ch, width=cw, height=ch))
                       for i, (t, f) in enumerate(ordered)]
            sheets[str(s)] = dict(file=f'sheet@{s}x.png', width=sw, height=sh, frames=entries)
        manifest = dict(version=1, rig_id=rig['id'], clip_id=clip['id'], fps=dict(clip['fps']),
                        sources=dict(rig=dict(sha256=_source_sha256(rig_sha256, rig)),
                                     clip=dict(sha256=_source_sha256(clip_sha256, clip))),
                        grid=dict(columns=cols, rows=rows),
                        frame_size=dict(width=width, height=height),
                        sheets=sheets)

    destination = Path(destination)
    names = [entry['file'] for entry in sheets.values()] + ['multidpi-manifest.json']
    if not destination.is_dir() or any((destination / name).exists() or (destination / name).is_symlink() for name in names):
        _fail('Destination must exist and output files must not already exist.')
    # Keep staging on the destination filesystem so exclusive hard-link
    # publication is atomic and never replaces an existing directory entry.
    with tempfile.TemporaryDirectory(prefix='.multidpi-', dir=destination) as staging:
        staging = Path(staging)
        for s, (w, h) in zip(scales, sizes):
            if documents is None:
                image = rasterize(document, width=w, height=h)
            else:
                cw, ch = width * s, height * s
                image = Image.new('RGBA', (w, h), (0, 0, 0, 0))
                for i, doc in enumerate(documents):
                    cell_image = rasterize(doc, width=cw, height=ch)
                    image.paste(cell_image, ((i % cols) * cw, (i // cols) * ch))
            _save_png(image, staging / sheets[str(s)]['file'])
        (staging / names[-1]).write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        for name in names:
            os.link(staging / name, destination / name)
        # Do not unlink published names on failure: another writer may have
        # replaced them, and checking identity before unlinking would race.
    return manifest
