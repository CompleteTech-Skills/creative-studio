"""Bounded timed PNG previews for an exact stored native rig clip."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rig_animation import evaluate_animation
from rig_errors import RigError, require
from rig_import import load_character_model
from rig_load_limits import effective_limits
from rig_render import render_rig_preview
from rig_models import RigAsset
from rig_skinning import evaluate_deformation

_MAX_SAMPLES = 32
_MAX_PIXELS = 16_777_216
_MAX_DEFORMATION_WORK = 2_000_000


def create_motion_preview(library, reference, *, clip, times, destination,
                          width=256, height=256, camera='three-quarter', limits=None):
    """Render one named stored animation into a contact sheet and hash its evidence.

    The library is read through its exact immutable reference. No library state
    or review metadata is changed by producing this derived PNG.
    """
    require(isinstance(clip, str) and bool(clip), 'RIG_PREVIEW_REQUEST',
            'Choose a named animation clip.')
    require(type(width) is int and type(height) is int and 64 <= width <= 512 and 64 <= height <= 512,
            'RIG_PREVIEW_SIZE', 'Preview cells must be between 64 and 512 pixels.')
    require(camera in ('front', 'side', 'back', 'three-quarter'), 'RIG_CAMERA', 'Unknown camera view.')
    require(isinstance(times, (list, tuple)) and 1 <= len(times) <= _MAX_SAMPLES,
            'RIG_PREVIEW_SAMPLES', 'Choose between one and 32 sample times.')
    samples = list(times)
    require(all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in samples),
            'RIG_PREVIEW_TIME', 'Sample times must be finite nonnegative numbers.')
    samples = [float(t) for t in samples]
    require(len(set(samples)) == len(samples), 'RIG_PREVIEW_TIME', 'Sample times must be unique.')
    require(len(samples) * width * height <= _MAX_PIXELS,
            'RIG_PREVIEW_PIXELS', 'Requested preview exceeds the pixel budget.')
    columns = min(4, len(samples))
    rows = math.ceil(len(samples) / columns)
    label_height = 28
    sheet_width = columns * width
    sheet_height = rows * (height + label_height)
    require(sheet_width * sheet_height <= _MAX_PIXELS, 'RIG_PREVIEW_PIXELS',
            'Contact sheet exceeds the pixel budget.')

    # Inspect the exact reference without verifying/reading its full dependency
    # closure first; the GLB byte admission below must precede payload retrieval.
    manifest = library.inspect(reference, verify_payloads=False)
    source_record = next((item for item in manifest['files'] if item['path'] == 'normalized.glb'), None)
    require(source_record is not None, 'RIG_PREVIEW_SOURCE', 'Exact asset version has no normalized GLB.')
    declared = manifest.get('limits') or {}
    if declared:
        caps = effective_limits(declared, limits)
    else:
        # Imported library versions predate a runtime-limit field. Native loader
        # defaults remain the authority, while caller limits can only tighten.
        from rig_contracts import DEFAULT_LIMITS
        caps = effective_limits(DEFAULT_LIMITS, limits)
    require(type(source_record['bytes']) in (int, float) and source_record['bytes'] <= caps['source_bytes'],
            'RIG_LIMIT_BINARY', 'Stored GLB exceeds the preview source-byte budget.')
    payload = library.read_file(reference, 'normalized.glb')
    require(len(payload) <= caps['source_bytes'], 'RIG_LIMIT_BINARY',
            'Stored GLB exceeds the preview source-byte budget.')
    with tempfile.TemporaryDirectory(prefix='asset-motion-preview-') as temporary:
        source = Path(temporary) / 'source.glb'
        source.write_bytes(payload)
        del payload
        imported = load_character_model(source, limits=caps)

    require(imported.skeleton is not None, 'RIG_NO_SKELETON',
            'Stored GLB does not contain an executable rig.')
    review_status = manifest['metadata']['review_status']
    fixture = manifest['provenance']['fixture']
    rig = RigAsset(
        manifest=dict(id='imported', limits=caps, skeleton=imported.skeleton,
                      controllers=dict(ik=[], constraints=[]),
                      source=dict(fixture=fixture),
                      review=dict(status=review_status)),
        geometry=imported.geometry, weights=imported.weights, clips=imported.clips)

    require(clip in rig.clips, 'RIG_PREVIEW_CLIP', 'Named animation clip is missing.')
    animation = rig.clips[clip]
    require(all(t <= animation['duration'] for t in samples), 'RIG_PREVIEW_TIME',
            'Sample time exceeds the named clip duration.')
    # Bounds need one deformation pass and each rendered cell deforms again.
    work = (rig.geometry.vertex_count + rig.geometry.triangle_count) * len(samples) * 2
    require(work <= _MAX_DEFORMATION_WORK and work <= caps['vertices'] * _MAX_SAMPLES,
            'RIG_PREVIEW_DEFORMATION', 'Requested deformation work exceeds the preview budget.')

    # Evaluate all requested poses once and use the union for every render. This
    # keeps root travel visible and prevents the camera from following motion.
    poses = [evaluate_animation(rig, clip, t)['pose'] for t in samples]
    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    for mesh in rig.geometry.meshes:
        lower = np.minimum(lower, mesh.positions.min(axis=0))
        upper = np.maximum(upper, mesh.positions.max(axis=0))
    for pose in poses:
        for value in evaluate_deformation(rig, pose).values():
            lower = np.minimum(lower, value['positions'].min(axis=0))
            upper = np.maximum(upper, value['positions'].max(axis=0))
    bounds = [lower.tolist(), upper.tolist()]

    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    cell_dir = target.parent / (target.stem + '-cells')
    cell_dir.mkdir(parents=True, exist_ok=True)
    sheet = Image.new('RGB', (sheet_width, sheet_height), '#101923')
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 14)
    except OSError:
        font = ImageFont.load_default()
    cells = []
    for index, (time, pose) in enumerate(zip(samples, poses, strict=True)):
        name = f'cell-{index:03d}.png'
        cell_path = cell_dir / name
        image = render_rig_preview(rig, cell_path, pose=pose, width=width, height=height,
                                   camera=camera, transparent=False, bounds=bounds)
        image.save(cell_path, format='PNG')
        digest = hashlib.sha256(cell_path.read_bytes()).hexdigest()
        x = index % columns * width
        y = index // columns * (height + label_height)
        sheet.paste(image.convert('RGB'), (x, y))
        draw.text((x + 8, y + height + 5), f'{time:g}s', font=font, fill='#dce8ef')
        cells.append(dict(path=cell_path.relative_to(target.parent).as_posix(), time=time, sha256=digest))
    sheet.save(target, format='PNG', optimize=False)
    sheet_hash = hashlib.sha256(target.read_bytes()).hexdigest()
    return dict(schema_version=1, kind='asset-library-motion-preview',
                source_reference=dict(reference), source_sha256=source_record['sha256'],
                clip=clip, sample_times=samples, width=width, height=height,
                camera=camera, bounds=bounds, cells=cells,
                sheet_path=target.name, sheet_sha256=sheet_hash,
                fixture=fixture,
                review_status=review_status)
