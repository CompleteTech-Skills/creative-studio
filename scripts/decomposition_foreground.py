"""Optional, source-bound instance foreground proposals; never anatomical approval.

Inference runs in a bounded child process. Model files must already be provisioned;
no import, doctor or inference operation downloads code or weights.
"""
from __future__ import annotations
import argparse
from functools import lru_cache
import hashlib
import io
import importlib.metadata
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
from types import FunctionType
from typing import NamedTuple
import zlib
from PIL import Image, ImageDraw, ImageFont
from PIL.ImageFont import load_default as _pillow_default

import decomposition_package as package
from asset_contracts import MAX_SOURCE_BYTES, hash_object
from atomic_publish import pinned_directory, private_stage, private_stage_supported, _rename_no_replace
from character_decomposition import (
    create_decomposition, load_decomposition, read_json as read_run_json, save_manifest,
)
from decomposition_analysis import (
    MAX_RESPONSE_BYTES, _parse_record_json, _record_bytes, _record_json as read_json,
)
from decomposition_masks import MAX_TOTAL_RUNS, binary, count, intersect, mask_to_runs, subtract, union
from decomposition_review import check_foreground_review_size
from decomposition_spec import (ASSET, BOOLEAN, CONFIDENCE, HASH, TEXT, array,
                                obj, safe_path, validate_structure)
from extract_strip_frames import atomic_json
from rig_errors import directory_capability, normalize_root

MODEL_NAME = 'maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth'
MODEL_SHA256 = 'bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0'
MODEL_URL = 'https://download.pytorch.org/models/' + MODEL_NAME
MAX_CANDIDATES = 32
CANDIDATE_IDS = frozenset(f'candidate-{i}' for i in range(1, MAX_CANDIDATES + 1))
MAX_PIXELS = 1_500_000
VERSIONS = {'torch': '2.10.0', 'torchvision': '0.25.0'}
IMAGE_SUFFIXES = {'.png', '.webp', '.jpg', '.jpeg'}
RECEIPT_NAME = 'foreground-proposals.json'
RETAINED_DIRECTORY = 'foreground-analysis'
RETAINED_RECEIPT = f'{RETAINED_DIRECTORY}/{RECEIPT_NAME}'
OVERLAY_RENDERER = 'mask-box-label-v2'
LEGACY_AILERON = 'legacy-aileron'
SELECTION_IDENTITY = 'source-mask-selected-ids-v1'
OVERLAP_NOTE = 'Selected pixels shared with another candidate; not owned by this selection.'

# Torchvision MaskRCNN_ResNet50_FPN_Weights.COCO_V1 in class index order.
# Keep the reader independent of Torchvision and check parity in the native job.
COCO_CATEGORIES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
    'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign', 'parking meter',
    'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A', 'handbag', 'tie', 'suitcase',
    'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'N/A', 'wine glass', 'cup', 'fork',
    'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
    'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A',
    'dining table', 'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'N/A', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush',
]
INSTANCE_CATEGORIES = [name for name in COCO_CATEGORIES[1:] if name != 'N/A']

CANDIDATE = obj({'id': TEXT, 'category': {'type': 'string', 'enum': INSTANCE_CATEGORIES}, 'confidence': CONFIDENCE,
                 'mask': ASSET, 'bbox': array({'type': 'integer', 'minimum': 0}, 4, 4),
                 'pixels': {'type': 'integer', 'minimum': 1}})
RECEIPT = obj({'schema_version': {'type': 'integer', 'const': 1}, 'kind': {'const': 'foreground-proposals'},
    'source': obj({'asset': ASSET, 'width': {'type': 'integer', 'minimum': 1},
                   'height': {'type': 'integer', 'minimum': 1}, 'origin': TEXT, 'fixture': BOOLEAN}),
    'backend': obj({'name': {'const': 'torchvision-maskrcnn-coco-v1'}, 'weights_sha256': HASH,
                    'torch': TEXT, 'torchvision': TEXT, 'execution': {'const': 'local'}}),
    'parameters': obj({'score_threshold': CONFIDENCE, 'mask_threshold': {'const': .5},
                        'threads': {'type': 'integer', 'enum': [1, 2]}, 'max_seconds': {'type': 'integer', 'minimum': 1, 'maximum': 300},
                        'max_pixels': {'type': 'integer', 'const': MAX_PIXELS}}),
    'elapsed_seconds': {'type': 'number', 'minimum': 0},
    'candidates': array(CANDIDATE, MAX_CANDIDATES), 'overlap': ASSET,
    'overlay': ASSET, 'uncertainty': array(TEXT, 16, 1),
    'anatomy_recognized': {'const': False}, 'review_status': {'const': 'pending'}})

# Optional on historical v1 receipts; current workers retain actual runtime counts.
RECEIPT['properties']['runtime'] = obj({'torch_threads': {'type': 'integer', 'enum': [1, 2]},
    'torch_interop_threads': {'type': 'integer', 'const': 1}})
RECEIPT['properties']['overlay_renderer'] = {'const': OVERLAY_RENDERER}
RECEIPT['if'] = {'required': ['overlay_renderer']}
RECEIPT['then'] = {
    'type': 'object', 'required': ['runtime'],
    'properties': {
        'parameters': {'type': 'object', 'properties': {'threads': {'const': 1}}},
        'runtime': {'type': 'object', 'properties': {'torch_threads': {'const': 1}}},
    },
}


def _safe_sha(path, maximum=MAX_SOURCE_BYTES):
    return hashlib.sha256(_record_bytes(path, maximum)).hexdigest()


def _check_png(data, *, mask, overlay):
    # Pillow can discard low sample bits and silently apply palette expansion.
    if len(data) < 33 or data[8:16] != b'\x00\x00\x00\x0dIHDR':
        raise ValueError('invalid PNG header')
    if overlay and data[24:26] != b'\x08\x06':
        raise ValueError('foreground overlay must be encoded as 8-bit RGBA PNG')
    if mask and data[24:26] != b'\x08\x00':
        raise ValueError('foreground masks must be encoded as 8-bit grayscale PNG')

    # Image.verify() stops at the first IEND header without checking its CRC.
    # Walk chunk boundaries so a second end marker cannot hide a damaged one.
    offset = 33
    while offset + 12 <= len(data):
        length, kind = struct.unpack_from('>I4s', data, offset)
        offset += length + 12
        if kind == b'IEND':
            if length or offset != len(data):
                raise ValueError('invalid PNG end chunk')
            if data[-4:] != b'\xae\x42\x60\x82':
                raise ValueError('invalid PNG checksum for end chunk')
            return
        # Only the original source may carry presentation metadata.
        if (mask or overlay) and kind != b'IDAT':
            raise ValueError('foreground artifact contains display metadata or noncanonical PNG chunks')
    raise ValueError('invalid PNG chunk layout')


def _image_bytes(path):
    if Path(path).suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError('unsupported foreground image type')
    return _record_bytes(path, MAX_SOURCE_BYTES)


def _verified_image(path, expected_hash=None, *, png_only=False, overlay=False):
    """Hash and decode the same bounded admitted bytes, never reopening a path."""
    data = _image_bytes(path)
    if expected_hash is not None and hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError('proposal artifact hash mismatch: ' + str(path))
    if (png_only or overlay) and Path(path).suffix != '.png':
        raise ValueError('foreground artifact must be encoded as PNG')
    return _decode_image(data, mask=png_only, overlay=overlay)


def _decode_image(data, *, mask=False, overlay=False):
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        _check_png(data, mask=mask, overlay=overlay)
    elif mask or overlay:
        raise ValueError('foreground artifact must be encoded as PNG')
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ('PNG', 'WEBP', 'JPEG') or getattr(image, 'n_frames', 1) != 1:
                raise ValueError('foreground requires a single PNG/WebP/JPEG image')
            if image.width * image.height > MAX_PIXELS:
                raise ValueError('source exceeds foreground pixel bound')
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            return image.copy()
    except (OSError, SyntaxError, struct.error, zlib.error, Image.DecompressionBombError) as exc:
        raise ValueError('invalid bounded foreground image: ' + str(exc)) from exc


def _weight(path):
    path = Path(path).expanduser()
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 200_000_000:
        raise ValueError('weights must be a regular local file below 200 MB')
    if _safe_sha(path, 200_000_000) != MODEL_SHA256:
        raise ValueError('weights are not the pinned official COCO Mask R-CNN checkpoint')
    return path.resolve()


def capabilities(weights=None):
    """Cheap discovery: no model import, network, or inference."""
    reasons, versions = [], {}
    if not private_stage_supported():
        reasons.append('publication requires Linux descriptor and procfs support')
    for name, version in VERSIONS.items():
        try:
            versions[name] = importlib.metadata.version(name)
            if versions[name].split('+')[0] != version:
                reasons.append(f'{name} {version} required, found {versions[name]}')
        except importlib.metadata.PackageNotFoundError:
            reasons.append(name + ' is not installed')
    if weights is None:
        reasons.append('supply explicitly provisioned local weights')
    else:
        try:
            _weight(weights)
        except (ValueError, OSError) as exc:
            reasons.append(str(exc))
    return {'available': not reasons, 'backend': 'torchvision-maskrcnn-coco-v1',
            'versions': versions, 'unavailable_reasons': reasons,
            'categories': 'COCO object categories only; no body parts, fantasy or robot taxonomy',
            'network_calls': False, 'anatomy_recognized': False}


def _asset(root, relative):
    return {'path': relative, 'sha256': _safe_sha(safe_path(root, relative))}


def _mask(root, descriptor, size):
    path = safe_path(root, descriptor['path'])
    image = _verified_image(path, descriptor['sha256'], png_only=True)
    if image.mode != 'L' or image.size != size or any(image.histogram()[1:255]):
        raise ValueError('proposal masks must be binary source-sized grayscale PNGs')
    return image



def _receipt_assets(receipt):
    # Fixed role names also keep every path distinct under transport case folding.
    validate_structure(receipt, RECEIPT, 'foreground proposal receipt')
    # The dependency-free structural validator handles the two schemas separately.
    if 'overlay_renderer' in receipt:
        validate_structure(receipt, RECEIPT['then'], 'current foreground proposal receipt')
    source = receipt['source']['asset']
    if source['path'] not in {'source/original' + suffix for suffix in IMAGE_SUFFIXES}:
        raise ValueError('foreground receipt has a noncanonical source path')
    assets = [source]
    for index, candidate in enumerate(receipt['candidates'], 1):
        identifier = f'candidate-{index}'
        if candidate['id'] != identifier:
            raise ValueError('invalid or duplicate candidate identity')
        if candidate['mask']['path'] != f'masks/{identifier}.png':
            raise ValueError('foreground receipt has a noncanonical candidate mask path')
        assets.append(candidate['mask'])
    for role, expected in (('overlap', 'masks/overlap.png'), ('overlay', 'overlay.png')):
        if receipt[role]['path'] != expected:
            raise ValueError(f'foreground receipt has a noncanonical {role} path')
        assets.append(receipt[role])
    return assets


def _load_validated(root):
    root = normalize_root(root)
    receipt_bytes = _record_bytes(safe_path(root, RECEIPT_NAME), MAX_RESPONSE_BYTES)
    return _validate_receipt(root, receipt_bytes)


def load(root):
    return _load_validated(root).receipt


def inspect(root):
    """Return the validated receipt, source-sized binary uncovered mask and coverage counts."""
    receipt, support, occupied, overlaps = _load_validated(root)
    uncovered_mask = subtract(support, occupied)
    source_support_pixels = count(support)
    uncovered_pixels = count(uncovered_mask)
    overlap_pixels = count(overlaps)
    candidate_count = len(receipt['candidates'])
    coverage = {
        'candidate_count': candidate_count,
        'source_support_pixels': source_support_pixels,
        'transparent_pixels': support.width * support.height - source_support_pixels,
        'covered_pixels': source_support_pixels - uncovered_pixels,
        'uncovered_pixels': uncovered_pixels,
        'overlap_pixels': overlap_pixels,
        'uncovered_status': 'unresolved' if uncovered_pixels else 'none',
        'overlap_status': 'unresolved' if overlap_pixels else 'none',
        'next_step': 'review_candidates' if candidate_count else 'manual_selection',
    }
    return {'receipt': receipt, 'uncovered_mask': uncovered_mask, 'coverage': coverage}


@lru_cache(maxsize=1)
def _aileron_glyphs():
    # Pillow 13's Aileron Regular at size 10 uses BASIC layout, with integer
    # advances and no kerning for printable ASCII. Retain its coverage samples
    # so replay works without FreeType or the reader's built-in Aileron font.
    with Image.open(Path(__file__).with_name('foreground-aileron-10.png')) as atlas:
        advances = tuple(map(int, atlas.info['advances'].split()))
        glyphs = []
        for index, advance in enumerate(advances):
            x, y = (index % 16) * 16, (index // 16) * 13
            glyphs.append((atlas.crop((x, y, x + 16, y + 13)), advance))
    return glyphs


def _draw_aileron_label(draw, position, label, ink):
    glyphs = _aileron_glyphs()
    letters = [glyphs[ord(char) - 32] for char in label]
    coverage = Image.new('L', (sum(advance for _, advance in letters) + 16, 13))
    x = 0
    for glyph, advance in letters:
        # Compositing coverage first also reproduces overlapping antialiased glyphs.
        coverage.paste(255, (x, 0, x + 16, 13), glyph)
        x += advance
    draw.bitmap((position[0] - 2, position[1]), coverage, fill=ink)


def _bitmap_font():
    loader = getattr(ImageFont, 'load_default_imagefont', None)
    if loader is not None:
        return loader()
    # Pillow 10.1–10.3 embed the same courB08 bitmap inside load_default.
    # Select its no-FreeType branch in a private namespace so concurrent
    # callers of Pillow keep their normal font configuration.
    bitmap_default = FunctionType(_pillow_default.__code__, dict(_pillow_default.__globals__, core=None))
    return bitmap_default(None)


def _draw_candidate(overlay, mask, candidate, renderer):
    """Composite one admitted instance in receipt order over the source pixels."""
    box = mask.getbbox()
    category = candidate['category']
    if category not in INSTANCE_CATEGORIES:
        raise ValueError('unsupported foreground preview category label')
    label = f"{candidate['id']}: {category}"
    ink = (255, 0, 255, 255)
    tint = Image.new('RGBA', mask.size, (255, 0, 255, 80))
    overlay = Image.alpha_composite(overlay, Image.composite(tint, Image.new('RGBA', mask.size), mask))
    if renderer in (None, LEGACY_AILERON):
        # The original worker passed exclusive bounds directly to Pillow and
        # rendered its default font on the full canvas. Replay those exact pixels.
        draw = ImageDraw.Draw(overlay)
        draw.rectangle(box, outline=ink, width=2)
        if renderer == LEGACY_AILERON:
            _draw_aileron_label(draw, box[:2], label, ink)
        else:
            draw.text(box[:2], label, fill=ink, font=_bitmap_font())
    else:
        # Keep the inclusive outline and its label inside the half-open source box.
        region = overlay.crop(box)
        draw = ImageDraw.Draw(region)
        draw.rectangle((0, 0, region.width - 1, region.height - 1), outline=ink,
                       width=min(2, region.width, region.height))
        draw.text((0, 0), label, fill=ink, font=_bitmap_font())
        overlay.paste(region, box[:2])
    return overlay


class _ValidatedProposal(NamedTuple):
    receipt: dict
    support: Image.Image
    occupied: Image.Image
    overlaps: Image.Image


def _validate_receipt(root, receipt_bytes):
    receipt = _parse_record_json(receipt_bytes)
    _receipt_assets(receipt)
    if not .05 <= receipt['parameters']['score_threshold'] <= .99:
        raise ValueError('invalid recorded score threshold')
    if receipt['elapsed_seconds'] > receipt['parameters']['max_seconds'] + 5:
        raise ValueError('recorded inference exceeds its runtime budget')
    if 'runtime' in receipt and receipt['runtime']['torch_threads'] != receipt['parameters']['threads']:
        raise ValueError('actual worker thread count differs from recorded parameters')
    source = receipt['source']; size = (source['width'], source['height'])
    if size[0] * size[1] > MAX_PIXELS:
        raise ValueError('source exceeds foreground resource limit')
    if receipt['backend']['weights_sha256'] != MODEL_SHA256:
        raise ValueError('unrecognized foreground model identity')
    for name, expected in VERSIONS.items():
        if receipt['backend'][name].split('+')[0] != expected:
            raise ValueError('unrecognized foreground runtime identity')
    source_path = safe_path(root, source['asset']['path'])
    image = _verified_image(source_path, source['asset']['sha256'])
    if image.size != size:
        raise ValueError('source size mismatch')
    rgba = image.convert('RGBA')
    renderer = receipt.get('overlay_renderer')
    expected_overlays = {renderer: rgba}
    if renderer is None:
        expected_overlays[LEGACY_AILERON] = rgba
    support = binary(rgba.getchannel('A'))
    occupied = Image.new('L', size); overlaps = Image.new('L', size)
    for candidate in receipt['candidates']:
        if candidate['confidence'] < receipt['parameters']['score_threshold']:
            raise ValueError('candidate below recorded score threshold')
        mask = _mask(root, candidate['mask'], size)
        if count(intersect(mask, support)) != count(mask):
            raise ValueError('candidate extends outside source alpha')
        if candidate['pixels'] != count(mask) or candidate['bbox'] != list(mask.getbbox() or []):
            raise ValueError('candidate geometry disagrees with mask')
        overlaps = union(overlaps, intersect(occupied, mask)); occupied = union(occupied, mask)
        for style, preview in expected_overlays.items():
            expected_overlays[style] = _draw_candidate(preview, mask, candidate, style)
    overlap = _mask(root, receipt['overlap'], size)
    if overlap.tobytes() != overlaps.tobytes():
        raise ValueError('overlap mask disagrees with independent candidate masks')
    overlay = _verified_image(safe_path(root, receipt['overlay']['path']), receipt['overlay']['sha256'], overlay=True)
    if overlay.size != size:
        raise ValueError('overlay size mismatch')
    actual_pixels = overlay.tobytes()
    if overlay.mode != 'RGBA' or not any(actual_pixels == preview.tobytes() for preview in expected_overlays.values()):
        raise ValueError('foreground overlay disagrees with source and candidate masks')
    return _ValidatedProposal(receipt, support, occupied, overlaps)


def _worker(stage, weights, threshold):
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable] = '1'
    import torch
    import torchvision
    from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source = read_json(stage / 'input.json')
    rgba = _verified_image(stage / source['asset']['path'], source['asset']['sha256']).convert('RGBA')
    # Inference alone uses an opaque white matte, so hidden RGB cannot influence
    # detections and fractional alpha contributes its visible composited color.
    rgb = Image.alpha_composite(Image.new('RGBA', rgba.size, (255, 255, 255, 255)), rgba).convert('RGB')
    _weight(weights)
    model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None,
                                   box_detections_per_img=MAX_CANDIDATES)
    checkpoint = _record_bytes(weights, 200_000_000)
    if hashlib.sha256(checkpoint).hexdigest() != MODEL_SHA256:
        raise ValueError('checkpoint changed before loading')
    model.load_state_dict(torch.load(io.BytesIO(checkpoint), map_location='cpu', weights_only=True))
    del checkpoint
    model.eval()
    tensor = torchvision.transforms.functional.pil_to_tensor(rgb).float() / 255
    with torch.inference_mode():
        prediction = model([tensor])[0]
    support = binary(rgba.getchannel('A'))
    occupied = Image.new('L', rgba.size); overlaps = Image.new('L', rgba.size)
    overlay = rgba.copy()
    candidates = []
    classes = MaskRCNN_ResNet50_FPN_Weights.COCO_V1.meta['categories']
    for score, label, values in zip(prediction['scores'], prediction['labels'], prediction['masks']):
        score = float(score)
        if score < threshold:
            continue
        # Torchvision projects model masks back into the original input dimensions.
        mask = Image.fromarray((values[0].cpu().numpy() >= .5).astype('uint8') * 255)
        if mask.size != rgba.size:
            raise ValueError('backend failed native-source mask projection')
        mask = intersect(mask, support)
        if not count(mask):
            continue
        identifier = f'candidate-{len(candidates)+1}'
        relative = 'masks/' + identifier + '.png'; mask.save(stage / relative)
        box = list(mask.getbbox())
        category = classes[int(label)]
        candidates.append({'id': identifier, 'category': category, 'confidence': score,
                           'mask': _asset(stage, relative), 'bbox': box, 'pixels': count(mask)})
        overlaps = union(overlaps, intersect(occupied, mask)); occupied = union(occupied, mask)
        overlay = _draw_candidate(overlay, mask, candidates[-1], OVERLAY_RENDERER)
    # The derived overlay is displayed in admitted source-pixel coordinates.
    # Its encoded presentation must agree with those coordinates and alpha.
    overlay.info.clear()
    overlaps.save(stage / 'masks/overlap.png')
    overlay.save(stage / 'overlay.png')
    atomic_json(stage / 'output.json', {'candidates': candidates, 'overlap': _asset(stage, 'masks/overlap.png'),
                                        'overlay': _asset(stage, 'overlay.png'),
                                        'runtime': {'torch_threads': torch.get_num_threads(), 'torch_interop_threads': torch.get_num_interop_threads()}})


def _publish_run(stage_fd, name, parent_fd, destination):
    payload = os.stat(name, dir_fd=stage_fd, follow_symlinks=False)

    def check_namespace(*, published):
        with pinned_directory(destination.parent) as current:
            if not os.path.samestat(os.fstat(current), os.fstat(parent_fd)):
                raise ValueError('foreground destination parent changed')
            if published and not os.path.samestat(
                    os.stat(destination.name, dir_fd=current, follow_symlinks=False), payload):
                raise ValueError('foreground destination entry changed')

    try:
        check_namespace(published=False)
    except (OSError, ValueError) as exc:
        raise ValueError('foreground destination parent changed before publication') from exc
    _rename_no_replace(name, destination.name, source_dir_fd=stage_fd, destination_dir_fd=parent_fd)
    try:
        check_namespace(published=True)
    except (OSError, ValueError) as exc:
        # The rename committed. Cleanup must never remove output outside the stage.
        raise ValueError('foreground output was published, but the requested destination moved') from exc


def _check_proposal_destination(parent_fd, destination):
    if destination.name.casefold() != RETAINED_DIRECTORY.casefold():
        return
    try:
        os.stat('decomposition.json', dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    raise ValueError('foreground-analysis is reserved for selection evidence; '
                     'choose a sibling directory of the decomposition run')


def propose(source, destination, *, weights, enabled=False, origin, fixture=False,
            score_threshold=.7, max_seconds=120):
    if enabled is not True:
        raise ValueError('foreground inference requires explicit enabled=True (--enable-analysis)')
    if type(score_threshold) not in (float, int) or not .05 <= score_threshold <= .99:
        raise ValueError('score threshold must be finite between .05 and .99')
    if type(max_seconds) is not int or not 1 <= max_seconds <= 300:
        raise ValueError('runtime limit must be an integer between 1 and 300 seconds')
    validate_structure(origin, TEXT, 'foreground source attribution')
    validate_structure(fixture, BOOLEAN, 'foreground fixture flag')
    backend_capability = capabilities(weights)
    if not backend_capability['available']:
        raise ValueError('foreground backend unavailable: ' + '; '.join(backend_capability['unavailable_reasons']))
    weights = _weight(weights)
    source = Path(source).expanduser().absolute()
    source_data = _image_bytes(source)
    width, height = _decode_image(source_data).size
    source_hash = hashlib.sha256(source_data).hexdigest()
    destination = Path(destination).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise ValueError('proposal destination must be new')
    try:
        with pinned_directory(destination.parent) as parent_fd, private_stage(parent_fd, prefix='.foreground-') as (_, stage_fd), directory_capability(stage_fd) as capability:
            _check_proposal_destination(parent_fd, destination)
            stage = capability.path / 'payload'
            stage.mkdir()
            (stage / 'source').mkdir(); (stage / 'masks').mkdir()
            relative = 'source/original' + source.suffix.lower()
            (stage / relative).write_bytes(source_data)
            del source_data
            if _safe_sha(source) != source_hash or _safe_sha(stage / relative) != source_hash:
                raise ValueError('source changed during snapshot')
            source_record = {'asset': {'path': relative, 'sha256': source_hash}, 'width': width, 'height': height,
                             'origin': origin, 'fixture': fixture}
            atomic_json(stage / 'input.json', source_record)
            started = time.monotonic()
            with (stage / 'worker.log').open('wb') as log:
                result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '_worker',
                    str(stage), str(weights), str(score_threshold), str(stage_fd)], stdout=log, stderr=subprocess.STDOUT,
                    timeout=max_seconds, check=False, pass_fds=(stage_fd,))
            if result.returncode:
                raise ValueError('foreground inference failed; no proposal published')
            _weight(weights)
            output = read_json(stage / 'output.json')
            if not isinstance(output, dict) or output.keys() != {'candidates', 'overlap', 'overlay', 'runtime'}:
                raise ValueError('unexpected foreground worker output fields')
            receipt = {'schema_version': 1, 'kind': 'foreground-proposals', 'source': source_record,
                'backend': {'name': 'torchvision-maskrcnn-coco-v1', 'weights_sha256': MODEL_SHA256,
                    'execution': 'local', **backend_capability['versions']},
                'parameters': {'score_threshold': score_threshold, 'mask_threshold': .5, 'threads': 1, 'max_seconds': max_seconds, 'max_pixels': MAX_PIXELS},
                'elapsed_seconds': time.monotonic()-started, 'overlay_renderer': OVERLAY_RENDERER, **output,
                'uncertainty': ['Object classes are model proposals, not semantic review or anatomy.',
                    'Candidate masks may omit thin, disconnected, cropped or unfamiliar foreground.',
                    'Overlaps remain ambiguous; no candidate owns overlapping pixels automatically.',
                    'Internal model resizing does not alter original pixels or source-sized output masks.'],
                'anatomy_recognized': False, 'review_status': 'pending'}
            atomic_json(stage / RECEIPT_NAME, receipt)
            public = capability.path / 'proposal'
            public.mkdir()
            published, _ = _capture_snapshot(stage, public)
            _check_proposal_destination(parent_fd, destination)
            _publish_run(stage_fd, 'proposal', parent_fd, destination)
            return published
    except subprocess.TimeoutExpired as exc:
        raise ValueError('foreground runtime limit reached; manual selection remains available') from exc


def _selected_geometry(root, receipt, identifiers):
    by_id = {candidate['id']: candidate for candidate in receipt['candidates']}
    if (not isinstance(identifiers, list) or not 1 <= len(identifiers) <= MAX_CANDIDATES or
            any(not isinstance(item, str) for item in identifiers) or len(identifiers) != len(set(identifiers))):
        raise ValueError('select one or more unique candidate IDs')
    if any(identifier not in by_id for identifier in identifiers):
        raise ValueError('unknown foreground candidate')
    source = receipt['source']
    size = (source['width'], source['height'])
    selected = Image.new('L', size)
    for identifier in identifiers:
        selected = union(selected, _mask(root, by_id[identifier]['mask'], size))
    return selected, intersect(selected, _mask(root, receipt['overlap'], size))


def _ambiguity(overlap, descriptor):
    return {'status': 'unresolved', 'pixels': count(overlap), 'runs': mask_to_runs(overlap),
            'overlap_mask': {'path': f"{RETAINED_DIRECTORY}/{descriptor['path']}",
                             'sha256': descriptor['sha256']},
            'note': OVERLAP_NOTE}


def _character_id(source_sha256, selected, identifiers):
    identity = hashlib.sha256(bytes.fromhex(source_sha256))
    identity.update(selected.tobytes())
    identity.update(','.join(sorted(identifiers)).encode('ascii'))
    return 'character-' + identity.hexdigest()[:32]


class AmbiguousHistoricalSelection(ValueError):
    """A source-only historical ID cannot distinguish multiple candidate sets."""


def _verify_character_id(root, receipt, record, selected, character_id):
    source_hash = receipt['source']['asset']['sha256']
    identifiers = record['selected_ids']
    if character_id == _character_id(source_hash, selected, identifiers):
        return
    if ('identity_method' in record or 'overlay_renderer' in receipt or
            character_id != 'character-' + source_hash[:12]):
        raise ValueError('character identity disagrees with retained foreground selection')
    # An old source-only ID establishes membership only if the retained mask
    # can be formed by exactly one nonempty subset of these candidate masks.
    occupied = Image.new('L', selected.size)
    shared = Image.new('L', selected.size)
    members = []
    for candidate in receipt['candidates']:
        mask = _mask(root, candidate['mask'], selected.size)
        if candidate['id'] in identifiers:
            shared = union(shared, intersect(occupied, mask))
            occupied = union(occupied, mask)
            members.append(mask)
        elif count(intersect(mask, selected)) == candidate['pixels']:
            break  # Adding this unselected instance leaves the union unchanged.
    else:
        if all(count(intersect(mask, shared)) < count(mask) for mask in members):
            return  # Each selected instance contributes an indispensable pixel.
    raise AmbiguousHistoricalSelection(
        'historical character identity has ambiguous membership; select the intended IDs '
        'from the retained foreground proposals into a new directory')


SELECTION = obj({'receipt': {'const': RETAINED_RECEIPT}, 'receipt_sha256': HASH,
                 'selected_ids': array(TEXT, MAX_CANDIDATES, 1), 'selected_mask': ASSET,
                 'ambiguous_overlap': obj({'status': {'const': 'unresolved'},
                     'pixels': {'type': 'integer', 'minimum': 0, 'maximum': MAX_PIXELS},
                     'runs': array(array({'type': 'integer', 'minimum': 0}, 3, 3), MAX_TOTAL_RUNS),
                     'overlap_mask': ASSET, 'note': {'const': OVERLAP_NOTE}})})
SELECTION['properties']['identity_method'] = {'const': SELECTION_IDENTITY}


def is_native_selection(record):
    if not isinstance(record, dict):
        return False
    if record.get('identity_method') == SELECTION_IDENTITY:
        return True
    receipt = record.get('receipt')
    if isinstance(receipt, str) and receipt.strip():
        return receipt == RETAINED_RECEIPT
    # Manual tools can store external receipt digests and reuse candidate IDs.
    # Recognize a stripped receipt path only alongside both native mask paths.
    digest = record.get('receipt_sha256')
    if not isinstance(digest, str) or not re.fullmatch(HASH['pattern'], digest):
        return False
    selected = record.get('selected_mask')
    overlap = record.get('ambiguous_overlap')
    if not isinstance(selected, dict) or not isinstance(overlap, dict):
        return False
    path = selected.get('path')
    overlap_mask = overlap.get('overlap_mask')
    if not (isinstance(path, str) and re.fullmatch(r'masks/foreground-[0-9a-f]{24}\.png', path)
            and isinstance(overlap_mask, dict)
            and overlap_mask.get('path') == f'{RETAINED_DIRECTORY}/masks/overlap.png'):
        return False
    identifiers = record.get('selected_ids')
    return (isinstance(identifiers, list) and
            any(isinstance(item, str) and item in CANDIDATE_IDS for item in identifiers))


def _has_retained_proposal(retained):
    # Manual runs may store unrelated files here, including a standalone
    # overlay. Require receipt evidence or at least two canonical proposal
    # artifact groups even when the receipt itself has been removed.
    if retained.is_symlink():
        return True
    if not retained.is_dir():
        return False

    def present(path):
        return path.exists() or path.is_symlink()

    if present(retained / RECEIPT_NAME):
        return True
    masks = retained / 'masks'
    source = retained / 'source'
    if masks.is_symlink() or source.is_symlink():
        return True
    has_candidate = masks.is_dir() and any(
        present(masks / f'candidate-{i}.png') for i in range(1, MAX_CANDIDATES + 1)
    )
    has_overlap = masks.is_dir() and present(masks / 'overlap.png')
    has_source = source.is_dir() and any(
        present(source / ('original' + suffix)) for suffix in IMAGE_SUFFIXES
    )
    return sum((has_candidate, has_overlap, has_source)) >= 2


def verify_selection(root, manifest, annotation):
    """Verify the retained instance decision separately from current semantic review."""
    missing = object()
    record = annotation.get('extensions', {}).get('foreground_analysis', missing)
    manifest_record = manifest.get('extensions', {}).get('foreground_analysis', missing)
    retained = root / RETAINED_DIRECTORY
    receipt_pin = manifest.get('foreground', {}).get('selection_receipt_sha256')
    if not (receipt_pin is not None or is_native_selection(record) or is_native_selection(manifest_record)
            or _has_retained_proposal(retained)):
        return
    validate_structure(record, SELECTION, 'foreground selection')
    validate_structure(manifest_record, SELECTION, 'manifest foreground selection')
    if record != manifest_record:
        raise ValueError('foreground selection lineage disagrees with canonical annotation')
    if receipt_pin is not None and receipt_pin != record['receipt_sha256']:
        raise ValueError('foreground selection receipt disagrees with validated foreground')
    receipt_path = safe_path(root, RETAINED_RECEIPT)
    receipt_bytes = _record_bytes(receipt_path, MAX_RESPONSE_BYTES)
    if hashlib.sha256(receipt_bytes).hexdigest() != record['receipt_sha256']:
        raise ValueError('foreground receipt digest differs from the canonical selection')
    receipt = _validate_receipt(retained, receipt_bytes).receipt
    source = receipt['source']
    if (source['asset']['sha256'] != manifest['source']['sha256'] or
            (source['width'], source['height']) != (manifest['canvas']['width'], manifest['canvas']['height']) or
            any(source[key] != manifest['source'][key] for key in ('origin', 'fixture'))):
        raise ValueError('foreground receipt source disagrees with canonical source')
    selected, ambiguous = _selected_geometry(retained, receipt, record['selected_ids'])
    selected_mask = record['selected_mask']
    path = selected_mask['path']
    content_hash = hash_object({'mode': selected.mode, 'size': list(selected.size),
                                'pixels': hashlib.sha256(selected.tobytes()).hexdigest()})
    if path != f'masks/foreground-{content_hash[:24]}.png':
        raise ValueError('foreground selection geometry disagrees with canonical foreground artifact path')
    if _mask(root, selected_mask, selected.size).tobytes() != selected.tobytes():
        raise ValueError('foreground selection geometry disagrees with retained candidates')
    _verify_character_id(retained, receipt, record, selected, manifest['character']['id'])
    current_mask = manifest['foreground']['mask']
    current = selected
    if current_mask != selected_mask:
        if manifest['revision'] == 1 or manifest['foreground']['method'] != 'manually-corrected-mask':
            raise ValueError('canonical foreground mask disagrees with retained selection')
        current = _mask(root, current_mask, selected.size)
    if annotation.get('foreground_mask') != {'runs': mask_to_runs(current)}:
        raise ValueError('annotation foreground runs disagree with current foreground mask')
    if _ambiguity(ambiguous, receipt['overlap']) != record['ambiguous_overlap']:
        raise ValueError('foreground overlap provenance disagrees with retained candidates')


def _capture_snapshot(root, snapshot):
    receipt_bytes = _record_bytes(safe_path(root, RECEIPT_NAME), min(MAX_RESPONSE_BYTES, package.MAX_PACKAGE_BYTES))
    assets = _receipt_assets(_parse_record_json(receipt_bytes))
    remaining = package.MAX_PACKAGE_BYTES - len(receipt_bytes)
    for asset in assets:
        if remaining <= 0:
            raise ValueError('foreground snapshot exceeds decomposition package size bound')
        relative = asset['path']
        try:
            data = _record_bytes(safe_path(root, relative), min(MAX_SOURCE_BYTES, remaining))
        except ValueError as exc:
            if remaining < MAX_SOURCE_BYTES:
                raise ValueError('foreground artifact exceeds remaining package budget or cannot be read safely') from exc
            raise
        if hashlib.sha256(data).hexdigest() != asset['sha256']:
            raise ValueError('proposal artifact hash mismatch: ' + relative)
        target = safe_path(snapshot, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        remaining -= len(data)
    (snapshot / RECEIPT_NAME).write_bytes(receipt_bytes)
    receipt = _validate_receipt(snapshot, receipt_bytes).receipt
    return receipt, hashlib.sha256(receipt_bytes).hexdigest()


def select(root, identifiers, destination, *, name=None):
    """Explicitly select candidate union, preserving alpha and unassigned semantics."""
    root = Path(root).resolve()
    destination = Path(destination).expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        raise ValueError('decomposition destination must be new')
    with pinned_directory(destination.parent) as parent_fd, private_stage(parent_fd, prefix='.selection-') as (_, stage_fd), directory_capability(stage_fd) as capability:
        stage = capability.path
        snapshot = stage / 'snapshot'
        snapshot.mkdir()
        receipt, receipt_hash = _capture_snapshot(root, snapshot)
        selected, ambiguous = _selected_geometry(snapshot, receipt, identifiers)
        source = receipt['source']
        character_id = _character_id(source['asset']['sha256'], selected, identifiers)
        ambiguous_pixels = count(ambiguous)
        annotation = {'schema_version': 1, 'source_sha256': source['asset']['sha256'],
            'author': 'Explicit foreground candidate selection',
            'note': 'Only foreground selected; semantic components remain unassigned.' + (
                f' {ambiguous_pixels} selected pixels overlap other candidates and remain ambiguous.'
                if ambiguous_pixels else ''),
            'components': []}
        run = stage / 'run'
        result = create_decomposition(safe_path(snapshot, source['asset']['path']), run,
            annotations=annotation, foreground_mask={'runs': mask_to_runs(selected)},
            character_id=character_id, name=name, origin=source['origin'], fixture=source['fixture'])
        # Build the ordinary run first, then attach and verify lineage while
        # the complete run is still inside the pinned private staging directory.
        snapshot.rename(run / RETAINED_DIRECTORY)
        record = {'receipt': RETAINED_RECEIPT, 'receipt_sha256': receipt_hash,
                  'identity_method': SELECTION_IDENTITY,
                  'selected_ids': identifiers, 'selected_mask': result['foreground']['mask'],
                  'ambiguous_overlap': _ambiguity(ambiguous, receipt['overlap'])}
        annotation_path = safe_path(run, result['annotation']['path'])
        canonical = read_run_json(annotation_path)
        canonical['extensions']['foreground_analysis'] = record
        atomic_json(annotation_path, canonical)
        check_foreground_review_size(annotation_path, canonical)
        result['annotation']['sha256'] = _safe_sha(annotation_path)
        result['extensions']['foreground_analysis'] = record
        result['foreground']['selection_receipt_sha256'] = receipt_hash
        save_manifest(run, result, transactional=False)
        package._inventory(run)
        result = load_decomposition(run)
        _publish_run(stage_fd, 'run', parent_fd, destination)
        return result


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == '_worker':
        with directory_capability(int(args[4])) as capability:
            _worker(capability.path / 'payload', Path(args[2]), float(args[3]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    doctor = sub.add_parser('doctor'); doctor.add_argument('--weights')
    propose_parser = sub.add_parser('propose')
    propose_parser.add_argument('source'); propose_parser.add_argument('destination')
    propose_parser.add_argument('--weights', required=True); propose_parser.add_argument('--origin', required=True)
    propose_parser.add_argument('--enable-analysis', action='store_true'); propose_parser.add_argument('--fixture', action='store_true')
    propose_parser.add_argument('--score-threshold', type=float, default=.7)
    propose_parser.add_argument('--max-seconds', type=int, default=120)
    inspection = sub.add_parser('inspect', help='report coverage of a validated proposal')
    inspection.add_argument('proposals')
    choose = sub.add_parser('select'); choose.add_argument('proposals'); choose.add_argument('destination')
    choose.add_argument('--candidate', action='append', required=True); choose.add_argument('--name')
    arguments = parser.parse_args(args)
    try:
        if arguments.command == 'doctor': result = capabilities(arguments.weights)
        elif arguments.command == 'propose':
            result = propose(arguments.source, arguments.destination, weights=arguments.weights,
                enabled=arguments.enable_analysis, origin=arguments.origin, fixture=arguments.fixture,
                score_threshold=arguments.score_threshold, max_seconds=arguments.max_seconds)
        elif arguments.command == 'inspect':
            result = inspect(arguments.proposals)['coverage']
        else: result = select(arguments.proposals, arguments.candidate, arguments.destination, name=arguments.name)
        print(json.dumps(result, indent=2)); return 0
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

if __name__ == '__main__':
    raise SystemExit(main())
