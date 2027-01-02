#!/usr/bin/env python3
"""Build opt-in, validated LookDev and image-space framing hints."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import re

if __package__:
    from .lookdev_contracts import validate_resource
else:
    from lookdev_contracts import validate_resource

MAX_SWATCHES = 32
_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,110}$')


def _integer(value, label, minimum=1, maximum=16384):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f'{label} must be an integer from {minimum} to {maximum}')
    return value


def _measurements(extracted):
    if not isinstance(extracted, dict):
        raise ValueError('extracted reference must be an object')
    size = extracted.get('image_size')
    if not isinstance(size, list) or len(size) != 2:
        raise ValueError('image_size must contain width and height')
    width, height = (_integer(size[0], 'image width'), _integer(size[1], 'image height'))
    bounds = extracted.get('bounds')
    if not isinstance(bounds, list) or len(bounds) != 4 or any(type(v) is not int for v in bounds):
        raise ValueError('bounds must contain four integer pixel edges')
    left, top, right, bottom = bounds
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError('bounds must be nonempty and inside image_size')
    margin = extracted.get('bottom_margin_pixels')
    if type(margin) is not int or margin != height - bottom:
        raise ValueError('bottom_margin_pixels must match the visible bounds')
    swatches = extracted.get('suggested_colors')
    if not isinstance(swatches, list) or len(swatches) > 4096:
        raise ValueError('suggested_colors must be a bounded list')
    return width, height, bounds, swatches


def recommend_framing(extracted, canvas_size, bottom_margin_pixels):
    """Recommend image-space occupancy and baseline without camera assumptions."""
    _, _, bounds, _ = _measurements(extracted)
    if not isinstance(canvas_size, (list, tuple)) or len(canvas_size) != 2:
        raise ValueError('canvas_size must contain width and height')
    canvas_width, canvas_height = (_integer(canvas_size[0], 'canvas width'),
                                   _integer(canvas_size[1], 'canvas height'))
    margin_px = _integer(bottom_margin_pixels, 'bottom margin', 0, canvas_height - 1)
    left, top, right, bottom = bounds
    subject_width, subject_height = right - left, bottom - top
    usable_height = canvas_height - margin_px
    scale = min(canvas_width / subject_width, usable_height / subject_height)
    fitted_width = subject_width * scale
    fitted_height = subject_height * scale
    baseline_y = canvas_height - margin_px
    return {
        'canvas_size': [canvas_width, canvas_height],
        'source_bounds': list(bounds),
        'source_image_size': list(extracted['image_size']),
        'scale_pixels_per_source_pixel': scale,
        'subject_size_pixels': [fitted_width, fitted_height],
        'baseline_y_pixels': baseline_y,
        'bottom_margin_pixels': margin_px,
        # The existing bridge request exposes a normalized margin. Carry the
        # requested baseline gap there; keep the measured pixel baseline too.
        'margin': margin_px / canvas_height,
    }


def apply_framing(request, recommendation):
    """Copy a caller request and set only its bridge margin recommendation."""
    if not isinstance(request, dict):
        raise ValueError('request must be an object')
    if not isinstance(recommendation, dict):
        raise ValueError('framing recommendation must be an object')
    margin = recommendation.get('margin')
    if type(margin) not in (int, float) or not math.isfinite(margin) or not 0 <= margin <= 1:
        raise ValueError('framing recommendation has an invalid margin')
    result = deepcopy(request)
    result['margin'] = margin
    return result


def _validate_swatch(entry, index):
    if not isinstance(entry, dict):
        raise ValueError(f'swatch {index} must be an object')
    color = entry.get('hex')
    linear = entry.get('linear_srgb')
    if not isinstance(color, str) or not re.fullmatch(r'#[0-9A-Fa-f]{6}', color):
        raise ValueError(f'swatch {index} has invalid hex color')
    if (not isinstance(linear, list) or len(linear) != 3 or
            any(type(channel) not in (int, float) or not math.isfinite(channel) or not 0 <= channel <= 1
                for channel in linear)):
        raise ValueError(f'swatch {index} has invalid linear_srgb values')
    if entry.get('source') not in ('identity', 'image'):
        raise ValueError(f'swatch {index} has invalid source')
    if 'name' in entry and (not isinstance(entry['name'], str) or not entry['name'].strip()):
        raise ValueError(f'swatch {index} has invalid name')
    return color, linear


def _material_resource(entry, index, provenance, resource_id_prefix, version):
    color, linear = _validate_swatch(entry, index)
    identifier = f'{resource_id_prefix}-{index + 1}'
    label = entry.get('name') or f'Reference swatch {index + 1}'
    value = {
        'schema_version': 1, 'kind': 'material3d', 'id': identifier, 'version': version,
        'name': label[:4096], 'description': f'Advisory material color from {entry["source"]} reference swatch {color}.',
        'dependencies': [], 'provenance': deepcopy(provenance),
        'validation_status': 'unvalidated', 'capabilities': [],
        'workflow': 'metallic-roughness',
        'surface': {
            'base_color': [*linear, 1.0], 'base_color_space': 'linear-srgb',
            'metallic': 0.0, 'roughness': 0.5, 'ior': 1.5,
            'opacity': 1.0, 'alpha_mode': 'OPAQUE', 'alpha_cutoff': 0.5,
            'double_sided': False, 'normal_orientation': 'opengl-positive-y',
        },
        'texture_slots': {}, 'variants': {},
        'render_policy': {
            'strict': True, 'allow_approximations': False,
            'required_features': ['metallic-roughness'], 'fallback': 'reject',
        },
    }
    validate_resource(value)
    return value


def build_hints(extracted, *, provenance, resource_id_prefix='reference', version='1.0.0',
                max_swatches=16, canvas_size, bottom_margin_pixels):
    """Create validated bounded material suggestions and a framing recommendation.

    The complete provenance object must come from the caller. Extracted linear
    channel values are copied verbatim; no second color conversion is applied.
    """
    _, _, _, swatches = _measurements(extracted)
    if not isinstance(provenance, dict):
        raise ValueError('caller provenance must be an object')
    if not isinstance(resource_id_prefix, str) or not _ID.fullmatch(resource_id_prefix):
        raise ValueError('resource_id_prefix must be a portable identifier')
    if not isinstance(version, str) or not re.fullmatch(r'(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)', version):
        raise ValueError('version must be a semantic version')
    if type(max_swatches) is not int or not 1 <= max_swatches <= MAX_SWATCHES:
        raise ValueError(f'max_swatches must be from 1 to {MAX_SWATCHES}')
    selected = swatches[:max_swatches]
    materials = [_material_resource(entry, index, provenance, resource_id_prefix, version)
                 for index, entry in enumerate(selected)]
    framing = recommend_framing(extracted, canvas_size, bottom_margin_pixels)
    return {'material_resources': materials, 'framing': framing}


def _read_json(path):
    with Path(path).open('r', encoding='utf-8') as source:
        return json.load(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('extraction_json', help='JSON emitted by bridge_2d_identity_extract.py')
    parser.add_argument('--provenance-json', required=True, help='caller-supplied LookDev provenance object')
    parser.add_argument('--canvas', required=True, help='bridge output canvas as WIDTHxHEIGHT')
    parser.add_argument('--bottom-margin', required=True, type=int, help='desired pixel baseline margin')
    parser.add_argument('--max-swatches', type=int, default=16)
    parser.add_argument('--resource-id-prefix', default='reference')
    parser.add_argument('--version', default='1.0.0')
    parser.add_argument('--request-json', help='optional caller bridge request to update')
    args = parser.parse_args()
    try:
        match = re.fullmatch(r'([1-9][0-9]*)x([1-9][0-9]*)', args.canvas)
        if not match:
            raise ValueError('--canvas must use WIDTHxHEIGHT')
        extracted = _read_json(args.extraction_json)
        provenance = _read_json(args.provenance_json)
        result = build_hints(extracted, provenance=provenance,
                             resource_id_prefix=args.resource_id_prefix, version=args.version,
                             max_swatches=args.max_swatches,
                             canvas_size=[int(match.group(1)), int(match.group(2))],
                             bottom_margin_pixels=args.bottom_margin)
        if args.request_json:
            result['updated_request'] = apply_framing(_read_json(args.request_json), result['framing'])
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.exit(2, f'{parser.prog}: {exc}\n')


if __name__ == '__main__':
    main()
