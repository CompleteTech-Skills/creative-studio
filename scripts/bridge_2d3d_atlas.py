"""Assemble validated, already rendered PNG cells into an in-memory atlas.

Cell bytes are keyed by (state ID, zero-based frame index). Rendering, source
acquisition, review and publication remain the caller's responsibility.
"""
from __future__ import annotations

import hashlib
import io

from PIL import Image, UnidentifiedImageError

from bridge_2d3d_contracts import validate_receipt
from compose_atlas import clear_transparent_rgb, paste_centered
from profile_spec import validate_profile


def assemble_atlas(request, receipt, profile, available_clips, cells):
    """Validate the bridge documents and frame bytes, then return an RGBA atlas."""
    validate_receipt(receipt, request, profile, available_clips)
    profile = validate_profile(profile)
    expected = {(row['state'], frame['index']): frame['sha256']
                for row in receipt['rows'] for frame in row['frames']}
    if set(cells) != set(expected):
        raise ValueError('supplied cells differ from receipt')
    verified_cells = {}
    for key, digest in expected.items():
        data = cells[key]
        if not isinstance(data, bytes) or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'cell digest differs for {key!r}')
        verified_cells[key] = data

    layout = profile['layout']
    size = (layout['cell_width'], layout['cell_height'])
    atlas = Image.new('RGBA', (layout['width'], layout['height']), (0, 0, 0, 0))
    for row_index, state in enumerate(profile['states']):
        for index in range(state['frames']):
            try:
                with Image.open(io.BytesIO(verified_cells[(state['id'], index)])) as image:
                    if image.format != 'PNG':
                        raise ValueError('cell must be a PNG')
                    if image.size != size:
                        raise ValueError(f'cell dimensions must be {size}; got {image.size}')
                    paste_centered(atlas, image, row_index, index, profile)
            except (UnidentifiedImageError, OSError, SyntaxError) as exc:
                raise ValueError(f'invalid PNG cell {(state["id"], index)!r}') from exc
    return clear_transparent_rgb(atlas)
