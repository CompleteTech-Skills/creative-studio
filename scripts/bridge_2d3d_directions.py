"""Pack supplied turntable PNG cells into a deterministic directional sheet.

This consumes rendered cells and frame metadata; it does not render or alter
the fixed Codex atlas route. Cell keys are ``(clip, frame, direction)``.
"""
from __future__ import annotations

import io
import math

from PIL import Image, UnidentifiedImageError

MAX_SHEET_EDGE = 16384


def _close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-7)


def pack_directional_sheet(frame_result, clips, cells, frame_metadata):
    """Return ``(RGBA sheet, index)`` after validating and packing all cells.

    ``clips`` maps clip IDs to positive frame counts. ``cells`` and
    ``frame_metadata`` use identical ``(clip_id, frame_index, direction)``
    keys. Metadata supplies ``pixels_per_unit``, ``cell_size``, ``view_order``
    and ``pivot_world``; optional ``pivot_px`` is independently checked.
    """
    try:
        views = frame_result['views']
        width, height = frame_result['cell_size']
        scale = frame_result['pixels_per_unit']
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('invalid frame_turntable result') from exc
    if (type(width) is not int or type(height) is not int or width < 1 or height < 1
            or width > MAX_SHEET_EDGE or height > MAX_SHEET_EDGE
            or isinstance(scale, bool) or not isinstance(scale, (int, float))
            or not math.isfinite(scale) or scale <= 0):
        raise ValueError('invalid frame dimensions or scale')
    directions = [v.get('direction') for v in views]
    if len(directions) not in (4, 8) or len(set(directions)) != len(directions):
        raise ValueError('frame views must contain four or eight unique directions')
    if not isinstance(clips, dict) or not clips or any(type(n) is not int or n < 1 for n in clips.values()):
        raise ValueError('clips must map IDs to positive frame counts')
    expected = {(clip, index, direction) for clip, count in clips.items()
                for index in range(count) for direction in directions}
    if set(cells) != expected or set(frame_metadata) != expected:
        raise ValueError('directional cell or metadata inventory differs')
    sheet_w, sheet_h = len(directions) * width, sum(clips.values()) * height
    if sheet_w > MAX_SHEET_EDGE or sheet_h > MAX_SHEET_EDGE:
        raise ValueError('directional sheet is oversized')

    verified = {}
    for key in expected:
        meta = frame_metadata[key]
        if (meta.get('view_order') != directions or tuple(meta.get('cell_size', ())) != (width, height)
                or not _close(meta.get('pixels_per_unit', math.nan), scale)
                or type(meta.get('fixture_status')) is not bool):
            raise ValueError('cell frame metadata differs from shared turntable framing')
        data = cells[key]
        if not isinstance(data, bytes):
            raise ValueError('directional cells must be PNG bytes')
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                if image.format != 'PNG' or image.size != (width, height):
                    raise ValueError('directional PNG dimensions differ from frame metadata')
                verified[key] = image.convert('RGBA').copy()
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise ValueError('invalid directional PNG cell') from exc

    sheet = Image.new('RGBA', (sheet_w, sheet_h), (0, 0, 0, 0))
    entries = []
    row = 0
    for clip in clips:
        for frame in range(clips[clip]):
            for col, view in enumerate(views):
                key = (clip, frame, view['direction'])
                x, y = col * width, row * height
                sheet.paste(verified[key], (x, y))
                meta = frame_metadata[key]
                matrix = view['world_to_camera']
                pivot = meta.get('pivot_world')
                if not isinstance(pivot, (tuple, list)) or len(pivot) != 3 or any(
                        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in pivot):
                    raise ValueError('pivot_world must be a finite XYZ triple')
                camera_x = sum(matrix[0][i] * pivot[i] for i in range(3)) + matrix[0][3]
                camera_y = sum(matrix[1][i] * pivot[i] for i in range(3)) + matrix[1][3]
                projected = [width / 2 + camera_x * scale, height / 2 - camera_y * scale]
                supplied = meta.get('pivot_px')
                if supplied is not None and (not isinstance(supplied, (tuple, list)) or len(supplied) != 2
                        or any(not _close(a, b) for a, b in zip(supplied, projected))):
                    raise ValueError('supplied projected pivot differs from independent projection')
                entries.append({'clip': clip, 'frame': frame, 'direction': view['direction'],
                    'rect': [x, y, width, height], 'pivot_px': projected,
                    'cell_size': [width, height], 'fixture_status': meta.get('fixture_status')})
            row += 1
    # Reopen the completed sheet and verify every rectangle against its source.
    output = io.BytesIO()
    sheet.save(output, format='PNG', optimize=False, compress_level=9)
    with Image.open(io.BytesIO(output.getvalue())) as reopened:
        reopened.load()
        if reopened.size != (sheet_w, sheet_h):
            raise ValueError('packed sheet failed reopen validation')
        for entry in entries:
            x, y, w, h = entry['rect']
            key = (entry['clip'], entry['frame'], entry['direction'])
            if reopened.crop((x, y, x + w, y + h)).tobytes() != verified[key].tobytes():
                raise ValueError('packed rectangle failed reopen validation')
    return sheet, {'directions': directions, 'clips': list(clips), 'frames': entries,
                   'cell_size': [width, height], 'pixels_per_unit': scale}
