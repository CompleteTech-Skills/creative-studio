"""Create inspected stills and a bounded contact sheet from silent frame sources."""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps

import silent_video
from production_render import fps_fraction

MAX_SHEET_FRAMES = 120
MAX_SHEET_PIXELS = 8_000_000
THUMBNAIL_WIDTH = 240
THUMBNAIL_HEIGHT = 150
CELL_WIDTH = 260
CELL_HEIGHT = 184
COLUMNS = 4


def _time_label(index: int, fps: Fraction) -> str:
    value = Fraction(index * fps.denominator, fps.numerator)
    return f'{value.numerator} s' if value.denominator == 1 else f'{value.numerator}/{value.denominator} s'


def _checked_image(source, root, index):
    frame = source['frames'][index]
    data = silent_video._read_frame(root, frame['path'], index=index)
    if len(data) != frame['bytes'] or hashlib.sha256(data).hexdigest() != frame['sha256']:
        raise ValueError(f'source frame changed or has a stale hash at index {index}')
    try:
        return silent_video._source_image(data, index, (source['width'], source['height']))
    except (OSError, ValueError) as exc:
        raise ValueError(f'source frame failed image admission at index {index}') from exc


def generate_stills(source, root, destination, *, poster_index=0,
                    shot_boundary_indices=(), max_sheet_frames=MAX_SHEET_FRAMES):
    """Write a real poster and ordered thumbnail sheet into a new directory.

    With no shot boundaries the sheet includes every source frame. Supplying
    boundaries limits it to those exact source indices. The poster is always
    the explicitly selected source frame and is not resized.
    """
    silent_video.validate_source(source)
    count = len(source['frames'])
    if type(poster_index) is not int or not 0 <= poster_index < count:
        raise ValueError('poster index must identify an existing source frame')
    if type(max_sheet_frames) is not int or not 1 <= max_sheet_frames <= MAX_SHEET_FRAMES:
        raise ValueError(f'max_sheet_frames must be between 1 and {MAX_SHEET_FRAMES}')
    try:
        boundaries = tuple(shot_boundary_indices)
    except TypeError as exc:
        raise ValueError('shot boundary indices must be an ordered sequence') from exc
    if any(type(index) is not int or not 0 <= index < count for index in boundaries):
        raise ValueError('shot boundary index must identify an existing source frame')
    if len(set(boundaries)) != len(boundaries):
        raise ValueError('shot boundary indices must be unique')
    if tuple(sorted(boundaries)) != boundaries:
        raise ValueError('shot boundary indices must be in source order')
    sheet_indices = boundaries if boundaries else tuple(range(count))
    if len(sheet_indices) > max_sheet_frames:
        raise ValueError('thumbnail sheet exceeds its frame limit')
    rows = (len(sheet_indices) + COLUMNS - 1) // COLUMNS
    columns = min(COLUMNS, len(sheet_indices))
    sheet_width, sheet_height = columns * CELL_WIDTH, rows * CELL_HEIGHT
    if sheet_width * sheet_height > MAX_SHEET_PIXELS:
        raise ValueError('thumbnail sheet exceeds its pixel limit')

    fps = fps_fraction(source['fps'])
    labels = [{'index': index, 'time': _time_label(index, fps)} for index in sheet_indices]
    target = Path(destination)
    try:
        target.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise ValueError('destination must be a fresh directory') from exc

    try:
        with _checked_image(source, root, poster_index) as poster:
            poster.save(target / 'poster.png', format='PNG')

        sheet = Image.new('RGB', (sheet_width, sheet_height), (24, 24, 28))
        try:
            draw = ImageDraw.Draw(sheet)
            font = ImageFont.load_default()
            for position, label in enumerate(labels):
                index = label['index']
                with _checked_image(source, root, index) as source_image:
                    image = ImageOps.contain(source_image, (THUMBNAIL_WIDTH, THUMBNAIL_HEIGHT),
                                             method=Image.Resampling.LANCZOS)
                    try:
                        x = (position % COLUMNS) * CELL_WIDTH
                        y = (position // COLUMNS) * CELL_HEIGHT
                        sheet.paste(image, (x + (THUMBNAIL_WIDTH-image.width)//2 + 10,
                                            y + (THUMBNAIL_HEIGHT-image.height)//2 + 4))
                        draw.text((x + 8, y + 158), f"Frame {index} · {label['time']}",
                                  fill=(245, 245, 245), font=font)
                    finally:
                        image.close()
            sheet.save(target / 'contact-sheet.png', format='PNG')
        finally:
            sheet.close()
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return {'poster': 'poster.png', 'sheet': 'contact-sheet.png',
            'frame_count': len(sheet_indices), 'labels': labels}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path,
                        help='JSON silent-frame-source document')
    parser.add_argument('--root', required=True, type=Path,
                        help='directory containing the admitted frame paths')
    parser.add_argument('--destination', required=True, type=Path,
                        help='new directory for poster.png and contact-sheet.png')
    parser.add_argument('--poster-index', type=int, default=0)
    parser.add_argument('--shot-boundary-indices', default='',
                        help='comma-separated source frame indices for sheet thumbnails')
    parser.add_argument('--max-sheet-frames', type=int, default=MAX_SHEET_FRAMES)
    args = parser.parse_args(argv)
    try:
        raw = args.source.read_bytes()
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError('source manifest exceeds its byte limit')
        source = json.loads(raw)
        boundaries = (() if not args.shot_boundary_indices else
                      tuple(int(item) for item in args.shot_boundary_indices.split(',')))
        result = generate_stills(source, args.root, args.destination,
                                 poster_index=args.poster_index,
                                 shot_boundary_indices=boundaries,
                                 max_sheet_frames=args.max_sheet_frames)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f'silent-video-stills: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
