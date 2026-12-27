"""Render native MIDI sequence records as bounded SVG or Pillow PNG piano rolls.

render_svg returns XML text; render_png returns PNG bytes. Both validate the
record, ignore controllers and programs, and use the same integer pixel layout.
A one-tick note remains visible even when the time scale is narrower than a pixel.
The fixed track palette repeats after eight tracks; velocity blends toward white.
"""
from html import escape
from io import BytesIO
from itertools import islice

from midi_contracts import SEQUENCE, bar_starts, validate_contract

PALETTE = ('#2855a6', '#c54040', '#26805e', '#a35c13',
           '#7a49a5', '#167d89', '#a6346d', '#626b26')
MAX_BARS = 10000
MAX_DRAW_AREA = 32000000
LEFT, RIGHT, TOP, ROW = 48, 16, 24, 14


def _text(value):
    # XML 1.0 excludes these two noncharacters even though the contract permits them.
    return ''.join('\ufffd' if ord(c) in (0xfffe, 0xffff) else c for c in value)


def _shade(color, velocity):
    rgb = bytes.fromhex(color[1:])
    return '#' + ''.join(f'{255 - (255 - component) * velocity // 127:02x}' for component in rgb)


def _layout(sequence, width):
    if type(width) is not int or not 256 <= width <= 4096:
        raise ValueError('width must be an integer from 256 to 4096')
    validate_contract(sequence)
    if sequence['kind'] != SEQUENCE:
        raise ValueError('expected a MIDI sequence record')
    tracks = sequence['tracks']
    pitches = [note['pitch'] for track in tracks for note in track['notes']]
    low, high = (min(pitches), max(pitches)) if pitches else (60, 72)
    grid_height = (high - low + 1) * ROW
    legend_top = TOP + grid_height + 14
    height = legend_top + len(tracks) * 18 + 8
    if height > 4096 or width * height > 12000000:
        raise ValueError('image dimensions exceed the drawing limit')
    bars = list(islice(bar_starts(sequence), MAX_BARS + 1))
    if len(bars) > MAX_BARS:
        raise ValueError('too many measure lines')
    span = width - LEFT - RIGHT
    length = sequence['length_ticks']
    def x(tick):
        return LEFT + (tick * span * 2 + length) // (2 * length)
    notes = []
    area = len(bars) * grid_height
    for index, track in enumerate(tracks):
        for note in track['notes']:
            start = min(x(note['tick']), LEFT + span - 1)
            end = x(note['tick'] + note['duration_ticks'])
            w = max(1, end - start)
            y = TOP + (high - note['pitch']) * ROW + 1
            h = ROW - 2
            area += w * h
            if area > MAX_DRAW_AREA:
                raise ValueError('drawing work exceeds the limit')
            notes.append((start, y, w, h, _shade(PALETTE[index % len(PALETTE)], note['velocity']),
                          track['id'], note))
    return dict(width=width, height=height, low=low, high=high, grid_height=grid_height,
                legend_top=legend_top, bars=[(tick, x(tick)) for tick in bars], notes=notes,
                tracks=tracks)


def render_svg(sequence, width=1000):
    """Return an XML-clean SVG for a validated native sequence."""
    layout = _layout(sequence, width)
    height = layout['height']
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>']
    for pitch in range(layout['high'], layout['low'] - 1, -1):
        y = TOP + (layout['high'] - pitch) * ROW
        out.append(f'<line x1="{LEFT}" y1="{y}" x2="{width - RIGHT}" y2="{y}" stroke="#dddddd"/>')
        out.append(f'<text x="4" y="{y + 11}" font-size="10">{pitch}</text>')
    for tick, x in layout['bars']:
        out.append(f'<line class="bar" data-tick="{tick}" x1="{x}" y1="{TOP}" x2="{x}" '
                   f'y2="{TOP + layout["grid_height"]}" stroke="#777777"/>')
    for x, y, w, h, color, track_id, note in layout['notes']:
        out.append(f'<rect class="note" data-track="{escape(track_id, quote=True)}" '
                   f'data-pitch="{note["pitch"]}" data-velocity="{note["velocity"]}" '
                   f'x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
    for index, track in enumerate(layout['tracks']):
        y = layout['legend_top'] + index * 18
        label = escape(_text(track['name'] or track['id']))
        out.append(f'<rect class="legend" x="{LEFT}" y="{y}" width="12" height="12" '
                   f'fill="{PALETTE[index % len(PALETTE)]}"/>')
        out.append(f'<text x="{LEFT + 18}" y="{y + 11}" font-size="11">{label}</text>')
    out.append('</svg>')
    return '\n'.join(out)


def render_png(sequence, width=1000):
    """Return deterministic PNG bytes using the same pixel geometry as render_svg."""
    from PIL import Image, ImageDraw

    layout = _layout(sequence, width)
    image = Image.new('RGB', (width, layout['height']), 'white')
    draw = ImageDraw.Draw(image)
    for pitch in range(layout['high'], layout['low'] - 1, -1):
        y = TOP + (layout['high'] - pitch) * ROW
        draw.line((LEFT, y, width - RIGHT, y), fill='#dddddd')
        draw.text((4, y), str(pitch), fill='black')
    for _, x in layout['bars']:
        draw.line((x, TOP, x, TOP + layout['grid_height']), fill='#777777')
    for x, y, w, h, color, _, _ in layout['notes']:
        draw.rectangle((x, y, x + w - 1, y + h - 1), fill=color)
    for index, track in enumerate(layout['tracks']):
        y = layout['legend_top'] + index * 18
        draw.rectangle((LEFT, y, LEFT + 11, y + 11), fill=PALETTE[index % len(PALETTE)])
        draw.text((LEFT + 18, y), _text(track['name'] or track['id']), fill='black')
    output = BytesIO()
    image.save(output, format='PNG')
    return output.getvalue()
