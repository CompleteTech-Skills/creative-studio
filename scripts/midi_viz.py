"""Render native MIDI sequence records as bounded SVG or Pillow PNG piano rolls.

render_svg returns XML text; render_png returns PNG bytes. Both validate the
record, ignore controllers and programs, and use the same integer pixel layout.
A one-tick note remains visible even when the time scale is narrower than a pixel.
The fixed track palette repeats after eight tracks; velocity blends toward white
while retaining at least a quarter of the track color.
"""
from collections import Counter
from html import escape
from heapq import heappop, heappush
from io import BytesIO
from itertools import islice

from midi_contracts import SEQUENCE, bar_starts, validate_contract

PALETTE = ('#2855a6', '#c54040', '#26805e', '#a35c13',
           '#7a49a5', '#167d89', '#a6346d', '#626b26')
MAX_BARS = 10000
MAX_DRAW_AREA = 32000000
LEFT, RIGHT, TOP, ROW = 48, 16, 24, 14
LEGEND_ROW = 18
LABEL_OFFSET = 18


def _text(value):
    # XML 1.0 excludes these two noncharacters even though the contract permits them.
    return ''.join('\ufffd' if ord(c) in (0xfffe, 0xffff) else c for c in value)


def _legend(tracks, width, top):
    # Use the first track color to illustrate the shading applied to every track.
    for x, velocity in ((LEFT, 1), (LEFT + 92, 127)):
        yield 'velocity', x, top, _shade(PALETTE[0], velocity), f'Velocity {velocity}'

    # Reserve one em per character and a margin without requiring Pillow for SVG.
    capacity = (width - LEFT - LABEL_OFFSET - 8) // 11
    names = [' '.join(_text(track['name'] or '').split()) for track in tracks]
    counts = Counter(names)
    ids = {track['id'] for track in tracks}
    for number, (track, name) in enumerate(zip(tracks, names), 1):
        key = track['id']
        # Pillow's default font can show different Unicode names as identical boxes.
        label = name if name.isascii() else f'{key} {name}'
        if not name or counts[name] > 1 or name in ids or name.startswith('#') or len(label) > capacity:
            label = key
        if len(label) > capacity:
            # A one-based track number stays unique even for identical ID suffixes.
            prefix = f'#{number} ...'
            label = prefix + key[-(capacity - len(prefix)):]
        yield 'legend', LEFT, top + number * LEGEND_ROW, PALETTE[(number - 1) % len(PALETTE)], label


def _shade(color, velocity):
    rgb = bytes.fromhex(color[1:])
    strength = 32 + (velocity - 1) * 95 // 126
    return '#' + ''.join(f'{255 - (255 - component) * strength // 127:02x}' for component in rgb)


def _layout(sequence, width):
    if type(width) is not int or not 256 <= width <= 4096:
        raise ValueError('width must be an integer from 256 to 4096')
    validate_contract(sequence)
    if sequence['kind'] != SEQUENCE:
        raise ValueError('expected a MIDI sequence record')
    tracks = sequence['tracks']
    pitches = [note['pitch'] for track in tracks for note in track['notes']]
    low, high = (min(pitches), max(pitches)) if pitches else (60, 72)
    bars = list(islice(bar_starts(sequence), MAX_BARS + 1))
    if len(bars) > MAX_BARS:
        raise ValueError('too many measure lines')
    span = width - LEFT - RIGHT
    length = sequence['length_ticks']
    def x(tick):
        return LEFT + (tick * span * 2 + length) // (2 * length)

    # Allocate lanes using pixel intervals, including collisions introduced by rounding.
    # This also keeps adjacent one-tick notes visible when they land on one pixel.
    notes = []
    by_pitch = {pitch: [] for pitch in range(low, high + 1)}
    for index, track in enumerate(tracks):
        for note in track['notes']:
            start = min(x(note['tick']), LEFT + span - 1)
            end = max(start + 1, x(note['tick'] + note['duration_ticks']))
            entry = [start, end, 0, _shade(PALETTE[index % len(PALETTE)], note['velocity']),
                     track['id'], note]
            notes.append(entry)
            by_pitch[note['pitch']].append(entry)
    lane_counts = {}
    for pitch, entries in by_pitch.items():
        active, free = [], []
        lane_ends = []
        for entry in sorted(entries, key=lambda item: item[0]):
            while active and active[0][0] <= entry[0]:
                _, lane = heappop(active)
                heappush(free, lane)
            if free:
                lane = heappop(free)
            else:
                lane = len(lane_ends)
                lane_ends.append(None)
            entry[2] = lane
            entry.append(lane_ends[lane] == entry[0])
            lane_ends[lane] = entry[1]
            heappush(active, (entry[1], lane))
        lane_counts[pitch] = max(1, len(lane_ends))
    grid_height = sum(count * ROW for count in lane_counts.values())
    legend_top = TOP + grid_height + 14
    height = legend_top + (1 + len(tracks)) * LEGEND_ROW + 8
    if height > 4096 or width * height > 12000000:
        raise ValueError('image dimensions exceed the drawing limit')
    offsets = {}
    y = TOP
    for pitch in range(high, low - 1, -1):
        offsets[pitch] = y
        y += lane_counts[pitch] * ROW
    area = len(bars) * grid_height
    if area > MAX_DRAW_AREA:
        raise ValueError('drawing work exceeds the limit')
    onsets = []
    for entry in notes:
        touching = entry.pop()
        start, end, lane, _, _, note = entry
        entry[1] = offsets[note['pitch']] + lane * ROW + 1
        entry[2] = end - start
        entry.insert(3, ROW - 2)
        if touching:
            # Alternate half-height edges so even consecutive one-pixel notes
            # have distinct attacks and keep their track and velocity color.
            h = entry[3] // 2
            onsets.append((start, entry[1] + (start % 2) * h, h))
            area += h
        area += entry[2] * entry[3]
        if area > MAX_DRAW_AREA:
            raise ValueError('drawing work exceeds the limit')
    return dict(width=width, height=height, low=low, high=high, grid_height=grid_height,
                offsets=offsets, bars=[(tick, x(tick)) for tick in bars], notes=notes,
                legend=list(_legend(tracks, width, legend_top)), onsets=onsets)


def render_svg(sequence, width=1000):
    """Return an XML-clean SVG for a validated native sequence."""
    layout = _layout(sequence, width)
    height = layout['height']
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}">',
           f'<rect width="{width}" height="{height}" fill="#ffffff"/>']
    for pitch in range(layout['high'], layout['low'] - 1, -1):
        y = layout['offsets'][pitch]
        out.append(f'<line x1="{LEFT}" y1="{y}" x2="{width - RIGHT}" y2="{y}" stroke="#dddddd"/>')
        out.append(f'<text x="4" y="{y + 11}" font-size="10">{pitch}</text>')
    for tick, x in layout['bars']:
        out.append(f'<line class="bar" data-tick="{tick}" x1="{x}" y1="{TOP}" x2="{x}" '
                   f'y2="{TOP + layout["grid_height"]}" stroke="#777777"/>')
    for x, y, w, h, color, track_id, note in layout['notes']:
        out.append(f'<rect class="note" data-track="{escape(track_id, quote=True)}" '
                   f'data-pitch="{note["pitch"]}" data-velocity="{note["velocity"]}" '
                   f'x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
    for x, y, h in layout['onsets']:
        out.append(f'<rect class="onset" x="{x}" y="{y}" width="1" height="{h}" fill="#000000"/>')
    for kind, x, y, color, label in layout['legend']:
        out.append(f'<rect class="{kind}" x="{x}" y="{y}" width="12" height="12" '
                   f'fill="{color}"/>')
        out.append(f'<text x="{x + LABEL_OFFSET}" y="{y + 11}" font-family="monospace" font-size="11">{escape(label)}</text>')
    out.append('</svg>')
    return '\n'.join(out)


def render_png(sequence, width=1000):
    """Return deterministic PNG bytes using the same pixel geometry as render_svg."""
    from PIL import Image, ImageDraw

    layout = _layout(sequence, width)
    image = Image.new('RGB', (width, layout['height']), 'white')
    draw = ImageDraw.Draw(image)
    for pitch in range(layout['high'], layout['low'] - 1, -1):
        y = layout['offsets'][pitch]
        draw.line((LEFT, y, width - RIGHT, y), fill='#dddddd')
        draw.text((4, y), str(pitch), fill='black')
    for _, x in layout['bars']:
        draw.line((x, TOP, x, TOP + layout['grid_height']), fill='#777777')
    for x, y, w, h, color, _, _ in layout['notes']:
        draw.rectangle((x, y, x + w - 1, y + h - 1), fill=color)
    for x, y, h in layout['onsets']:
        draw.line((x, y, x, y + h - 1), fill='black')
    for kind, x, y, color, label in layout['legend']:
        draw.rectangle((x, y, x + 11, y + 11), fill=color)
        position = (x + LABEL_OFFSET, y)
        try:
            draw.text(position, label, fill='black')
        except UnicodeEncodeError:
            # Only non-ASCII names can fail with Pillow's Latin-1 bitmap font.
            # _legend prefixes those names with the full, width-checked ASCII ID.
            draw.text(position, label.partition(' ')[0], fill='black')
    output = BytesIO()
    image.save(output, format='PNG')
    return output.getvalue()
