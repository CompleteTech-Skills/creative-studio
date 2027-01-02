#!/usr/bin/env python3
"""Read-only timing charts for production and animation records.

See references/storyboard-dopesheet.md for supported inputs and clock domains.
"""
import argparse
import hashlib
import heapq
import html
import json
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

MAX_MANIFEST_BYTES = 16 * 1024 * 1024
PLOT_WIDTH = 1200
LEFT = 220
TICK_INTERVALS = 10
CHAR_WIDTH = 8
ROW = 34
DIAMOND_RADIUS = 6
MIN_SPAN_WIDTH = 2 * DIAMOND_RADIUS
CUT_WIDTH = 2
MAX_LANES = 512
MAX_MARKS = 50000
SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)


def number(value):
    return Fraction(str(value))


def rate(value):
    result = (Fraction(value['numerator'], value['denominator']) if isinstance(value, dict)
              else number(value))
    if result <= 0:
        raise ValueError('Frame rate must be positive')
    return result


def show(value):
    return str(value)


@dataclass
class Mark:
    kind: str
    start: Fraction
    end: Fraction | None = None
    label: str = ''


@dataclass
class Lane:
    label: str
    marks: list = field(default_factory=list)
    budget: list = field(default_factory=lambda: [0])
    _seen_keys: set = field(default_factory=set, init=False, repr=False)

    def __post_init__(self):
        self._seen_keys = {(m.start, m.label) for m in self.marks if m.kind == 'key' and m.end is None}


@dataclass
class Chart:
    lanes: list = field(default_factory=list)
    end: Fraction = Fraction(0)
    budget: list = field(default_factory=lambda: [0])
    _by_key: dict = field(default_factory=dict, init=False, repr=False)

    def lane(self, label, role=''):
        key = (role, label)
        if key in self._by_key:
            return self._by_key[key]
        if len(self.lanes) >= MAX_LANES:
            raise ValueError('Too many chart lanes')
        # Built-in lanes may be created after a user ID with the same name.
        if role and (label in ('Camera', 'Cuts', 'Events', 'Contacts')
                     or any(existing.label == label for existing in self.lanes)):
            label = f'{role}: {label}'
        lane = Lane(str(label), budget=self.budget)
        self._by_key[key] = lane
        self.lanes.append(lane)
        return lane


def add(lane, kind, start, end=None, label=''):
    start = number(start)
    end = number(end) if end is not None else None
    if start < 0 or (end is not None and end < start):
        raise ValueError('Invalid chart interval')
    label = str(label)
    key_token = (start, label) if kind == 'key' and end is None else None
    if key_token is not None and key_token in lane._seen_keys:
        return
    if lane.budget[0] >= MAX_MARKS:
        raise ValueError('Too many chart marks')
    if key_token is not None:
        lane._seen_keys.add(key_token)
    lane.budget[0] += 1
    lane.marks.append(Mark(kind, start, end, label))


def keys(node):
    """Walk production component/root track maps without interpreting values."""
    if isinstance(node, dict):
        if isinstance(node.get('keys'), list):
            for key in node['keys']:
                yield key['frame']
        else:
            for child in node.values():
                yield from keys(child)


def key_frames(*nodes):
    return sorted({number(frame) for node in nodes for frame in keys(node)})


def retained_frame(clip, elapsed):
    """Sample the pose at the placement boundary as in evaluate_clip."""
    duration = clip['duration_frames']
    if clip.get('mode') == 'loop':
        return elapsed % duration
    if clip.get('mode') == 'hold' or (elapsed >= duration and clip.get('completion') == 'return-to-start'):
        return 0
    return min(elapsed, duration - 1)


def placed_intervals(records, base, end, clip, frozen_frame=None):
    """Map local spans to one pass of a placement or its frozen gap."""
    mode = clip.get('mode')
    if mode == 'hold':
        frozen_frame = 0
    if frozen_frame is not None:
        for record in records:
            if record['start_frame'] <= frozen_frame < record['end_frame']:
                yield record, base, end
        return
    boundary = base + clip['duration_frames']
    limit = min(boundary, end)
    completion = clip.get('completion') if mode == 'once' and boundary < end else None
    for record in records:
        first, stop = record['start_frame'], record['end_frame']
        start = base + first
        finish = min(base + stop, limit)
        # Exit changes visibility but keeps sampling the last pose.
        returns = completion == 'return-to-start' and first == 0
        if finish == boundary and (completion in ('hold', 'exit') or returns):
            finish = end
        if start < finish:
            yield record, start, finish
        if returns and finish < boundary:
            yield record, boundary, end


def visible_spans(start, end, changes):
    """Intersect a drawing with the instance's step track in chart frames."""
    index = bisect_right(changes, start, key=lambda change: change[0])
    visible = not index or changes[index - 1][1]
    while index < len(changes) and changes[index][0] < end:
        frame, value = changes[index]
        if value != visible:
            if visible:
                yield start, frame
            start, visible = frame, value
        index += 1
    if visible:
        yield start, end


def add_pose_spans(lane, clip, base, end, visibility, frozen_frame=None):
    """Apply actor visibility only to drawings, including between placements."""
    for contact, start, stop in placed_intervals(clip.get('contacts', []), base, end, clip, frozen_frame):
        label = ' / '.join(contact[k] for k in ('kind', 'component', 'anchor', 'target') if k in contact)
        add(lane, 'contact', start, stop, label or 'contact')
    for drawing, start, stop in placed_intervals(clip.get('full_frames', []), base, end, clip, frozen_frame):
        for left, right in visible_spans(start, stop, visibility):
            add(lane, 'full_frame', left, right, drawing['image']['path'])


def from_production(scenes, clips=()):
    chart = Chart()
    lookup = {str(c['id']) + '@' + str(c['version']): c for c in clips}
    origin = 0
    shots = [shot for scene in scenes for shot in scene['shots']]
    for index, shot in enumerate(shots):
        if index:
            add(chart.lane('Cuts'), 'cut', origin, label=shot['id'])
        for instance in shot.get('instances', []):
            lane = chart.lane(instance['id'], 'Instance')
            tracks = instance.get('tracks', {})
            for frame in key_frames(tracks):
                add(lane, 'key', origin + frame, label='instance key')
            visibility = [(origin + key['frame'], key['value'])
                          for key in tracks.get('root', {}).get('visible', {}).get('keys', [])]
            placements = instance.get('clips', [])
            for i, placement in enumerate(placements):
                start, end = placement['start_frame'], placement['end_frame']
                placement_start = origin + start
                add(lane, 'clip', placement_start, origin + end, placement['clip'])
                transition = placement.get('transition', {})
                if transition.get('kind') == 'cut':
                    add(lane, 'cut', placement_start, label=placement['clip'])
                elif transition.get('kind') == 'interpolate':
                    add(lane, 'interpolate', placement_start, placement_start + transition['frames'],
                        placement['clip'])
                clip = lookup.get(placement['clip'])
                if not clip:
                    continue
                duration = clip['duration_frames']
                if duration <= 0:
                    raise ValueError('Clip duration must be positive')
                clip_keys = key_frames(clip.get('tracks', {}), clip.get('root', {}))
                events = clip.get('events', [])
                if not (clip_keys or clip.get('contacts') or clip.get('full_frames') or events):
                    continue
                loop = clip.get('mode') == 'loop'
                hold = clip.get('mode') == 'hold'
                # An early stop freezes elapsed time before exit can take effect.
                drawing_visibility = visibility
                if not visibility and clip.get('completion') == 'exit' and end - start >= duration:
                    drawing_visibility = [(placement_start + duration, False)]
                if loop and (end - start + duration - 1) // duration > MAX_MARKS:
                    raise ValueError('Too many clip repetitions')
                offsets = range(0, end - start, duration) if loop else (0,)
                for offset in offsets:
                    base = placement_start + offset
                    limit = min(origin + end, base + duration)
                    for frame in clip_keys:
                        if base + frame <= limit and (not hold or frame == 0):
                            add(lane, 'key', base + frame, label='clip key')
                    add_pose_spans(lane, clip, base, origin + end, drawing_visibility)
                    for event in events:
                        if base + event['frame'] < limit and (not hold or event['frame'] == 0):
                            add(lane, event['type'], base + event['frame'], label=event.get('id', ''))
                gap_end = (placements[i + 1]['start_frame'] if i + 1 < len(placements)
                           else shot['duration_frames'])
                if end < gap_end:
                    add_pose_spans(lane, clip, origin + end, origin + gap_end, drawing_visibility,
                                   frozen_frame=retained_frame(clip, end - start))
        for frame in key_frames(shot.get('camera', {})):
            add(chart.lane('Camera'), 'key', origin + frame, label='camera key')
        for prop in shot.get('props', []):
            for frame in key_frames(prop.get('tracks', {})):
                add(chart.lane(prop['id'], 'Prop'), 'key', origin + frame, label='prop key')
            for change in prop.get('ownership', []):
                add(chart.lane(prop['id'], 'Prop'), 'handoff', origin + change['frame'], label=change.get('event', ''))
        for audio in shot.get('audio', []):
            speaker = audio.get('speaker')
            lane = chart.lane(f'Audio: {speaker}' if speaker else 'Audio (no speaker)', 'Audio')
            label = audio['id'] + (f' / speaker {speaker}' if speaker else '')
            start = origin + audio['start_frame']
            add(lane, 'audio', start, start + audio['duration_frames'], label)
            # Mouth endpoints are already in shot frames, even for delayed audio.
            for cue in audio.get('mouth_cues', []):
                add(lane, 'mouth_cue', origin + cue['start_frame'], origin + cue['end_frame'],
                    f"{label} / {cue['shape']}")
        origin += shot['duration_frames']
    chart.end = Fraction(origin)
    return chart


def from_rig_clip(clip, fps=None):
    fps = rate(fps if fps is not None else clip['fps'])
    chart = Chart(end=number(clip['duration']) * fps)
    for track in clip.get('tracks', []):
        lane = chart.lane(str(track['target']) + ' / ' + track['path'], 'Track')
        add(lane, 'clip', 0, chart.end, clip.get('id', 'clip'))
        for time in track.get('times', []):
            add(lane, 'key', number(time) * fps, label='key')
    for event in clip.get('events', []):
        details = ' / '.join(event[k] for k in ('target', 'value') if k in event)
        add(chart.lane('Events'), event['type'], number(event['time']) * fps, label=details)
    for contact in clip.get('contacts', []):
        add(chart.lane('Contacts'), 'contact', number(contact['start']) * fps, number(contact['end']) * fps, contact.get('id', 'contact'))
    return chart


def add_track_keys(lane, track, origin, label):
    for key in track.get('keys', []):
        time = key['time']
        offset = Fraction(time['frame']) + Fraction(time.get('subframe_ticks', 0), 1_000_000)
        add(lane, 'key', origin + offset, label=label)


def from_animation3d_clip(clip):
    chart = Chart(end=number(clip['duration_frames']))
    name = clip.get('name', clip.get('id', 'clip'))
    tracks = clip.get('tracks', [])
    if not tracks:
        add(chart.lane('Clip'), 'clip', 0, chart.end, name)
    for track in tracks:
        lane = chart.lane(track['id'], 'Track')
        add(lane, 'clip', 0, chart.end, name)
        add_track_keys(lane, track, 0, 'key')
    for event in clip.get('events', []):
        add(chart.lane('Events'), event['type'], event['frame'], label=event.get('name', event['type']))
    for contact in clip.get('contacts', []):
        add(chart.lane('Contacts'), 'contact', contact['start_frame'], contact['end_frame'], contact.get('id', 'contact'))
    return chart


def from_animation3d_sequence(sequence):
    chart = Chart(end=number(sequence['total_frames']))
    placements = []
    for index, shot in enumerate(sequence['shots']):
        if 'duration_frames' in shot:
            start = shot['start_frame']
            label = ' / '.join(shot[k] for k in ('id', 'scene_id') if k in shot)
            add(chart.lane('Shots'), 'shot', start, start + shot['duration_frames'], label)
        if index and sequence['shots'][index - 1].get('transition_to_next', {'type': 'cut'})['type'] == 'cut':
            add(chart.lane('Cuts'), 'cut', shot['start_frame'], label=shot['id'])
        for actor, tracks in shot.get('actor_overrides', {}).items():
            for track in tracks:
                if track.get('keys'):
                    label = f"{actor} / Override: {track['id']}"
                    add_track_keys(chart.lane(label, 'Override'), track, shot['start_frame'], label)
        for placement in shot.get('clip_placements', []):
            if placement.get('enabled', True):
                if len(placements) >= MAX_MARKS:
                    raise ValueError('Too many chart marks')
                placements.append(placement)

    # Process spans in time order so a row can be reused as soon as it ends.
    row_ends = {}
    for placement in sorted(placements, key=lambda p: p['start_frame']):
        start = placement['start_frame']
        end = start + placement['duration_frames']
        actor = placement.get('actor_id')
        label = f"Layer: {placement['layer_id']}" if 'layer_id' in placement else ''
        if actor:
            label = f'{actor} / {label}' if label else actor
        ends = row_ends.setdefault(label, [])
        row = next((i for i, stop in enumerate(ends) if stop <= start), len(ends))
        if row == len(ends):
            ends.append(end)
        else:
            ends[row] = end
        lane = chart.lane(label if row == 0 else f'{label} ({row + 1})', 'Placement')
        ref = placement['clip']
        clip_label = ref.get('id', placement.get('id', 'clip')) if isinstance(ref, dict) else ref
        add(lane, 'clip', start, end, clip_label)
        blend_in = placement.get('blend_in_frames', 0)
        blend_out = placement.get('blend_out_frames', 0)
        if blend_in:
            add(lane, 'blend_in', start, start + blend_in, clip_label)
        if blend_out:
            add(lane, 'blend_out', end - blend_out, end, clip_label)
        if 'weight_track' in placement:
            track = placement['weight_track']
            add_track_keys(lane, track, start, f"Weight: {track['id']}")
    for event in sequence.get('markers', []):
        add(chart.lane('Events'), event['type'], event['frame'], label=event.get('name', event['type']))
    return chart


def xml_text(value):
    """Replace code points outside the XML 1.0 Char production."""
    return re.sub(r'[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]', '\ufffd', value)


def allocate_rows(intervals):
    """Reuse the first available row in left-edge order."""
    placed = []
    ends = []
    for start, end, mark in sorted(intervals, key=lambda item: item[0]):
        if ends and ends[0][0] <= start:
            _, row = heapq.heappop(ends)
        else:
            row = len(ends)
        heapq.heappush(ends, (end, row))
        placed.append((mark, row))
    return len(ends), placed


def span_bounds(mark, point_x):
    """Widen short spans within the plot, including at the terminal edge."""
    left = min(point_x(mark.start), LEFT + PLOT_WIDTH - MIN_SPAN_WIDTH)
    return left, max(point_x(mark.end), left + MIN_SPAN_WIDTH)


def layout_lane(lane, point_x):
    """Keep subrows in one toggle group. Points can overlay their clip bar."""
    spans = []
    footprints = []
    seen_keys = set()
    for mark in lane.marks:
        if mark.end is None:
            if mark.kind == 'key':
                token = (mark.start, mark.label)
                if token in seen_keys:
                    continue
                seen_keys.add(token)
            radius = CUT_WIDTH / 2 if mark.kind == 'cut' else DIAMOND_RADIUS
            center = point_x(mark.start)
            footprints.append((center - radius, center + radius, mark))
        else:
            spans.append((*span_bounds(mark, point_x), mark))

    bar_rows, bars = allocate_rows(spans)
    point_rows, points = allocate_rows(footprints)
    # A diamond can obscure most of a short bar or a thin interval.
    if any(mark.kind != 'clip' or right - left <= MIN_SPAN_WIDTH
           for left, right, mark in spans):
        points = [(mark, row + bar_rows) for mark, row in points]
        point_rows += bar_rows
    return max(1, bar_rows, point_rows), bars + points


def fitted_text(parent, attrs, visible, full):
    """Fix the advance even when the viewer substitutes a different font."""
    label = ET.SubElement(parent, 'text', attrs)
    label.set('textLength', str(len(visible) * CHAR_WIDTH))
    label.set('lengthAdjust', 'spacingAndGlyphs')
    label.text = visible
    ET.SubElement(label, 'title').text = full


def to_svg(chart):
    if len(chart.lanes) > MAX_LANES or sum(len(l.marks) for l in chart.lanes) > MAX_MARKS:
        raise ValueError('Chart exceeds lane or mark limit')
    last_mark = max((m.end if m.end is not None else m.start
                     for lane in chart.lanes for m in lane.marks), default=Fraction(0))
    end = max(chart.end, last_mark) or Fraction(1)

    def x(frame):
        return LEFT + float(frame / end) * PLOT_WIDTH

    def point_x(frame):
        return round(x(frame), 6)

    layouts = [layout_lane(lane, point_x) for lane in chart.lanes]
    rows = sum(count for count, _ in layouts)
    if rows > MAX_LANES:
        raise ValueError('Too many chart rows')
    height = 64 + ROW * rows
    tick_spacing = PLOT_WIDTH // TICK_INTERVALS
    width = LEFT + PLOT_WIDTH + tick_spacing // 2
    root = ET.Element('{' + SVG + '}svg', {'width': str(width), 'height': str(height),
                                          'viewBox': f'0 0 {width} {height}', 'role': 'img'})
    ET.SubElement(root, 'title').text = 'Read-only timing chart'
    ET.SubElement(root, 'style').text = (
        '.lane-label,.tick{font:12px monospace;fill:#202735}.clip,.shot{fill:#729ccc}'
        '.interpolate,.blend_in{fill:#397448}.blend_out{fill:#b55521}'
        '.contact{fill:#e0a04c}.full_frame{fill:#278477}.audio{fill:#6355a5}.mouth_cue{fill:#bc5068}'
        '.key{fill:#242f45}.cut{stroke:#b44;stroke-width:%d}.event{fill:#a64c79}' % CUT_WIDTH)
    def fmt(value):
        return f'{value:.6f}'.rstrip('0').rstrip('.')
    for i in range(TICK_INTERVALS + 1):
        frame = end * i / TICK_INTERVALS
        exact = show(frame)
        visible = exact if len(exact) * CHAR_WIDTH < tick_spacing else f'≈{float(frame):.7g}'
        fitted_text(root, {'class': 'tick', 'x': fmt(x(frame)), 'y': '20', 'text-anchor': 'middle'},
                    visible, exact)
    # Leave room for point markers centered on frame zero.
    capacity = (LEFT - DIAMOND_RADIUS - 10) // CHAR_WIDTH
    side = (capacity - 1) // 2
    top = 48
    for index, lane in enumerate(chart.lanes):
        count, marks = layouts[index]
        group = ET.SubElement(root, 'g', {'class': 'lane', 'data-lane': str(index)})
        name = xml_text(lane.label)
        visible = name if len(name) <= capacity else name[:side] + '…' + name[-side:]
        fitted_text(group, {'class': 'lane-label', 'x': '5', 'y': str(top + 5)}, visible, name)
        for row in range(count):
            y = top + row * ROW
            ET.SubElement(group, 'line', {'x1': str(LEFT), 'x2': str(LEFT + PLOT_WIDTH),
                                          'y1': str(y), 'y2': str(y), 'stroke': '#ddd'})
        for mark, row in marks:
            y = top + row * ROW
            attrs = {'data-kind': xml_text(mark.kind), 'data-frame': show(mark.start)}
            if mark.end is not None:
                attrs['data-end'] = show(mark.end)
            if mark.end is not None:
                left, right = span_bounds(mark, point_x)
                half_height = 8 if mark.kind in ('clip', 'shot') else 3
                attrs.update({'class': mark.kind, 'x': fmt(left), 'y': str(y - half_height),
                              'width': fmt(right - left), 'height': str(2 * half_height)})
                if mark.kind in ('shot', 'full_frame', 'audio', 'mouth_cue'):
                    attrs['rx'] = '3'  # Keep adjacent spans visually distinct.
                element = ET.SubElement(group, 'rect', attrs)
            elif mark.kind == 'cut':
                px = point_x(mark.start)
                attrs.update({'class': 'cut', 'x1': fmt(px), 'x2': fmt(px), 'y1': str(y - 12), 'y2': str(y + 12)})
                element = ET.SubElement(group, 'line', attrs)
            else:
                px = point_x(mark.start)
                r = DIAMOND_RADIUS
                attrs.update({'class': 'key' if mark.kind == 'key' else 'event', 'points': f'{fmt(px)},{y-r} {fmt(px+r)},{y} {fmt(px)},{y+r} {fmt(px-r)},{y}'})
                element = ET.SubElement(group, 'polygon', attrs)
            interval = show(mark.start)
            if mark.end is not None:
                interval += f'–{show(mark.end)}'
            ET.SubElement(element, 'title').text = xml_text(f'{mark.kind}: {mark.label} ({interval})')
        top += count * ROW
    return ET.tostring(root, encoding='unicode')


def to_html(chart):
    options = ''.join(f'<label><input type="checkbox" checked data-lane="{i}"> {html.escape(xml_text(lane.label))}</label> ' for i, lane in enumerate(chart.lanes))
    return ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Timing chart</title>'
            '<style>body{font:14px sans-serif;margin:1em}label{display:inline-block;margin:.3em} .chart{overflow:auto}</style>'
            '<h1>Timing chart</h1><p>Hover over a mark for its details. Toggle lanes below.</p>'
            f'<div>{options}</div><div class="chart">{to_svg(chart)}</div>'
            '<script>document.querySelectorAll("input[data-lane]").forEach(function(c){c.addEventListener("change",function(){document.querySelector("g[data-lane=\\""+c.dataset.lane+"\\"]").style.display=c.checked?"":"none"})})</script></html>')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'), parse_float=Fraction)


def read_ref(base, record):
    from rig_errors import open_payload

    name = record['path']
    if not isinstance(name, str) or not 0 < len(name) <= 1024:
        raise ValueError('Expected a portable manifest path of at most 1024 characters')
    # Use the standard-library payload reader so charts do not require Pillow.
    with open_payload(base.resolve(), name) as (stream, info):
        if info.st_size > MAX_MANIFEST_BYTES:
            raise ValueError('Manifest exceeds 16 MiB')
        data = stream.read(MAX_MANIFEST_BYTES + 1)
        if len(data) != info.st_size:
            raise ValueError('Manifest size changed while reading')
    if 'sha256' in record and hashlib.sha256(data).hexdigest() != record['sha256']:
        raise ValueError('Reference hash mismatch')
    return json.loads(data.decode('utf-8'), parse_float=Fraction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='project, scene, rig clip, Animation3D clip or sequence JSON')
    parser.add_argument('--format', choices=('production-project', 'production-scene', 'production-clip', 'rig-clip', 'animation3d-clip', 'animation3d-sequence'), required=True)
    parser.add_argument('--svg', type=Path, required=True)
    parser.add_argument('--html', type=Path, required=True)
    args = parser.parse_args()
    if args.format.startswith('production-'):
        data = read_ref(args.input.parent, {'path': args.input.name})
    else:
        data = read_json(args.input)
    if args.format == 'production-project':
        scenes = [read_ref(args.input.parent, ref) for ref in data['scenes']]
        clips = [read_ref(args.input.parent, ref) for ref in data['clips']]
        chart = from_production(scenes, clips)
    elif args.format == 'production-scene':
        chart = from_production([data])
    elif args.format == 'production-clip':
        # Inspect one pass of the authored source, even for a fixed-pose hold.
        placement = {'clip': data['id'] + '@' + data['version'],
                     'start_frame': 0, 'end_frame': data['duration_frames']}
        scene = {'shots': [{'id': data['id'], 'duration_frames': data['duration_frames'],
                            'instances': [{'id': data['id'], 'clips': [placement]}]}]}
        chart = from_production([scene], [dict(data, mode='once')])
    else:
        chart = {'rig-clip': from_rig_clip, 'animation3d-clip': from_animation3d_clip, 'animation3d-sequence': from_animation3d_sequence}[args.format](data)
    svg, page = to_svg(chart), to_html(chart)
    # Reserve both names exclusively before writing either chart.
    try:
        with args.svg.open('x', encoding='utf-8') as svg_file:
            try:
                html_file = args.html.open('x', encoding='utf-8')
            except OSError:
                svg_file.close()
                args.svg.unlink()
                raise
            with html_file:
                svg_file.write(svg)
                html_file.write(page)
    except OSError as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
