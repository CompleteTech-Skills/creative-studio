#!/usr/bin/env python3
"""Render 2D onion-skin and motion-arc inspection previews from an ordered frame sequence.

Every preview keeps the exact source frame size. Earlier frames are drawn beneath
the inspected frame with a cool tint, later frames with a warm tint, and each step
further away in time is fainter by a fixed factor. The previews are inspection
aids: nothing here reads or writes a delivery atlas, and no measurement below
decides whether a movement is intended.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import uuid

from PIL import Image, ImageDraw

FRAME_SUFFIXES = {'.png': 'PNG', '.webp': 'WEBP'}
MAX_FRAMES = 2048
MAX_GHOSTS = 16
MAX_FRAME_PIXELS = 4096 * 2160
MAX_FRAME_BYTES = 64 * 1024 * 1024
MAX_WORK_BYTES = 512 * 1024 * 1024
MAX_RECEIPT_BYTES = 16 * 1024 * 1024
MAX_POINTS_BYTES = 4 * 1024 * 1024
MAX_COORDINATE = 65536
REPORT_NAME = 'onion-skin.json'
_SPACE_ERRNOS = frozenset(value for name in ('ENOSPC', 'EDQUOT')
                          if (value := getattr(errno, name, None)) is not None)
_WINDOWS_SPACE_ERRORS = frozenset((39, 112))  # ERROR_HANDLE_DISK_FULL, ERROR_DISK_FULL


def _rgb(value, label):
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or any(type(v) is not int or not 0 <= v <= 255 for v in value)):
        raise ValueError(label + ' must contain three integers from 0 to 255')
    return tuple(value)


def _fraction(value, label, *, positive=False):
    if type(value) not in (int, float) or not 0 <= value <= 1 or (positive and value == 0):
        raise ValueError(label + (' must be above 0 and at most 1' if positive else ' must be from 0 to 1'))


@dataclass(frozen=True)
class OnionSkinOptions:
    before_frames: int = 2
    after_frames: int = 2
    opacity: float = 0.5          # Strength of the nearest ghost.
    falloff: float = 0.5          # Each further step multiplies the opacity by this.
    tint_strength: float = 0.75   # 0 keeps the drawing's colors, 1 is a flat tint.
    before_tint: tuple = (0, 150, 255)
    after_tint: tuple = (255, 110, 0)
    loop: bool = False            # Neighbours wrap from the last frame to the first.

    def __post_init__(self):
        for name in ('before_frames', 'after_frames'):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= MAX_GHOSTS:
                raise ValueError(f'{name} must be an integer from 0 to {MAX_GHOSTS}')
        _fraction(self.opacity, 'opacity')
        _fraction(self.falloff, 'falloff', positive=True)
        _fraction(self.tint_strength, 'tint_strength')
        for name in ('before_tint', 'after_tint'):
            object.__setattr__(self, name, _rgb(getattr(self, name), name))
        if type(self.loop) is not bool:
            raise ValueError('loop must be true or false')


def neighbours(index, count, options):
    """Return nearest-first (distance, frame index, 'before' or 'after').

    A frame is listed once. In a short loop one frame can be both an earlier and
    a later neighbour; the nearer role wins, then the one that does not wrap.
    """
    if type(count) is not int or type(index) is not int or not 0 <= index < count:
        raise ValueError('frame index is outside the sequence')
    seen, result = {index}, []
    for distance in range(1, max(options.before_frames, options.after_frames) + 1):
        candidates = []
        for side, limit, target in (('before', options.before_frames, index - distance),
                                    ('after', options.after_frames, index + distance)):
            wraps = not 0 <= target < count
            if distance <= limit and (options.loop or not wraps):
                candidates.append((wraps, target % count, side))
        for wraps, target, side in candidates:
            unwrapped_too = any(other == target and not wrap for wrap, other, _ in candidates)
            if target not in seen and not (wraps and unwrapped_too):
                seen.add(target)
                result.append((distance, target, side))
    return result


def _ghost(image, tint, opacity, strength):
    color = Image.blend(image.convert('RGB'), Image.new('RGB', image.size, tint), strength)
    color.putalpha(image.getchannel('A').point([round(value * opacity) for value in range(256)]))
    return color


def onion_skin(frames, index, options=OnionSkinOptions()):
    """Composite one RGBA preview; `frames` is any indexable, sized RGBA sequence."""
    current = frames[index]
    if current.mode != 'RGBA':
        raise ValueError('onion skin requires RGBA frames')
    canvas = Image.new('RGBA', current.size)
    # Paint the furthest ghost first so the nearest pose stays the clearest.
    for distance, target, side in reversed(neighbours(index, len(frames), options)):
        frame = frames[target]
        if frame.mode != 'RGBA' or frame.size != current.size:
            raise ValueError('onion skin frames must share one RGBA size')
        tint = options.before_tint if side == 'before' else options.after_tint
        opacity = options.opacity * options.falloff ** (distance - 1)
        canvas.alpha_composite(_ghost(frame, tint, opacity, options.tint_strength))
    canvas.alpha_composite(current)
    return canvas


def center_of_mass(image):
    """Alpha-weighted center, or None when the frame has no silhouette to measure.

    Coordinates start at the top-left corner, so pixel (x, y) is centered on
    (x + 0.5, y + 0.5). Empty and fully opaque frames carry no silhouette; the
    canvas center would look like a measurement without being one.
    """
    alpha = image.getchannel('A')
    low, high = alpha.getextrema()
    if high == 0 or low == 255:
        return None
    data, (width, height) = alpha.tobytes(), alpha.size
    rows = [sum(data[y * width:(y + 1) * width]) for y in range(height)]
    columns = [sum(data[x::width]) for x in range(width)]
    total = sum(rows)
    return [sum((x + .5) * value for x, value in enumerate(columns)) / total,
            sum((y + .5) * value for y, value in enumerate(rows)) / total]


def validate_points(points, count):
    if not isinstance(points, (list, tuple)) or len(points) != count:
        raise ValueError(f'motion arc needs exactly one point or null for each of the {count} frames')
    result = []
    for index, point in enumerate(points):
        if point is None:
            result.append(None)
            continue
        if (not isinstance(point, (list, tuple)) or len(point) != 2 or
                any(type(v) not in (int, float) or not abs(v) <= MAX_COORDINATE for v in point)):
            raise ValueError(f'motion arc point {index} must be two finite pixel coordinates within {MAX_COORDINATE}')
        result.append([float(v) for v in point])
    return result


def draw_motion_arc(image, points, index, options=OnionSkinOptions()):
    """Overlay the whole path in place: a dot per frame and a ring on this frame.

    A missing point leaves a gap instead of a straight guess across it.
    """
    points = validate_points(points, len(points))
    if not 0 <= index < len(points):
        raise ValueError('frame index is outside the motion arc')
    overlay = Image.new('RGBA', image.size)
    draw = ImageDraw.Draw(overlay)
    # ImageDraw addresses pixel centers with integers.
    drawn = [None if point is None else (point[0] - .5, point[1] - .5) for point in points]
    short = min(image.size)
    width, radius = max(1, short // 160), max(1, short // 96)
    before, after = (*options.before_tint, 255), (*options.after_tint, 255)

    def dot(point, size, **style):
        draw.ellipse((point[0] - size, point[1] - size, point[0] + size, point[1] + size), **style)

    pairs = [(i, i + 1) for i in range(len(drawn) - 1)]
    if options.loop and len(drawn) > 2:
        pairs.append((len(drawn) - 1, 0))
    for start, end in pairs:
        if drawn[start] is not None and drawn[end] is not None:
            draw.line((drawn[start], drawn[end]), fill=before if start < index else after, width=width)
    for i, point in enumerate(drawn):
        if point is not None and i != index:
            dot(point, radius, fill=before if i < index else after)
    if drawn[index] is not None:
        dot(drawn[index], radius + 2, fill=(255, 255, 255, 255), outline=(20, 20, 20, 255))
    image.alpha_composite(overlay)
    return image


def _read_bounded_input(path, limit, message):
    from asset_library import read_source_bytes
    from rig_errors import RigError
    try:
        return read_source_bytes(path, limit, allow_empty=True)
    except (RigError, OSError, RuntimeError) as exc:
        raise ValueError(message) from exc


def read_points(path):
    data = _read_bounded_input(path, MAX_POINTS_BYTES,
                               'motion arc points must be a stable JSON file of at most 4 MiB')
    try:
        value = json.loads(data.decode('utf-8'))
    except (ValueError, RecursionError) as exc:
        raise ValueError('motion arc points are not valid JSON') from exc
    if not isinstance(value, dict) or set(value) != {'points'}:
        raise ValueError('motion arc file must be an object with only "points"')
    return value['points']


def ordered_frames(folder):
    """Order numbered files by value; `10.png` must not sort before `2.png`."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError('frame folder does not exist')
    numbered = {}
    for path in folder.iterdir():
        if path.suffix.lower() not in FRAME_SUFFIXES:
            continue
        if path.is_symlink():
            raise ValueError(f'{path.name}: frame must not be a symbolic link')
        if not path.is_file():
            continue
        match = re.search(r'([0-9]+)\Z', path.stem)
        if match is None:
            raise ValueError(f'{path.name}: frame file names must end with their frame number')
        number = int(match[1])
        if number in numbered:
            raise ValueError(f'{path.name} and {numbered[number].name} have the same frame number')
        numbered[number] = path
    if not numbered:
        raise ValueError('frame folder contains no numbered PNG or WebP frames')
    first, last = min(numbered), max(numbered)
    if last - first + 1 != len(numbered):
        missing = next(n for n in range(first, last) if n not in numbered)
        raise ValueError(f'frame {missing} is missing; a gap would misreport the spacing')
    return [numbered[n] for n in sorted(numbered)], first


def _webp_size(data):
    """Read the canvas dimensions from the first RIFF chunk Pillow accepts."""
    if data[:4] != b'RIFF' or data[8:12] != b'WEBP':
        return None
    chunk, length = data[12:16], int.from_bytes(data[16:20], 'little')
    header = data[20:20 + min(length, 10)]
    if chunk == b'VP8X' and length == len(header) == 10:
        # The extended header stores the canvas width and height minus one.
        return (1 + int.from_bytes(header[4:7], 'little'),
                1 + int.from_bytes(header[7:10], 'little'))
    if chunk == b'VP8L' and len(header) >= 5 and header[0] == 0x2f:
        # Lossless WebP packs two 14-bit dimensions minus one after its signature.
        packed = int.from_bytes(header[1:5], 'little')
        return (1 + (packed & 0x3fff), 1 + ((packed >> 14) & 0x3fff))
    if chunk == b'VP8 ' and len(header) == 10 and not header[0] & 1 and header[3:6] == b'\x9d\x01\x2a':
        # A lossy keyframe stores two 14-bit dimensions below its scale bits.
        return (int.from_bytes(header[6:8], 'little') & 0x3fff,
                int.from_bytes(header[8:10], 'little') & 0x3fff)
    raise ValueError('not a readable PNG or WebP frame')


class _Frames:
    """Decode on demand, keeping only the frames that one preview can need."""

    def __init__(self, paths, capacity):
        self.paths, self.capacity = list(paths), capacity
        self.hashes, self.size, self.cache = {}, None, OrderedDict()

    def __len__(self):
        return len(self.paths)

    def _check_canvas_size(self, size):
        pixels = size[0] * size[1]
        if pixels > MAX_FRAME_PIXELS:
            raise ValueError('frame exceeds the 4096x2160 pixel bound')
        if pixels * 4 * (self.capacity + 4) > MAX_WORK_BYTES:
            raise ValueError('too many ghosts for this frame size; request fewer before/after frames')

    def __getitem__(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        path = self.paths[index]
        data = _read_bounded_input(path, MAX_FRAME_BYTES,
                                   f'{path.name}: frame must be a stable regular file of at most 64 MiB')
        digest = hashlib.sha256(data).hexdigest()
        if self.hashes.setdefault(index, digest) != digest:
            raise ValueError(f'{path.name}: frame changed while the previews were rendered')
        try:
            # Pillow constructs the WebP decoder during Image.open.
            webp_size = _webp_size(data)
            if webp_size is not None:
                self._check_canvas_size(webp_size)
            with Image.open(io.BytesIO(data), formats=sorted(set(FRAME_SUFFIXES.values()))) as opened:
                size = opened.size
                self._check_canvas_size(size)
                if getattr(opened, 'n_frames', 1) != 1:
                    raise ValueError('animated files are not single frames')
                if self.size not in (None, size):
                    raise ValueError(f'frame is {size[0]}x{size[1]}, not {self.size[0]}x{self.size[1]}')
                image = opened.convert('RGBA')
        except Image.UnidentifiedImageError as exc:
            raise ValueError(f'{path.name}: not a readable PNG or WebP frame') from exc
        except (ValueError, OSError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
            raise ValueError(f'{path.name}: {exc}') from exc
        self.size = size
        self.cache[index] = image
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return image


def _render(paths, folder, options, arc, points, only=None):
    """Write previews and their report into an existing private folder."""
    if arc not in (None, 'center', 'points'):
        raise ValueError('motion arc must be center, points or omitted')
    if (arc == 'points') != (points is not None):
        raise ValueError('tracked points and the points motion arc must be used together')
    if not 0 < len(paths) <= MAX_FRAMES:
        raise ValueError(f'a sequence needs 1 to {MAX_FRAMES} frames')
    if points is not None:
        points = validate_points(points, len(paths))
    if only is not None and not 0 <= only < len(paths):
        raise ValueError('requested frame is outside the sequence')
    frames = _Frames(paths, options.before_frames + options.after_frames + 1)
    centers, empty, opaque = [], [], []
    for index in range(len(frames)):
        low, high = frames[index].getchannel('A').getextrema()
        if high == 0:
            empty.append(index)
        elif low == 255:
            opaque.append(index)
        centers.append(center_of_mass(frames[index]))
    track = centers if arc == 'center' else points
    warnings = []
    if opaque:
        warnings.append(f'{len(opaque)} fully opaque frame(s) hide every ghost and have no measurable silhouette; '
                        'render the character on a transparent background')
    if empty:
        warnings.append(f'{len(empty)} frame(s) are fully transparent')
    records = []
    for index, path in enumerate(frames.paths):
        ghosts = neighbours(index, len(frames), options)
        record = {'index': index, 'source': path.name, 'source_sha256': frames.hashes[index],
                  'center_of_mass': centers[index],
                  'before': [target for _, target, side in ghosts if side == 'before'],
                  'after': [target for _, target, side in ghosts if side == 'after']}
        if track is not None:
            # Distance travelled since the previous frame exposes uneven spacing.
            previous = index - 1 if index else len(track) - 1 if options.loop and len(track) > 1 else None
            step = None
            if previous is not None and track[previous] is not None and track[index] is not None:
                step = math.dist(track[previous], track[index])
            record.update(arc_point=track[index], arc_step_px=step)
        if only is None or index == only:
            preview = onion_skin(frames, index, options)
            if track is not None:
                draw_motion_arc(preview, track, index, options)
            record['preview'] = path.stem + '.png'
            preview.save(folder / record['preview'], format='PNG')
        records.append(record)
    report = {'schema_version': 1, 'size': list(frames.size), 'options': asdict(options), 'motion_arc': arc,
              'frames': records, 'warnings': warnings,
              'uncertainty': 'Previews and spacing values support a visual review; they do not judge the animation.'}
    (folder / REPORT_NAME).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def _hatch_receipt(path):
    """Identify a delivery by its manifest without requiring intact payload files."""
    try:
        if not path.is_file():
            return False
        data = _read_bounded_input(path, MAX_RECEIPT_BYTES, 'cannot safely read receipt')
    except (OSError, ValueError):
        # Large deliveries can exceed the read limit. Both kinds ship these files.
        return all((path.parent / name).is_file() for name in ('profile.json', 'animation.json'))
    try:
        receipt = json.loads(data.decode('utf-8'))
    except (ValueError, RecursionError):
        return False
    if not isinstance(receipt, dict) or not isinstance(receipt.get('files'), dict):
        return False
    files = receipt['files']
    if path.name == 'receipt.json':
        return (receipt.get('schema_version') == 2 and isinstance(receipt.get('run_id'), str)
                and isinstance(receipt.get('artifacts'), dict)
                and {'export-receipt.json', 'visual-review.json'} <= files.keys())
    return (receipt.get('schema_version') == 1 and isinstance(receipt.get('profile_sha256'), str)
            and {'profile.json', 'animation.json'} <= files.keys())


def _legacy_pet_package(directory):
    """Identify a legacy Codex pet package by its manifest and sprite."""
    manifest = directory / 'pet.json'
    try:
        if not manifest.is_file():
            return False
    except OSError:
        return False
    try:
        data = _read_bounded_input(manifest, MAX_RECEIPT_BYTES, 'cannot safely read pet manifest')
    except (OSError, ValueError):
        return any((directory / name).is_file() for name in ('spritesheet.webp', 'spritesheet.png'))
    try:
        value = json.loads(data.decode('utf-8'))
    except (ValueError, RecursionError):
        return False
    if not isinstance(value, dict):
        return False
    sprite = value.get('spritesheetPath')
    return sprite in ('spritesheet.webp', 'spritesheet.png') and (directory / sprite).is_file()


def check_output(path, *, onion_skin=True, fresh_desk=None):
    """Check resolved destinations before creating any files or directories."""
    path = Path(path).resolve()
    for directory in (path, *path.parents):
        if onion_skin and (directory / 'imagegen-jobs.json').is_file():
            raise ValueError('choose a destination outside the Hatch run for onion-skin output')
        # A new review desk writes its own export receipt before adding previews.
        own_export = directory == fresh_desk and path == directory / 'onion-skin'
        if (_hatch_receipt(directory / 'receipt.json') or
                (not own_export and _hatch_receipt(directory / 'export-receipt.json')) or
                _legacy_pet_package(directory)):
            raise ValueError('choose a destination outside the Hatch package or export')
    return path


def new_destination(destination, source, *, fresh_desk=None):
    """Require an unused folder that does not overlap the source frames."""
    path = Path(destination)
    if path.exists() or path.is_symlink():
        raise ValueError(f'onion-skin destination already exists: {path.name}; choose a new folder')
    path = check_output(path, fresh_desk=fresh_desk)
    source = Path(source).resolve()
    if path.is_relative_to(source) or source.is_relative_to(path):
        raise ValueError('onion-skin destination must be outside the source frames')
    return path


@contextmanager
def _published(destination):
    """Yield a private folder and publish it whole, or leave nothing behind."""
    from atomic_publish import _rename_no_replace
    destination.parent.mkdir(parents=True, exist_ok=True)
    holder = Path(tempfile.mkdtemp(prefix='.onion-skin-', dir=destination.parent))
    try:
        stage = holder / 'payload'
        stage.mkdir()
        yield stage
        _rename_no_replace(stage, destination)
    finally:
        shutil.rmtree(holder, ignore_errors=True)


def render_sequence(paths, destination, options=OnionSkinOptions(), *, arc=None, points=None, only=None):
    """Render ordered frame files from one folder into a new destination folder."""
    paths = [Path(path) for path in paths]
    if not paths or len({path.parent for path in paths}) != 1 or len({path.stem for path in paths}) != len(paths):
        raise ValueError('a sequence needs distinctly named frames from one folder')
    with _published(new_destination(destination, paths[0].parent)) as stage:
        return _render(paths, stage, options, arc, points, only)


def _storage_error(exc):
    return exc.strerror or type(exc).__name__


def _preview_error(exc):
    return {'folder': None, 'states': {}, 'error': _storage_error(exc)}


def _is_space_error(exc):
    return (exc.errno in _SPACE_ERRNOS
            or getattr(exc, 'winerror', None) in _WINDOWS_SPACE_ERRORS)


@contextmanager
def _staged_text(path, text):
    """Write text to a synced sibling temporary file and yield a publish callback."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        yield lambda: os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _render_profile_stage(frames_root, profile, stage):
    from profile_spec import indexed_frames
    states = {}
    for state in profile['states']:
        name = state['id']
        options = OnionSkinOptions(loop=state.get('playback', {}).get('mode', 'loop') == 'loop')
        folder = stage / name
        folder.mkdir()
        try:
            report = _render(indexed_frames(frames_root, name, state['frames']), folder, options, 'center', None)
        except ValueError as exc:
            shutil.rmtree(folder)
            states[name] = {'skipped': str(exc)}
            continue
        states[name] = {'report': f'{name}/{REPORT_NAME}', 'warnings': report['warnings'],
                        'previews': [f'{name}/{frame["preview"]}' for frame in report['frames']]}
    return states


def render_profile_states(frames_root, profile, destination, *, fresh_desk=None):
    """Render every state of an extracted run with center-of-mass arcs.

    Unusable states are skipped. If staging or publishing fails, return an
    error without preview paths so callers can still write their main output.
    """
    try:
        destination = new_destination(destination, frames_root, fresh_desk=fresh_desk)
        with _published(destination) as stage:
            states = _render_profile_stage(frames_root, profile, stage)
    except OSError as exc:
        return _preview_error(exc)
    return {'folder': destination.name, 'states': states}


def write_with_profile_states(primary_path, render_text, frames_root, profile, destination, *, fresh_desk=None):
    """Stage previews, secure space for primary_path, then publish both atomically.

    Previews stay staged until primary_path is written and synced to a sibling
    temporary file. If staging previews, writing primary_path when out of
    space, or publishing the preview folder fails, staged previews are
    discarded and primary_path is written with a path-free preview error.
    """
    from atomic_publish import _rename_no_replace
    destination = new_destination(destination, frames_root, fresh_desk=fresh_desk)
    holder = None
    preview_error = None
    try:
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            holder = Path(tempfile.mkdtemp(prefix='.onion-skin-', dir=destination.parent))
            stage = holder / 'payload'
            stage.mkdir()
            states = _render_profile_stage(frames_root, profile, stage)
        except OSError as exc:
            preview_error = _preview_error(exc)
        else:
            summary = {'folder': destination.name, 'states': states}
            try:
                with _staged_text(primary_path, render_text(summary)) as publish_primary:
                    try:
                        _rename_no_replace(stage, destination)
                    except OSError as exc:
                        preview_error = _preview_error(exc)
                    else:
                        try:
                            publish_primary()
                        except OSError as exc:
                            shutil.rmtree(destination, ignore_errors=True)
                            if _is_space_error(exc):
                                preview_error = _preview_error(exc)
                            else:
                                raise
                        else:
                            return summary
            except OSError as exc:
                if _is_space_error(exc):
                    preview_error = _preview_error(exc)
                else:
                    raise
    finally:
        if holder is not None:
            shutil.rmtree(holder, ignore_errors=True)
    with _staged_text(primary_path, render_text(preview_error)) as publish_primary:
        publish_primary()
    return preview_error


def _hex_color(value):
    if not re.fullmatch('#[0-9a-fA-F]{6}', value):
        raise argparse.ArgumentTypeError('colors use #RRGGBB')
    return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))


def main(argv=None):
    defaults = OnionSkinOptions()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--frames', required=True, help='Folder of numbered RGBA PNG or WebP frames')
    parser.add_argument('--output', required=True, help='New folder for the previews and ' + REPORT_NAME)
    parser.add_argument('--frame', type=int, help='Render only the frame with this file number')
    parser.add_argument('--before', type=int, default=defaults.before_frames, help='Earlier ghosts per preview')
    parser.add_argument('--after', type=int, default=defaults.after_frames, help='Later ghosts per preview')
    parser.add_argument('--opacity', type=float, default=defaults.opacity, help='Opacity of the nearest ghosts')
    parser.add_argument('--falloff', type=float, default=defaults.falloff, help='Opacity multiplier per further frame')
    parser.add_argument('--tint-strength', type=float, default=defaults.tint_strength)
    parser.add_argument('--before-tint', type=_hex_color, default=defaults.before_tint, metavar='#RRGGBB')
    parser.add_argument('--after-tint', type=_hex_color, default=defaults.after_tint, metavar='#RRGGBB')
    parser.add_argument('--loop', action='store_true', help='Treat the last frame as preceding the first')
    arcs = parser.add_mutually_exclusive_group()
    arcs.add_argument('--motion-arc', action='store_true', help='Draw the center-of-mass path')
    arcs.add_argument('--points', help='JSON {"points": [[x, y] or null, ...]} for a tracked socket path')
    args = parser.parse_args(argv)
    try:
        options = OnionSkinOptions(args.before, args.after, args.opacity, args.falloff, args.tint_strength,
                                   args.before_tint, args.after_tint, args.loop)
        paths, first = ordered_frames(args.frames)
        arc = 'points' if args.points else 'center' if args.motion_arc else None
        report = render_sequence(paths, args.output, options, arc=arc,
                                 points=read_points(args.points) if args.points else None,
                                 only=None if args.frame is None else args.frame - first)
    except (ValueError, OSError) as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps({'ok': True, 'size': report['size'], 'warnings': report['warnings'],
                      'previews': [frame['preview'] for frame in report['frames'] if 'preview' in frame]}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
