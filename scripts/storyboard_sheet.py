#!/usr/bin/env python3
"""Create offline storyboard sheets from an ordered JSON shot list.

Example input (paths are relative to the manifest's directory)::

    {"fps": {"numerator": 24000, "denominator": 1001},
     "shots": [{"id": "opening", "keyframe": "frames/opening.png",
                "duration_frames": 48, "focal_length_mm": 35,
                "movement": "slow pan", "dialogue": "Hello",
                "action": "A door opens."}]}

Run: python scripts/storyboard_sheet.py shots.json output --layout 3x2
The output directory must not already exist. Add keyframe and caption fields to
existing ordered shot records before exporting; this does not render artwork.
Inputs must be regular files; keyframe paths cannot contain symlinks. Secure directory-relative, no-follow opens are required.
Grayscale PNGs without an alpha channel must use at most 8 bits per sample.
For 16-bit RGB PNGs, use an alpha channel instead of a tRNS transparency key.
Use sRGB or untagged PNGs, or RGB and palette PNGs with a valid RGB ICC
profile. Sheets convert profiled colors to sRGB before compositing.
Profiled 16-bit RGB and RGBA PNGs are unsupported. Convert their colors to
sRGB at full precision before saving them as 8-bit PNGs for export.
Use valid EXIF metadata with orientation values from 1 to 8 when present.
PNG text keywords that conflict with image settings are rejected.
The deck re-encodes oriented pixels and retains only the RGB ICC profile
when present. Remove private information from profiles before sharing.
Captions must use characters supported by Pillow's built-in default font.
The print deck fits each complete sheet on US Letter paper with half-inch
margins. Long captions can make the resulting print very small.
"""
import argparse
import base64
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
import html
import io
import json
import os
import re
import stat
import struct
from pathlib import Path, PureWindowsPath
import sys
import warnings
import zlib

from PIL import ExifTags, Image, ImageCms, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

MAX_MANIFEST = 2 * 1024 * 1024
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_TOTAL_PIXELS = 80_000_000
MAX_SHOTS = 80


@dataclass(frozen=True)
class Panel:
    id: str
    duration_frames: int
    focal_length_mm: float
    movement: str
    dialogue: str
    action: str
    png: bytes
    orientation: int
    palette_alpha: bytes | None = None


def _text(record, key, limit, required=False):
    value = record.get(key, '')
    if not isinstance(value, str) or len(value) > limit or (required and not value.strip()):
        raise ValueError(f'{key} must be text of at most {limit} characters' + (' and nonempty' if required else ''))
    return value


if os.name == 'nt':
    import ctypes
    from ctypes import wintypes
    import msvcrt

    _kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    _ntdll = ctypes.WinDLL('ntdll')
    _kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                    ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    _kernel.CreateFileW.restype = wintypes.HANDLE
    _kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel.GetFileType.argtypes = [wintypes.HANDLE]
    _kernel.GetFileInformationByHandleEx.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _ntdll.RtlNtStatusToDosError.argtypes = [ctypes.c_long]
    _ntdll.RtlNtStatusToDosError.restype = wintypes.ULONG

    class _UnicodeString(ctypes.Structure):
        _fields_ = [('Length', wintypes.USHORT), ('MaximumLength', wintypes.USHORT),
                    ('Buffer', wintypes.LPWSTR)]

    class _ObjectAttributes(ctypes.Structure):
        _fields_ = [('Length', wintypes.ULONG), ('RootDirectory', wintypes.HANDLE),
                    ('ObjectName', ctypes.POINTER(_UnicodeString)), ('Attributes', wintypes.ULONG),
                    ('SecurityDescriptor', ctypes.c_void_p), ('SecurityQualityOfService', ctypes.c_void_p)]

    class _IOStatus(ctypes.Structure):
        _fields_ = [('Status', ctypes.c_void_p), ('Information', ctypes.c_size_t)]

    class _FileAttributeTag(ctypes.Structure):
        _fields_ = [('attributes', wintypes.DWORD), ('tag', wintypes.DWORD)]

    _ntdll.NtCreateFile.argtypes = [ctypes.POINTER(wintypes.HANDLE), wintypes.ULONG,
                                    ctypes.POINTER(_ObjectAttributes), ctypes.POINTER(_IOStatus),
                                    ctypes.c_void_p, wintypes.ULONG, wintypes.ULONG, wintypes.ULONG,
                                    wintypes.ULONG, ctypes.c_void_p, wintypes.ULONG]
    _ntdll.NtCreateFile.restype = ctypes.c_long

    def _check_windows_handle(handle, directory):
        info = _FileAttributeTag()
        if not _kernel.GetFileInformationByHandleEx(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        if (info.attributes & 0x400 or bool(info.attributes & 0x10) != directory or
                _kernel.GetFileType(handle) != 1):
            raise ValueError('input must be a regular file or directory without reparse points')

    def _windows_open_child(parent, name, directory):
        # A single relative component, opened without traversing reparse points.
        if not name or name in ('.', '..') or any(c in name for c in '\\/:\0'):
            raise ValueError('input must stay within the input root')
        buffer = ctypes.create_unicode_buffer(name)
        size = len(name.encode('utf-16-le'))
        if size > 65534:
            raise ValueError('input path component is too long')
        string = _UnicodeString(size, size, ctypes.cast(buffer, wintypes.LPWSTR))
        attrs = _ObjectAttributes(ctypes.sizeof(_ObjectAttributes), parent, ctypes.pointer(string),
                                  0x40, None, None)  # case insensitive
        status = _IOStatus()
        handle = wintypes.HANDLE()
        options = 0x200000 | 0x20 | (1 if directory else 0x40)
        result = _ntdll.NtCreateFile(ctypes.byref(handle), 0x100081, ctypes.byref(attrs),
                                     ctypes.byref(status), None, 0, 7, 1, options, None, 0)
        if result < 0:
            raise ctypes.WinError(_ntdll.RtlNtStatusToDosError(result))
        try:
            _check_windows_handle(handle, directory)
        except BaseException:
            _kernel.CloseHandle(handle)
            raise
        return handle

    def _windows_read_regular(root, parts, limit):
        parent = root
        try:
            for part in parts[:-1]:
                child = _windows_open_child(parent, part, True)
                if parent is not root:
                    _kernel.CloseHandle(parent)
                parent = child
            handle = _windows_open_child(parent, parts[-1], False)
            try:
                fd = msvcrt.open_osfhandle(handle.value, os.O_RDONLY | os.O_BINARY)
                handle = None  # The file descriptor now owns the handle.
                with os.fdopen(fd, 'rb') as stream:
                    return stream.read(limit + 1)
            finally:
                if handle is not None:
                    _kernel.CloseHandle(handle)
        finally:
            if parent is not root:
                _kernel.CloseHandle(parent)


@contextmanager
def _input_root(path):
    if os.name == 'nt':
        handle = _kernel.CreateFileW(str(path), 0x100081, 7, None, 3, 0x02200000, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            _check_windows_handle(handle, True)
            yield handle
        finally:
            _kernel.CloseHandle(handle)
        return
    # Without descriptor-relative, no-follow opens there is no safe way to
    # confine reads in a directory that can be changed concurrently.
    if not all(hasattr(os, name) for name in ('O_DIRECTORY', 'O_NOFOLLOW', 'O_NONBLOCK')) or os.open not in os.supports_dir_fd:
        raise ValueError('secure input file access is not supported on this platform')
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        yield fd
    finally:
        os.close(fd)


def _read_regular(root_fd, parts, limit):
    if os.name == 'nt':
        return _windows_read_regular(root_fd, parts, limit)
    directory = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError('input must be a regular file')
            with os.fdopen(fd, 'rb') as stream:
                fd = -1
                return stream.read(limit + 1)
        finally:
            if fd != -1:
                os.close(fd)
    finally:
        os.close(directory)


def _icc_transform(image):
    if 'icc_profile' not in image.info:
        return None
    profile = image.info['icc_profile']
    if not profile or image.mode not in ('RGB', 'RGBA', 'P'):
        raise ValueError('keyframe requires a valid RGB ICC profile on an RGB or palette PNG')
    try:
        source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
        return ImageCms.buildTransform(source, ImageCms.createProfile('sRGB'), 'RGBA', 'RGBA',
                                       renderingIntent=ImageCms.getDefaultIntent(source))
    except (ImportError, OSError, ImageCms.PyCMSError, TypeError, ValueError) as exc:
        raise ValueError('unsupported keyframe ICC profile, convert to sRGB first') from exc


def _validate_png_chunks(data):
    # Transparency handling relies on the bit depth and color type in the first header.
    # Pillow can replace it with a later IHDR while decoding.
    if (len(data) < 33 or data[:8] != b'\x89PNG\r\n\x1a\n' or
            struct.unpack_from('>I4s', data, 8) != (13, b'IHDR')):
        raise ValueError('invalid keyframe PNG: expected a 13-byte IHDR first')
    # Pillow mixes text keywords with decoder settings in image.info. Check
    # before opening the image, including text stored after the pixel data.
    reserved = {b'srgb', b'gamma', b'chromaticity', b'icc_profile', b'transparency',
                b'exif', b'xmp', b'interlace', b'bbox'}
    color_chunks = set()
    palette_alpha = None
    before_palette_and_pixels = True
    # Pillow can load metadata after IDAT without checking its CRC.
    view = memoryview(data)
    offset = 8  # Skip only the PNG signature.
    while offset + 8 <= len(data):
        size, kind = struct.unpack_from('>I4s', data, offset)
        start = offset + 8
        end = start + size
        if end + 4 > len(data):
            raise ValueError(f'invalid keyframe PNG: truncated {kind!r} chunk')
        if zlib.crc32(view[offset + 4:end]) != struct.unpack_from('>I', data, end)[0]:
            raise ValueError(f'invalid keyframe PNG: {kind!r} CRC mismatch')
        if kind == b'IEND':
            if size:
                raise ValueError('invalid keyframe PNG: IEND must be empty')
            break
        if kind == b'IHDR' and offset != 8:
            raise ValueError('invalid keyframe PNG: duplicate IHDR')
        if kind in (b'tEXt', b'zTXt', b'iTXt'):
            # All three formats start with a NUL-terminated keyword (max 79 bytes).
            keyword = data[start:start + min(size, 80)].split(b'\0', 1)[0]
            if keyword in reserved:
                raise ValueError(f'PNG text keyword {keyword.decode()} conflicts with image settings')
        elif kind in (b'PLTE', b'IDAT'):
            before_palette_and_pixels = False
        elif kind in (b'sRGB', b'iCCP', b'cICP'):
            if kind == b'iCCP':
                if data[25] not in (2, 3, 6):
                    # Pillow decodes 16-bit grayscale+alpha as RGBA while dropping low bytes.
                    raise ValueError('keyframe requires a valid RGB ICC profile on an RGB or palette PNG')
                if data[24] == 16 and data[25] in (2, 6):
                    # Pillow discards the low bytes before the ICC transform.
                    raise ValueError('16-bit RGB and RGBA keyframes with ICC profiles require conversion to sRGB first')
            if kind == b'sRGB' and (not before_palette_and_pixels or size != 1 or data[start] > 3):
                raise ValueError('invalid keyframe sRGB chunk')
            if kind == b'cICP' and (size != 4 or data[start:start + 4] != bytes((1, 13, 0, 1))):
                raise ValueError('unsupported keyframe cICP metadata, convert to sRGB first')
            color_chunks.add(kind)
        elif kind == b'tRNS' and data[25] == 3:
            # Pillow can mistake a final alpha of 10 for a trailing newline
            # and reduce the whole table to one transparent index.
            if size > 256:
                raise ValueError('invalid keyframe palette tRNS length')
            palette_alpha = data[start:start + size]
        elif kind == b'tRNS' and data[24:26] == bytes((16, 2)):
            # IHDR specifies 16-bit RGB. Pillow reduces it to 8 bits before matching the key.
            raise ValueError('16-bit RGB keyframes with tRNS require conversion to RGBA')
        offset = end + 4
    else:
        raise ValueError('invalid keyframe PNG: missing or incomplete IEND')
    # Pillow does not expose cICP. It takes precedence over ICC in PNG.
    if b'cICP' in color_chunks and b'iCCP' in color_chunks:
        raise ValueError('unsupported keyframe cICP metadata, convert to sRGB first')
    return b'sRGB' in color_chunks, palette_alpha


def _validate_color(image, has_srgb):
    # Check transform support before creating any output. ICC and sRGB
    # override the fallback gamma and chromaticity values.
    if _icc_transform(image) is not None or has_srgb:
        return
    primaries = (.3127, .3290, .6400, .3300, .3000, .6000, .1500, .0600)
    chromaticity = image.info.get('chromaticity', primaries)
    gamma = image.info.get('gamma', .45455)
    if (not isinstance(gamma, float) or not isinstance(chromaticity, tuple) or
            abs(gamma - .45455) > .01 or
            any(abs(a - b) > .001 for a, b in zip(chromaticity, primaries))):
        raise ValueError('unsupported keyframe gamma or chromaticity, convert to sRGB first')


def _orientation(image):
    # Pillow reads raw EXIF text lazily and can warn and ignore truncated tags.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', UserWarning)
            orientation = image.getexif().get(ExifTags.Base.Orientation, 1)
    except (IndexError, OSError, SyntaxError, TypeError, UserWarning, ValueError, struct.error) as exc:
        raise ValueError('invalid keyframe EXIF metadata') from exc
    if type(orientation) is not int or not 1 <= orientation <= 8:
        raise ValueError('invalid keyframe EXIF orientation, expected an integer from 1 to 8')
    return orientation


def _keyframe(root_fd, value):
    if not isinstance(value, str) or not value or '\x00' in value:
        raise ValueError('keyframe must be a relative PNG path')
    path = Path(value)
    win = PureWindowsPath(value)
    if path.is_absolute() or win.root or win.drive or '..' in path.parts or '..' in win.parts or '\\' in value:
        raise ValueError('keyframe must stay within the input root')
    if not path.parts or path.suffix.lower() != '.png':
        raise ValueError('keyframe must be a PNG within the input root')
    data = _read_regular(root_fd, path.parts, MAX_IMAGE_BYTES)
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError('keyframe exceeds the byte limit')
    try:
        has_srgb, palette_alpha = _validate_png_chunks(data)
        with Image.open(io.BytesIO(data)) as image:
            if image.format != 'PNG' or getattr(image, 'is_animated', False):
                raise ValueError('keyframe must be a static PNG')
            # Pillow clips integer samples above 255 when converting to RGBA.
            if image.mode.startswith('I'):
                raise ValueError('16-bit grayscale keyframes are unsupported. Use 8-bit grayscale')
            pixels = image.width * image.height
            if not 0 < pixels <= MAX_IMAGE_PIXELS:
                raise ValueError('keyframe exceeds the pixel limit')
            image.load()  # Orientation metadata can follow the pixel data.
            orientation = _orientation(image)
            _validate_color(image, has_srgb)
    except (UnidentifiedImageError, OSError, SyntaxError, IndexError, Image.DecompressionBombError) as exc:
        raise ValueError(f'invalid keyframe PNG: {exc}') from exc
    return data, pixels, orientation, palette_alpha


def read_storyboard(manifest_path):
    """Return (ordered validated Panel list, Fraction fps) for a local manifest."""
    manifest_path = Path(manifest_path).resolve(strict=True)
    with _input_root(manifest_path.parent) as root_fd:
        data = _read_regular(root_fd, (manifest_path.name,), MAX_MANIFEST)
        return _read_storyboard_data(data, root_fd)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key: {json.dumps(key)}')
        result[key] = value
    return result


def _read_storyboard_data(data, root_fd):
    if len(data) > MAX_MANIFEST:
        raise ValueError('manifest exceeds the byte limit')
    try:
        manifest = json.loads(data, object_pairs_hook=_unique_object)
    except RecursionError as exc:
        raise ValueError('manifest is nested too deeply') from exc
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError('manifest must be valid UTF-8 JSON') from exc
    if not isinstance(manifest, dict):
        raise ValueError('manifest must be an object')
    rate = manifest.get('fps')
    if not isinstance(rate, dict) or set(rate) != {'numerator', 'denominator'}:
        raise ValueError('fps requires numerator and denominator')
    n, d = rate['numerator'], rate['denominator']
    if type(n) is not int or type(d) is not int or not 1 <= n <= 240000 or not 1 <= d <= 10000:
        raise ValueError('invalid fps numerator or denominator')
    fps = Fraction(n, d)
    if not 1 <= fps <= 120:
        raise ValueError('fps must be between 1 and 120')
    shots = manifest.get('shots')
    if not isinstance(shots, list) or not 1 <= len(shots) <= MAX_SHOTS:
        raise ValueError(f'shots must contain 1 to {MAX_SHOTS} records')
    panels = []
    total_bytes = total_pixels = 0
    for shot in shots:
        if not isinstance(shot, dict):
            raise ValueError('each shot must be an object')
        name = _text(shot, 'id', 100, True)
        frames = shot.get('duration_frames')
        if type(frames) is not int or not 1 <= frames <= 10_000_000:
            raise ValueError('duration_frames must be a positive bounded integer')
        focal = shot.get('focal_length_mm')
        if isinstance(focal, bool) or not isinstance(focal, (int, float)) or not 0 < focal <= 10000:
            raise ValueError('focal_length_mm must be a positive number no greater than 10000')
        movement = _text(shot, 'movement', 300)
        dialogue = _text(shot, 'dialogue', 800)
        action = _text(shot, 'action', 800)
        png, pixels, orientation, palette_alpha = _keyframe(root_fd, shot.get('keyframe'))
        total_bytes += len(png)
        total_pixels += pixels
        if total_bytes > MAX_TOTAL_BYTES or total_pixels > MAX_TOTAL_PIXELS:
            raise ValueError('aggregate keyframe limit exceeded')
        panels.append(Panel(name, frames, focal, movement, dialogue, action, png, orientation, palette_alpha))
    return panels, fps


def _lines(draw, text, font, width):
    # Split at character boundaries as needed, so even unbroken notes fit.
    lines = []
    for paragraph in text.split('\n'):
        line = ''
        for run in re.findall(r' +|[^ ]+', paragraph):
            candidate = line + run
            if draw.textlength(candidate, font=font) <= width:
                line = candidate
                continue
            if line and not run.startswith(' '):
                lines.append(line)
                line = ''
            for char in run:
                if line and draw.textlength(line + char, font=font) > width:
                    lines.append(line)
                    line = ''
                line += char
        lines.append(line)
    return lines


def _caption(panel, number, fps):
    seconds = float(Fraction(panel.duration_frames, 1) / fps)
    return (f'{number}. {panel.id}\n'
            f'{panel.focal_length_mm:g} mm | {panel.duration_frames} frames | {seconds:.3f} s\n'
            f'Movement: {panel.movement}\nDialogue: {panel.dialogue}\nAction: {panel.action}')


def _font_characters(font):
    """Read the built-in TrueType font's format 4 character map."""
    try:
        data = font.font_bytes
        tables = {}
        for index in range(struct.unpack_from('>H', data, 4)[0]):
            tag, _, offset, size = struct.unpack_from('>4sIII', data, 12 + 16 * index)
            tables[tag] = data[offset:offset + size]
        cmap = tables[b'cmap']
        for index in range(struct.unpack_from('>H', cmap, 2)[0]):
            offset = struct.unpack_from('>I', cmap, 8 + 8 * index)[0]
            if struct.unpack_from('>H', cmap, offset)[0] == 4:
                break
        else:
            raise ValueError('missing format 4 cmap')
        count = struct.unpack_from('>H', cmap, offset + 6)[0] // 2
        ends, starts, deltas, offsets = (offset + 14 + skip + 2 * count * part
                                          for part, skip in enumerate((0, 2, 2, 2)))
        result = set()
        for index in range(count):
            end, start, delta, shift = (struct.unpack_from('>H', cmap, table + 2 * index)[0]
                                         for table in (ends, starts, deltas, offsets))
            for code in range(start, end + 1):
                glyph = code if not shift else struct.unpack_from('>H', cmap, offsets + 2 * index + shift + 2 * (code - start))[0]
                if glyph and (glyph + delta) % 65536:
                    result.add(chr(code))
        return result
    except (AttributeError, KeyError, IndexError, TypeError, ValueError, struct.error) as exc:
        raise ValueError('cannot read the default font character map') from exc


def export(panels, fps, destination, layout):
    cols, rows = map(int, layout.split('x'))
    per_page = cols * rows
    width, margin, gap = 1800, 30, 20
    cell_w = (width - 2 * margin - (cols - 1) * gap) // cols
    image_h = int((cell_w - 24) * 9 / 16)
    font = ImageFont.load_default(size=22)
    supported = _font_characters(font)
    for index, panel in enumerate(panels, 1):
        unsupported = set(_caption(panel, index, fps)) - supported - {'\n'}
        if unsupported:
            codes = ', '.join(f'U+{ord(char):04X}' for char in sorted(unsupported))
            raise ValueError(f'caption contains characters unsupported by the default font: {codes}')
    line_h = 29
    probe = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    pages = []
    for start in range(0, len(panels), per_page):
        group = panels[start:start + per_page]
        captions = [_caption(p, start + i + 1, fps) for i, p in enumerate(group)]
        wrapped = [_lines(probe, caption, font, cell_w - 24) for caption in captions]
        cell_h = image_h + 36 + line_h * max(map(len, wrapped))
        height = 2 * margin + rows * cell_h + (rows - 1) * gap
        if width * height > 50_000_000:
            raise ValueError('page exceeds the output pixel limit')
        pages.append((start, group, captions, wrapped, cell_h, height))
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    html_pages = []
    for start, group, captions, wrapped, cell_h, height in pages:
        page = Image.new('RGB', (width, height), 'white')
        draw = ImageDraw.Draw(page)
        cards = []
        for i, (panel, caption, lines) in enumerate(zip(group, captions, wrapped)):
            x = margin + (i % cols) * (cell_w + gap)
            y = margin + (i // cols) * (cell_h + gap)
            draw.rectangle((x, y, x + cell_w, y + cell_h), outline='#333333', width=2)
            with Image.open(io.BytesIO(panel.png)) as source:
                source.load()
                if panel.palette_alpha is not None:
                    source.info['transparency'] = panel.palette_alpha
                # Pillow expands 2- and 4-bit grayscale to L but leaves tRNS
                # in the original sample range. IHDR bit depth is byte 24.
                depth = panel.png[24]
                if source.mode == 'L' and depth in (2, 4) and 'transparency' in source.info:
                    source.info['transparency'] *= 255 // ((1 << depth) - 1)
                frame = source.convert('RGBA')
                # Encode full-size pixels before the sheet's sRGB conversion.
                # Do not copy source metadata, unused palette entries or trailing data.
                frame.info.clear()
                if panel.orientation != 1:
                    # Give Pillow only the validated tag so it never rewrites source EXIF.
                    frame.getexif()[ExifTags.Base.Orientation] = panel.orientation
                    ImageOps.exif_transpose(frame, in_place=True)
                with io.BytesIO() as buffer:
                    frame.save(buffer, format='PNG', icc_profile=source.info.get('icc_profile'))
                    encoded = base64.b64encode(buffer.getbuffer()).decode('ascii')
                transform = _icc_transform(source)
                if transform is not None:
                    ImageCms.applyTransform(frame, transform, inPlace=True)
                frame.thumbnail((cell_w - 24, image_h), Image.Resampling.LANCZOS)
                page.paste(frame, (x + 12 + (cell_w - 24 - frame.width) // 2,
                                   y + 12 + (image_h - frame.height) // 2), frame)
            for index, line in enumerate(lines):
                draw.text((x + 12, y + image_h + 22 + index * line_h), line, font=font, fill='#111111')
            cards.append('<article><img alt="Keyframe" src="data:image/png;base64,' + encoded + '"><p>' + html.escape(caption) + '</p></article>')
        with io.BytesIO() as buffer:
            page.save(buffer, format='PNG', dpi=(300, 300))
            sheet = buffer.getvalue()
        (destination / f'page-{start // per_page + 1:03d}.png').write_bytes(sheet)
        printable = base64.b64encode(sheet).decode('ascii')
        html_pages.append('<section class="page">' + ''.join(cards) +
                          '<img class="print-sheet" alt="Storyboard sheet" src="data:image/png;base64,' +
                          printable + '"></section>')
    document = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Storyboard</title>
<style>body{font-family:sans-serif;margin:0;color:#111}.page{display:grid;grid-template-columns:repeat(COLS,1fr);gap:10px;padding:10px}article{border:1px solid #333;padding:8px}article img{display:block;width:100%;height:160px;object-fit:contain}p{white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px}.print-sheet{display:none}@page{size:letter;margin:.5in}@media print{.page{display:block;box-sizing:border-box;width:7.5in;height:10in;padding:0;break-after:page}.page:last-child{break-after:auto}article{display:none}.print-sheet{display:block;width:100%;height:100%;object-fit:contain}}</style></head><body>'''.replace('COLS', str(cols))
    (destination / 'storyboard.html').write_text(document + ''.join(html_pages) + '</body></html>', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('manifest', help='JSON shot list; keyframes are relative to its directory')
    parser.add_argument('destination', help='new output directory')
    parser.add_argument('--layout', choices=('2x2', '3x2', '3x3'), default='3x2')
    args = parser.parse_args()
    try:
        panels, fps = read_storyboard(args.manifest)
        export(panels, fps, args.destination, args.layout)
    except (ValueError, OSError) as exc:
        parser.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
