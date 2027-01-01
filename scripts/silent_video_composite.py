"""Opt-in preparation of straight-alpha PNG frames for silent video."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import shutil
import tempfile

from PIL import Image

import silent_video
from atomic_publish import _rename_no_replace


_CONVERSION = 'srgb-to-linear-composite-to-srgb'


def _linear(value):
    value = value / 255.0
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def _encoded(value):
    value = 12.92 * value if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055
    return min(255, max(0, int(value * 255 + 0.5)))


def _decode_rgba(data, index, expected):
    """Apply the builder's PNG precision and geometry boundary, allowing alpha."""
    if (len(data) < 33 or data[:8] != b'\x89PNG\r\n\x1a\n' or
            data[8:16] != b'\x00\x00\x00\rIHDR' or data[24] != 8 or data[25] not in (2, 6)):
        raise ValueError(f'only 8-bit RGB/RGBA PNG frames are accepted at index {index}')
    silent_video._reject_duplicate_ihdr(data)
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != 'PNG' or image.mode not in ('RGB', 'RGBA'):
                raise ValueError(f'only 8-bit RGB/RGBA PNG frames are accepted at index {index}')
            width, height = image.size
            if (width < 2 or height < 2 or width > 4096 or height > 4096 or
                    width * height > silent_video.MAX_PIXELS):
                raise ValueError('frame dimensions exceed supported bounds')
            if width % 2 or height % 2:
                raise ValueError('yuv420p requires even dimensions; source pixels are never silently padded')
            if expected is not None and image.size != expected:
                raise ValueError('frame dimensions differ from source inventory')
            image.load()
            return image.convert('RGBA')
    except (OSError, SyntaxError, IndexError, Image.DecompressionBombError) as exc:
        raise ValueError('invalid or unsafe PNG frame') from exc


def _composite(image, background):
    bg = tuple(_linear(value) for value in background)
    pixels = []
    for red, green, blue, alpha_byte in image.getdata():
        alpha = alpha_byte / 255.0
        pixels.append(tuple(_encoded(_linear(channel) * alpha + base * (1 - alpha))
                            for channel, base in zip((red, green, blue), bg)))
    result = Image.new('RGB', image.size)
    result.putdata(pixels)
    return result


def prepare_transparent_frames(root, frame_paths, destination, background):
    """Composite ordered straight-alpha sRGB PNGs; destination must be new.

    ``background`` is an explicit opaque sRGB RGB tuple of 8-bit channel values.
    The returned provenance record is separate from the source manifest.
    """
    if not isinstance(frame_paths, (list, tuple)) or not 1 <= len(frame_paths) <= silent_video.MAX_FRAMES:
        raise ValueError('bounded ordered frame paths required')
    if (not isinstance(background, (list, tuple)) or len(background) != 3 or
            any(type(value) is not int or not 0 <= value <= 255 for value in background)):
        raise ValueError('explicit opaque sRGB background must contain three 8-bit channels')
    target = Path(destination)
    if target.exists():
        raise FileExistsError('composite destination must be new')
    parent = target.parent
    if not parent.is_dir():
        raise FileNotFoundError('composite destination parent must exist')
    stage = Path(tempfile.mkdtemp(prefix='.silent-composite-', dir=parent))
    frames, size, total = [], None, 0
    try:
        for index, relative in enumerate(frame_paths):
            data = silent_video._read_frame(root, relative, index=index)
            total += len(data)
            if total > silent_video.MAX_SOURCE_BYTES:
                raise ValueError('source inventory exceeds byte budget')
            transforms = silent_video._check_png_color(data, index)
            image = _decode_rgba(data, index, size)
            try:
                if transforms:
                    # Reuse precisely the builder's ICC acceptance check on RGB samples.
                    for top in range(0, image.height, 64):
                        with image.crop((0, top, image.width, min(top + 64, image.height))).convert('RGB') as rows:
                            if not all(silent_video._colors_match(rows, transform) for transform in transforms):
                                raise ValueError(f'source frame color is not sRGB at index {index} (PNG iCCP chunk)')
                size = image.size
                with _composite(image, background) as output:
                    name = f'{index:06d}.png'
                    output.save(stage / name, format='PNG', optimize=False)
            finally:
                image.close()
            output_data = (stage / name).read_bytes()
            frames.append({'index': index, 'source_path': relative,
                           'source_sha256': hashlib.sha256(data).hexdigest(),
                           'output_path': name,
                           'output_sha256': hashlib.sha256(output_data).hexdigest()})
        record = {'schema_version': 1, 'kind': 'silent-frame-composite',
                  'background_srgb': list(background), 'alpha_convention': 'straight',
                  'conversion': _CONVERSION, 'frames': frames}
        _rename_no_replace(stage, target)
        return record
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
