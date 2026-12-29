"""Pack supplied RGBA color and tangent-normal frames into aligned atlases.

Rectangles are (left, top, right, bottom), in input order and excluding gutters.
Power-of-two padding is added to the right and bottom; frames are never scaled.
Loop blending pairs frames at opposite ends, tapering toward the interior. It
makes the endpoints equal but cannot guarantee a smooth entire animation.
"""
import math
from itertools import chain

from PIL import Image


DEFAULT_MAX_BYTES = 256 * 1024 * 1024
MAX_DIMENSION = 32768


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


def _next_power_of_two(value):
    return 1 << (value - 1).bit_length()


def _pixels(image, other=None, weight=0, normal=False):
    """Return RGBA bytes, clearing hidden RGB and blending in alpha space."""
    data = image.tobytes()
    other_data = other.tobytes() if other is not None else None
    result = bytearray(len(data))
    for i in range(0, len(data), 4):
        a = data[i + 3]
        if other_data is None:
            if a:
                result[i:i + 4] = data[i:i + 4]
            continue
        b = other_data[i + 3]
        wa, wb = (1 - weight) * a, weight * b
        alpha = wa + wb
        if not alpha:
            continue
        result[i + 3] = round(alpha)
        if not result[i + 3]:
            continue
        if normal:
            vector = [wa * (data[i + k] / 127.5 - 1) +
                      wb * (other_data[i + k] / 127.5 - 1) for k in range(3)]
            length = math.sqrt(sum(v * v for v in vector))
            if length < 1e-12:
                vector, length = [0, 0, 1], 1
            for k in range(3):
                result[i + k] = max(0, min(255, round((vector[k] / length + 1) * 127.5)))
        else:
            for k in range(3):
                result[i + k] = round((wa * data[i + k] + wb * other_data[i + k]) / alpha)
    return bytes(result)


def bake_flipbook(frames, normals, *, cols, rows, gutter=0, power_of_two=False,
                  loop_blend=False, blend_frames=1, max_bytes=DEFAULT_MAX_BYTES):
    """Return (color atlas, normal atlas, frame rectangles) for RGBA images.

    All inputs must have the same dimensions and mode. The memory limit covers
    the two outputs, bounded per-frame scratch space, and rectangle metadata;
    caller-owned images and Python/Pillow allocator overhead are not included.
    """
    for value, name, minimum in ((cols, 'cols', 1), (rows, 'rows', 1),
                                  (gutter, 'gutter', 0), (blend_frames, 'blend_frames', 1),
                                  (max_bytes, 'max_bytes', 1)):
        _integer(value, name, minimum)
    if not isinstance(power_of_two, bool) or not isinstance(loop_blend, bool):
        raise ValueError('power_of_two and loop_blend must be booleans')
    if not isinstance(frames, (list, tuple)) or not isinstance(normals, (list, tuple)):
        raise ValueError('frames and normals must be lists or tuples')
    count = len(frames)
    if not count or count != len(normals) or count > cols * rows:
        raise ValueError('frame counts must match and fit the grid')
    if not isinstance(frames[0], Image.Image):
        raise ValueError('frames must be Pillow images')
    width, height = frames[0].size
    if width < 1 or height < 1:
        raise ValueError('frame dimensions must be positive')
    for image in chain(frames, normals):
        if not isinstance(image, Image.Image) or image.mode != 'RGBA' or image.size != (width, height):
            raise ValueError('all images must be equally sized RGBA images')
    if loop_blend and count > 1 and blend_frames > count // 2:
        raise ValueError('blend_frames cannot exceed half the frame count')
    cell_width, cell_height = width + 2 * gutter, height + 2 * gutter
    atlas_width, atlas_height = cols * cell_width, rows * cell_height
    if power_of_two:
        atlas_width, atlas_height = _next_power_of_two(atlas_width), _next_power_of_two(atlas_height)
    if atlas_width > MAX_DIMENSION or atlas_height > MAX_DIMENSION:
        raise ValueError('atlas dimensions exceed the limit')
    # Two RGBA atlases and up to eight frame-sized RGBA buffers, plus metadata.
    if 8 * atlas_width * atlas_height + 32 * width * height + 256 * count > max_bytes:
        raise ValueError('atlas exceeds the memory limit')
    color_atlas = Image.new('RGBA', (atlas_width, atlas_height))
    normal_atlas = Image.new('RGBA', (atlas_width, atlas_height))
    rects = []
    for index in range(count):
        x = (index % cols) * cell_width + gutter
        y = (index // cols) * cell_height + gutter
        rects.append((x, y, x + width, y + height))
        distance = min(index, count - 1 - index)
        blend = loop_blend and count > 1 and distance < blend_frames
        weight = 0.5 * (blend_frames - distance) / blend_frames if blend else 0
        partner = count - 1 - index
        for atlas, images, is_normal in ((color_atlas, frames, False), (normal_atlas, normals, True)):
            pixels = _pixels(images[index], images[partner] if blend else None, weight, is_normal)
            tile = Image.frombytes('RGBA', (width, height), pixels)
            atlas.paste(tile, (x, y))
    return color_atlas, normal_atlas, rects
