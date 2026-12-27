"""Pack supplied RGB sRGB stereo images; no camera or file I/O is implied.

SBS/TB place the named eye first (left/top). Half resolution downsamples only
that layout's packing axis using a box filter. Dubois always takes the left eye
for the red-filter matrix and the right eye for the cyan-filter matrix.
"""
from PIL import Image
import numpy as np

from lookdev_textures import srgb_to_linear, linear_to_srgb

# Covers both input images and the output, before any temporary allocations.
MAX_TOTAL_PIXELS = 16_777_216
_LEFT = np.array(((.456100, .500484, .176381),
                  (-.040082, -.037824, -.015759),
                  (-.015216, -.020597, -.005469)))
_RIGHT = np.array(((-.043470, -.087939, -.001555),
                   (.378476, .733640, -.018450),
                   (-.072153, -.112961, 1.226400)))


def pack(left, right, *, mode, half=False, order='left-first'):
    """Return an RGB image from equally sized 8-bit RGB Pillow images.

    Inputs are interpreted as sRGB; alpha and other encodings must be handled
    by the caller. ``order`` controls layout placement, not anaglyph matrices.
    """
    if mode not in ('sbs', 'tb', 'anaglyph_dubois'):
        raise ValueError('unsupported stereo mode')
    if order not in ('left-first', 'right-first') or type(half) is not bool:
        raise ValueError('invalid eye order or half-resolution flag')
    if mode == 'anaglyph_dubois' and (half or order != 'left-first'):
        raise ValueError('anaglyph uses full-size left and right eyes')
    if not isinstance(left, Image.Image) or not isinstance(right, Image.Image):
        raise ValueError('eyes must be Pillow images')
    if left.mode != 'RGB' or right.mode != 'RGB' or left.size != right.size:
        raise ValueError('eyes must be equal-size RGB images')
    width, height = left.size
    if width < 1 or height < 1:
        raise ValueError('eyes must be nonempty')
    if half and ((mode == 'sbs' and width % 2) or (mode == 'tb' and height % 2)):
        raise ValueError('the halved axis must have an even dimension')
    output_size = ((width * (1 if half else 2), height) if mode == 'sbs' else
                   (width, height * (1 if half else 2)) if mode == 'tb' else (width, height))
    if 2 * width * height + output_size[0] * output_size[1] > MAX_TOTAL_PIXELS:
        raise ValueError('aggregate image pixel budget exceeded')

    if mode == 'anaglyph_dubois':
        result = Image.new('RGB', output_size)
        # Limit temporary floating point arrays for large images.
        for y in range(0, height, max(1, 65536 // width)):
            end = min(height, y + max(1, 65536 // width))
            box = (0, y, width, end)
            a = srgb_to_linear(np.asarray(left.crop(box), dtype=np.float64) / 255)
            b = srgb_to_linear(np.asarray(right.crop(box), dtype=np.float64) / 255)
            mixed = a @ _LEFT.T + b @ _RIGHT.T
            encoded = linear_to_srgb(mixed)
            pixels = np.rint(np.clip(encoded, 0, 1) * 255).astype(np.uint8)
            result.paste(Image.fromarray(pixels), (0, y))
        return result

    first, second = (left, right) if order == 'left-first' else (right, left)
    if half:
        eye_size = (width // 2, height) if mode == 'sbs' else (width, height // 2)
        first = first.resize(eye_size, Image.Resampling.BOX)
        second = second.resize(eye_size, Image.Resampling.BOX)
    result = Image.new('RGB', output_size)
    result.paste(first, (0, 0))
    result.paste(second, (first.width, 0) if mode == 'sbs' else (0, first.height))
    return result
