"""Plan bounded parameter sweeps and arrange supplied previews offline.

Results pair each planned parameter dictionary with a Pillow image and an
observed, nonnegative integer triangle count. This module does not render,
validate graphs, publish files, or infer geometry statistics.
"""
from copy import deepcopy
from itertools import product
import json
import math

from PIL import Image, ImageDraw, ImageFont

MAX_VARIANTS = 25
MAX_DIMENSION = 8192
MAX_PIXELS = 16_000_000
LABEL_HEIGHT = 24


def _json_value(value, depth=0):
    if depth > 64:
        raise ValueError('parameter nesting exceeds 64 levels')
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError('parameter numbers must be finite')
        return
    if isinstance(value, list):
        for item in value:
            _json_value(item, depth + 1)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            _json_value(item, depth + 1)
        return
    raise ValueError('parameters must be JSON values with string keys')


def _key(parameters):
    if not isinstance(parameters, dict) or not parameters or not all(
            isinstance(key, str) and key for key in parameters):
        raise ValueError('parameters must be a nonempty dictionary with named keys')
    _json_value(parameters)
    return json.dumps(parameters, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def plan_sweep(matrix, *, max_variants=MAX_VARIANTS):
    """Return parameter dictionaries in sorted-key, supplied-axis order.

    Axes are nonempty lists of distinct finite JSON values. Validate the full
    product before enumerating; a caller may select a smaller budget than 25.
    """
    if type(max_variants) is not int or not 1 <= max_variants <= MAX_VARIANTS:
        raise ValueError('max_variants must be an integer from 1 to 25')
    if not isinstance(matrix, dict) or not matrix or not all(
            isinstance(key, str) and key for key in matrix):
        raise ValueError('matrix must have named axes')
    names = sorted(matrix)
    count = 1
    for name in names:
        axis = matrix[name]
        if not isinstance(axis, list) or not axis:
            raise ValueError('each axis must be a nonempty list')
        count *= len(axis)
        if count > max_variants:
            raise ValueError('sweep exceeds max_variants')
        keys = []
        for value in axis:
            keys.append(_key({name: value}))
        if len(set(keys)) != len(keys):
            raise ValueError('axis values must be distinct')
    return [dict(zip(names, deepcopy(values))) for values in product(*(matrix[name] for name in names))]


def compose_contact_sheet(plan, results, *, columns=4):
    """Return (Pillow RGB sheet, grid records), matching results by parameters.

    Each result has ``parameters``, ``image`` and ``triangles`` keys. Images
    must have identical dimensions and counts must be supplied by the caller.
    Labels identify the one-based variant and count; grid coordinates are zero
    based and associate each label with its exact parameters. The caller owns
    the returned image and the input images.
    """
    if not isinstance(plan, list) or not 1 <= len(plan) <= MAX_VARIANTS:
        raise ValueError('plan must contain 1 to 25 variants')
    if type(columns) is not int or not 1 <= columns <= MAX_VARIANTS:
        raise ValueError('columns must be an integer from 1 to 25')
    keys = [_key(parameters) for parameters in plan]
    if len(set(keys)) != len(keys):
        raise ValueError('plan contains duplicate variants')
    if not isinstance(results, list) or len(results) != len(plan):
        raise ValueError('one result is required for each variant')
    by_key = {}
    size = None
    for result in results:
        if not isinstance(result, dict) or not {'parameters', 'image', 'triangles'} <= result.keys():
            raise ValueError('result requires parameters, image and triangles')
        key = _key(result['parameters'])
        if key in by_key or key not in keys:
            raise ValueError('duplicate or unexpected result')
        count, image = result['triangles'], result['image']
        if type(count) is not int or count < 0:
            raise ValueError('triangles must be a supplied nonnegative integer')
        if not isinstance(image, Image.Image) or image.width < 100 or image.height < 1:
            raise ValueError('preview must be a Pillow image at least 100 pixels wide')
        if size is None:
            size = image.size
        if image.size != size:
            raise ValueError('preview dimensions must match')
        by_key[key] = result
    width, height = size
    rows = (len(plan) + columns - 1) // columns
    canvas_width, canvas_height = columns * width, rows * (height + LABEL_HEIGHT)
    if (canvas_width > MAX_DIMENSION or canvas_height > MAX_DIMENSION or
            canvas_width * canvas_height > MAX_PIXELS):
        raise ValueError('contact sheet exceeds canvas bounds')
    font = ImageFont.load_default()
    # Keep labels legible and inside their cell even for unusually large counts.
    labels = [f"{i + 1}: {by_key[key]['triangles']} tris" for i, key in enumerate(keys)]
    if any(font.getlength(label) > width - 10 for label in labels):
        raise ValueError('preview width is too small for its label')
    sheet = Image.new('RGB', (canvas_width, canvas_height), 'white')
    draw = ImageDraw.Draw(sheet)
    grid = []
    for i, key in enumerate(keys):
        row, column = divmod(i, columns)
        x, y = column * width, row * (height + LABEL_HEIGHT)
        result = by_key[key]
        preview = result['image'].convert('RGBA')
        sheet.paste(preview, (x, y), preview)
        preview.close()
        draw.text((x + 5, y + height + 4), labels[i], fill='black', font=font)
        grid.append(dict(row=row, column=column, parameters=deepcopy(plan[i]),
                         triangles=result['triangles']))
    return sheet, grid
