"""Synthetic-testable rack-focus measurements on decoded scene-linear images.

Frames are rectangular 2D sequences of finite scene-linear luminance samples;
callers must decode and convert colour explicitly. Regions are boolean masks
named near, focal and far, and optional valid masks identify fully covered
pixels in each frame. The same pixels are used in both frames: a centre and
its entire 3x3 neighbourhood must lie inside the region and both valid masks.
At each eligible centre, sharpness is the mean squared five-point Laplacian
(left + right + up + down - 4*centre), in squared luminance units per pixel
spacing to the fourth power. Higher means more high-frequency content, not
necessarily better focus: texture, exposure, noise and motion affect the score.
Exact equal scores form ranking ties. At least four centres per region are
required. This measurement does not verify a renderer or artistic acceptance.
"""
from math import isfinite
from numbers import Real


_NAMES = ('near', 'focal', 'far')


def _grid(grid, name, shape=None, boolean=False):
    try:
        rows = [list(row) for row in grid]
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a rectangular 2D sequence') from None
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f'{name} must be a nonempty rectangular 2D sequence')
    if shape is not None and (len(rows), len(rows[0])) != shape:
        raise ValueError(f'{name} shape does not match frames')
    for row in rows:
        for value in row:
            if boolean:
                if not isinstance(value, bool):
                    raise ValueError(f'{name} must contain booleans')
            else:
                try:
                    good = not isinstance(value, bool) and isinstance(value, Real) and isfinite(value)
                except (OverflowError, ValueError):
                    good = False
                if not good:
                    raise ValueError(f'{name} must contain finite numeric samples')
    return rows


def measure_rack_focus(first, second, regions, valid_first=None, valid_second=None):
    """Return region scores, paired score changes, and descending tied rankings.

    ``regions`` must explicitly contain exactly the near, focal and far masks.
    Invalid samples are rejected even outside masks or valid coverage. Coverage
    masks must be boolean; partial coverage should be marked invalid by caller.
    """
    first = _grid(first, 'first frame')
    shape = len(first), len(first[0])
    second = _grid(second, 'second frame', shape)
    if not isinstance(regions, dict) or set(regions) != set(_NAMES):
        raise ValueError('regions must contain near, focal and far masks')
    masks = {name: _grid(regions[name], name, shape, True) for name in _NAMES}
    valid = [_grid(v, 'coverage', shape, True) if v is not None else
             [[True] * shape[1] for _ in range(shape[0])]
             for v in (valid_first, valid_second)]
    scores = [{}, {}]
    changes = {}
    for name in _NAMES:
        mask = masks[name]
        centres = [(y, x) for y in range(1, shape[0] - 1)
                   for x in range(1, shape[1] - 1)
                   if all(mask[y + dy][x + dx] and valid[0][y + dy][x + dx]
                          and valid[1][y + dy][x + dx]
                          for dy in (-1, 0, 1) for dx in (-1, 0, 1))]
        if len(centres) < 4:
            raise ValueError(f'{name} has insufficient interior pixels')
        for index, frame in enumerate((first, second)):
            try:
                terms = [float(frame[y][x-1]) + float(frame[y][x+1]) +
                         float(frame[y-1][x]) + float(frame[y+1][x]) -
                         4.0 * float(frame[y][x]) for y, x in centres]
                score = sum((v * v / len(centres) for v in terms))
            except (OverflowError, ValueError):
                raise ValueError('sharpness calculation overflowed') from None
            if not isfinite(score):
                raise ValueError('sharpness calculation overflowed')
            scores[index][name] = {'sharpness': score, 'interior_pixels': len(centres)}
        delta = scores[1][name]['sharpness'] - scores[0][name]['sharpness']
        if not isfinite(delta):
            raise ValueError('sharpness change overflowed')
        changes[name] = delta

    frames = []
    for values in scores:
        ranking = []
        for name in sorted(_NAMES, key=lambda n: -values[n]['sharpness']):
            if ranking and values[ranking[-1][0]]['sharpness'] == values[name]['sharpness']:
                ranking[-1].append(name)
            else:
                ranking.append([name])
        frames.append({'regions': values, 'ranking': ranking})
    return {'frames': frames, 'sharpness_changes': changes,
            'ranking_changed': frames[0]['ranking'] != frames[1]['ranking'],
            'backend_verified': False}
