"""Interpolate fixed-size RGBA drawings using centroid-aligned Euclidean SDFs.

``interpolate(a, b, t, align_centroids=True)`` accepts Pillow RGBA images and
returns an RGBA image. NumPy and Pillow are needed only when it is called.
Masks use alpha >= 128 (or positive alpha for entirely faint drawings). Empty
masks fade the nonempty image; endpoints retain every original byte. Matching
translated masks resample alpha to preserve subpixel coverage. A bounded separable
squared-distance transform avoids a pixel-by-pixel distance table.
"""
import math

MAX_PIXELS = 1_000_000
MAX_SIDE = 4096


def _edt_line(f, np):
    """Squared distance transform and nearest feature index in one dimension."""
    n = len(f)
    finite = np.flatnonzero(np.isfinite(f))
    if not len(finite):
        return np.full(n, np.inf), np.zeros(n, dtype=np.int32)
    v = np.empty(len(finite), dtype=np.int32)
    z = np.empty(len(finite) + 1, dtype=np.float64)
    k = 0
    v[0], z[0], z[1] = finite[0], -np.inf, np.inf
    for q in finite[1:]:
        s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * (q - v[k]))
        while s <= z[k]:
            k -= 1
            s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * (q - v[k]))
        k += 1
        v[k], z[k], z[k + 1] = q, s, np.inf
    distances = np.empty(n, dtype=np.float64)
    indices = np.empty(n, dtype=np.int32)
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        indices[q] = v[k]
        distances[q] = (q - v[k]) ** 2 + f[v[k]]
    return distances, indices


def _edt(features, np):
    """Return distances and nearest feature coordinates, with linear storage."""
    h, w = features.shape
    vertical = np.empty((h, w), dtype=np.float64)
    nearest_y = np.empty((h, w), dtype=np.int32)
    for x in range(w):
        vertical[:, x], nearest_y[:, x] = _edt_line(np.where(features[:, x], 0., np.inf), np)
    squared = np.empty((h, w), dtype=np.float64)
    nearest_x = np.empty((h, w), dtype=np.int32)
    for y in range(h):
        squared[y], nearest_x[y] = _edt_line(vertical[y], np)
    return np.sqrt(squared), nearest_y[np.arange(h)[:, None], nearest_x], nearest_x


def _sample(array, x, y, outside, np):
    """Bilinear sample with a constant outside the canvas."""
    h, w = array.shape[:2]
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    dx, dy = x - x0, y - y0
    result = np.zeros(x.shape + array.shape[2:], dtype=np.float64)
    for ox, oy, weight in ((0, 0, (1-dx)*(1-dy)), (1, 0, dx*(1-dy)),
                            (0, 1, (1-dx)*dy), (1, 1, dx*dy)):
        xx, yy = x0 + ox, y0 + oy
        valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        values = array[np.clip(yy, 0, h-1), np.clip(xx, 0, w-1)]
        if array.ndim == 3:
            valid, weight = valid[..., None], weight[..., None]
        result += np.where(valid, values, outside) * weight
    return result


def interpolate(a, b, t, align_centroids=True):
    """Morph two same-sized RGBA Pillow images at a finite time in [0, 1]."""
    import numpy as np
    from PIL import Image

    if not isinstance(a, Image.Image) or not isinstance(b, Image.Image) or a.mode != 'RGBA' or b.mode != 'RGBA':
        raise ValueError('both drawings must be RGBA images')
    if a.size != b.size or not all(a.size):
        raise ValueError('drawings must have equal nonzero dimensions')
    w, h = a.size
    if w * h > MAX_PIXELS or max(w, h) > MAX_SIDE:
        raise ValueError('canvas exceeds the inbetweener work limit')
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or not 0 <= t <= 1:
        raise ValueError('time must be finite and between 0 and 1')
    if t == 0:
        return a.copy()
    if t == 1:
        return b.copy()
    aa, bb = np.asarray(a), np.asarray(b)
    masks = []
    for data in (aa, bb):
        mask = data[:, :, 3] >= 128
        if not mask.any():
            mask = data[:, :, 3] > 0
        masks.append(mask)
    if not masks[0].any() or not masks[1].any():
        data, factor = (bb, t) if not masks[0].any() else (aa, 1-t)
        output = data.copy()
        output[:, :, 3] = np.rint(data[:, :, 3] * factor).astype(np.uint8)
        output[output[:, :, 3] == 0, :3] = 0
        return Image.fromarray(output, 'RGBA')

    # Equal silhouettes can be translated without losing fractional coverage to
    # interpolation of pixel-center signed distances.
    bounds = []
    for mask in masks:
        ys, xs = np.nonzero(mask)
        bounds.append((ys.min(), ys.max() + 1, xs.min(), xs.max() + 1))
    y0, y1, x0, x1 = bounds[0]
    v0, v1, u0, u1 = bounds[1]
    translated = (align_centroids and (y1-y0, x1-x0) == (v1-v0, u1-u0)
                  and np.array_equal(masks[0][y0:y1, x0:x1], masks[1][v0:v1, u0:u1]))

    centers = [(np.nonzero(mask)[1].mean(), np.nonzero(mask)[0].mean()) for mask in masks]
    target = tuple((1-t)*centers[0][i] + t*centers[1][i] for i in (0, 1))
    fields, colors, offsets = [], [], []
    for data, mask, center in zip((aa, bb), masks, centers):
        dx, dy = (center[0]-target[0], center[1]-target[1]) if align_centroids else (0, 0)
        # Cover every bilinear sampling neighbor, including outside the canvas.
        # The shifts are bounded by the canvas dimensions.
        left, right = max(1, math.ceil(-dx)), max(1, math.ceil(dx))
        top, bottom = max(1, math.ceil(-dy)), max(1, math.ceil(dy))
        padded = np.pad(mask, ((top, bottom), (left, right)))
        inside, _, _ = _edt(~padded, np)
        outside, ny, nx = _edt(padded, np)
        fields.append(inside - outside)
        offsets.append((left, top))
        # Extend visible colors to transparent pixels without using hidden RGB.
        ny = ny[top:top+h, left:left+w] - top
        nx = nx[top:top+h, left:left+w] - left
        visible = data[:, :, 3] > 0
        colors.append(np.where(visible[:, :, None], data[:, :, :3], data[ny, nx, :3]).astype(float))
    yy, xx = np.indices((h, w), dtype=float)
    sampled_fields, sampled_colors, sampled_alpha = [], [], []
    for field, color, center, data, (left, top) in zip(fields, colors, centers, (aa, bb), offsets):
        dx, dy = (center[0]-target[0], center[1]-target[1]) if align_centroids else (0, 0)
        sampled_fields.append(_sample(field, xx+dx+left, yy+dy+top, 0, np))
        if translated:
            sampled_alpha.append(_sample(data[:, :, 3], xx+dx, yy+dy, 0, np) / 255)
        # Clamp color samples at the canvas edge; alpha controls visibility.
        sampled_colors.append(_sample(color, np.clip(xx+dx, 0, w-1), np.clip(yy+dy, 0, h-1), 0, np))
    distance = (1-t)*sampled_fields[0] + t*sampled_fields[1]
    alpha = ((1-t)*sampled_alpha[0] + t*sampled_alpha[1] if translated
             else np.clip(distance + .5, 0, 1))
    rgb = (1-t)*sampled_colors[0] + t*sampled_colors[1]
    output = np.empty((h, w, 4), dtype=np.uint8)
    output[:, :, :3] = np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)
    if translated:
        # Largest remainders preserve the rounded total; stable order breaks ties.
        values = np.clip(alpha * 255, 0, 255)
        rounded = np.floor(values)
        count = int(np.rint(values.sum()) - rounded.sum())
        order = np.argsort(-(values - rounded).ravel(), kind='stable')
        rounded.flat[order[:count]] += 1
        output[:, :, 3] = rounded.astype(np.uint8)
    else:
        output[:, :, 3] = np.rint(alpha * 255).astype(np.uint8)
    output[output[:, :, 3] == 0, :3] = 0
    return Image.fromarray(output, 'RGBA')
