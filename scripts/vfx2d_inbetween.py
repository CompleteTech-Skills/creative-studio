"""Interpolate fixed-size RGBA drawings using centroid-aligned Euclidean SDFs.

``interpolate(a, b, t, align_centroids=True)`` accepts Pillow RGBA images and
returns an RGBA image. NumPy and Pillow are needed only when it is called.
Masks use alpha >= 128 (or positive alpha for entirely faint drawings). Empty
masks fade the nonempty image; endpoints retain every original byte. Matching
translated masks and locally unchanged edges resample premultiplied RGBA.
Changing silhouettes use distance-based coverage scaled by interpolated
foreground opacity. A bounded separable squared-distance transform avoids
a pixel-by-pixel distance table.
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


def _sample(array, x, y, outside, np, links=None, corners=None, clamp=False):
    """Bilinear sample with a constant outside the canvas."""
    h, w = array.shape[:2]
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    dx, dy = x - x0, y - y0
    result = np.zeros(x.shape + array.shape[2:], dtype=np.float64)
    for i, (ox, oy, weight) in enumerate(((0, 0, (1-dx)*(1-dy)), (1, 0, dx*(1-dy)),
                                           (0, 1, (1-dx)*dy), (1, 1, dx*dy))):
        xx, yy = x0 + ox, y0 + oy
        valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        values = array[np.clip(yy, 0, h-1), np.clip(xx, 0, w-1)]
        if links is not None:
            # A fractional shift can close a one-pixel gap. Neighboring
            # outputs along that axis then belong together only if they
            # share an inked source pixel in the bilinear filter.
            ink = valid & (weight > 0) & (values[:, :, 3] > 0)
            if ox == 0:
                links[0] |= (dx == 0) | ink
            if oy == 0:
                links[1] |= (dy == 0) | ink
        if corners is not None:
            weight = weight * corners[i]
        if clamp:
            valid = np.ones_like(valid)
        if array.ndim == 3:
            valid, weight = valid[..., None], weight[..., None]
        result += np.where(valid, values, outside) * weight
    return result


def _pixel_shift(value):
    """Ignore centroid roundoff when identifying whole-pixel shifts."""
    nearest = round(value)
    return nearest if abs(value - nearest) < 1e-10 else value


def _corners(ink, dx, dy, np):
    """Return the four source values in bilinear sampling order."""
    # At an integral coordinate floor and ceil repeat the only neighbor.
    h, w = ink.shape
    x0, x1 = math.floor(dx), math.ceil(dx)
    y0, y1 = math.floor(dy), math.ceil(dy)
    left, top = max(0, -x0), max(0, -y0)
    padded = np.pad(ink, ((top, max(0, y1)), (left, max(0, x1))))
    return tuple(padded[y:y+h, x:x+w]
                 for y in (top+y0, top+y1) for x in (left+x0, left+x1))


def _corner_weights(first, second, motion, shifts, alphas, neighbors, np):
    """Split the filter between premultiplied ink and distance coverage."""
    tl, tr, bl, br = (a == b for a, b in zip(first, second))
    # Fractional motion gives the filters different weights along that
    # axis. Require a constant class across each such row or column, but
    # keep independent weights along any whole-pixel axis.
    if _pixel_shift(motion[0]) % 1:
        tl = tr = tl & tr & (first[0] == first[1])
        bl = br = bl & br & (first[2] == first[3])
    if _pixel_shift(motion[1]) % 1:
        tl = bl = tl & bl & (first[0] == first[2])
        tr = br = tr & br & (first[1] == first[3])

    # Shared transparent corners belong to the same edge as the ink.
    # Split their extended foreground in proportion to the changing ink
    # so even a tiny change cannot switch the whole edge to distance coverage.
    # Both filters have the same weight per group of aligned corners.
    aligned = (tl, tr, bl, br)
    shared = tuple(match & (ink != 0) for match, ink in zip(aligned, first))
    dx, dy = (d % 1 for d in shifts[0])
    weights = ((1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy)
    changed = sum(w * ~match for w, match in zip(weights, aligned))
    total = changed + sum(w * ink for w, ink in zip(weights, shared))
    # Wholly empty filters continue to use the distance field.
    fraction = np.divide(changed, total, out=np.ones_like(total, dtype=float), where=total > 0)
    extended = tuple(np.where(match & (ink == 0), fraction, ~match)
                     for match, ink in zip(aligned, first))
    matches = [list(shared), list(shared)]
    changes = [list(extended), list(extended)]

    # When one filter sees a uniform ink class, the other filter can
    # contribute just the matching part of its footprint. This avoids an
    # abrupt change when a tiny neighbor enters at an integer crossing.
    fractional = [bool(_pixel_shift(d) % 1) for d in motion]
    for axis in (0, 1):
        if not fractional[axis]:
            continue
        groups = ((0, 1), (2, 3)) if axis == 0 else ((0, 2), (1, 3))
        portions = [d[axis] % 1 for d in shifts]
        for i, j in groups:
            for uniform, mixed in ((0, 1), (1, 0)):
                classes = (first, second)
                u, m = classes[uniform], classes[mixed]
                eligible = (u[i] == u[j]) & (u[i] != 0) & (m[i] != m[j])
                if fractional[1-axis]:
                    # Keep the perpendicular filter in one class in each
                    # image; opposite diagonal marks are not corresponding.
                    other_i, other_j = (i ^ 2, j ^ 2) if axis == 0 else (i ^ 1, j ^ 1)
                    eligible &= ((u[i] == u[other_i]) & (u[j] == u[other_j]) &
                                 (m[i] == m[other_i]) & (m[j] == m[other_j]))
                mi, mj = m[i] == u[i], m[j] == u[i]
                amount = (1-portions[mixed]) * mi + portions[mixed] * mj
                for k, same in ((i, mi), (j, mj)):
                    matches[uniform][k] = np.where(eligible, amount, matches[uniform][k])
                    matches[mixed][k] = np.where(eligible, same, matches[mixed][k])
                    changes[uniform][k] = np.where(eligible, 1-amount, changes[uniform][k])
                    changes[mixed][k] = np.where(eligible, 1-same.astype(float), changes[mixed][k])

    if all(fractional):
        classes = (first, second)
        for uniform, mixed in ((0, 1), (1, 0)):
            u, m = classes[uniform], classes[mixed]
            eligible = (u[0] != 0)
            for k in range(1, 4):
                eligible &= u[k] == u[0]
            mx, my = (d % 1 for d in shifts[mixed])
            weights = ((1-mx)*(1-my), mx*(1-my), (1-mx)*my, mx*my)
            same = [corner == u[0] for corner in m]
            amount = sum(w * match for w, match in zip(weights, same))
            for k in range(4):
                matches[uniform][k] = np.where(eligible, amount, matches[uniform][k])
                matches[mixed][k] = np.where(eligible, same[k], matches[mixed][k])
                changes[uniform][k] = np.where(eligible, 1-amount, changes[uniform][k])
                changes[mixed][k] = np.where(eligible, 1-same[k].astype(float), changes[mixed][k])

    # A faint pixel next to the core and its corresponding core pixel share
    # their common opacity; only the excess follows the changing distance.
    # Fractional filters must retain the same classes across each axis.
    for k in range(4):
        a, b = alphas[0][k].astype(float), alphas[1][k].astype(float)
        crossing = (((first[k] == 1) & (second[k] == 2) & neighbors[0][k]) |
                    ((first[k] == 2) & (second[k] == 1) & neighbors[1][k]))
        for axis in (0, 1):
            if fractional[axis]:
                other = k ^ (1 if axis == 0 else 2)
                crossing &= (first[k] == first[other]) & (second[k] == second[other])
        common = np.minimum(a, b)
        for side, alpha in enumerate((a, b)):
            part = np.divide(common, alpha, out=np.zeros_like(common), where=alpha > 0)
            matches[side][k] = np.where(crossing, part, matches[side][k])
            changes[side][k] = np.where(crossing, 1-part, changes[side][k])
    return matches, changes


def _footprints(visible, np, links=None):
    """Label connected ink, including the whole pixels between fractional edges."""
    # Give each horizontal run a label, then join overlapping runs in
    # consecutive rows. Only the first pixel of each overlap needs a union.
    left, above = (visible, visible) if links is None else links
    starts = visible.copy()
    starts[:, 1:] &= ~(visible[:, :-1] & left[:, 1:])
    runs = starts.cumsum(dtype=np.int32).reshape(visible.shape)
    parents = list(range(int(runs[-1, -1]) + 1))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    overlap = visible[:-1] & visible[1:] & above[1:]
    overlap[:, 1:] &= ~overlap[:, :-1] | starts[:-1, 1:] | starts[1:, 1:]
    for upper, lower in zip(runs[:-1][overlap].tolist(), runs[1:][overlap].tolist()):
        parents[root(lower)] = root(upper)
    labels = np.asarray([root(i) for i in range(len(parents))], dtype=np.int32)[runs]
    labels[~visible] = 0
    return labels


def _balance(rows, cols, fractions, marks, round_up, np):
    """Round a sparse grid with shared rows and one set of columns per mark."""
    # Group column slack by footprint. Each mark gets a slack row whose
    # last entry is its fractional total. An integral mark therefore cannot
    # give coverage to another mark through a shared row.
    width = int(cols.max()) + 1
    keys, local = np.unique(marks * width + cols, return_inverse=True)
    row_sums = np.bincount(rows, fractions)
    col_sums = np.bincount(local, fractions)
    mark_sums = np.bincount(marks, fractions)
    h, w, count = len(row_sums), len(col_sums), len(mark_sums)
    total = fractions.sum()
    # The final row joins the two slack columns, giving a single corner
    # that controls nearest rounding of the canvas total.
    left = np.concatenate((rows, np.arange(h), h + keys // width,
                           h + np.arange(count), [h + count, h + count]))
    right = np.concatenate((local, np.full(h, w), np.arange(w),
                            np.full(count, w + 1), [w + 1, w]))
    weights = np.concatenate((fractions, -row_sums % 1, -col_sums % 1,
                              mark_sums % 1, [-total % 1, total % 1]))

    # Fractional pixels are edges between row and column vertices. Every
    # nonempty vertex has at least two edges since its sum is integral.
    # Follow edges until a vertex repeats, then transfer equal amounts
    # around the even cycle. At least one edge becomes integral each time.
    split = h + count + 1
    right += split
    corner = len(weights) - 1
    adjacent = [[] for _ in range(split + w + 2)]
    epsilon = 1e-9
    for edge in np.flatnonzero((weights > epsilon) & (weights < 1 - epsilon)).tolist():
        adjacent[left[edge]].append(edge)
        adjacent[right[edge]].append(edge)
    weights = weights.tolist()
    # When several marks use the same canvas column, prefer cycle
    # directions that cancel their accumulated column slack errors.
    shared = w > len(np.unique(cols))
    slack = len(fractions) + h
    columns = (keys % width).tolist()
    error = [0.] * width

    position = [-1] * len(adjacent)
    for start in range(split):
        path = [start]
        edges = []
        position[start] = 0
        while path:
            vertex = path[-1]
            neighbors = adjacent[vertex]
            incoming = edges[-1] if edges else None
            while neighbors:
                # Leave the incoming edge available for later cycles.
                index = -2 if neighbors[-1] == incoming else -1
                if len(neighbors) < -index:
                    break
                edge = neighbors[index]
                if epsilon < weights[edge] < 1 - epsilon:
                    break
                del neighbors[index]
            if not neighbors or neighbors == [incoming]:
                position[path.pop()] = -1
                if edges:
                    # A dangling edge is possible only from accumulated
                    # floating-point error. Retire it at both endpoints.
                    weights[incoming] = round(weights[incoming])
                    edges.pop()
                continue

            other = right[edge] if vertex < split else left[edge]
            edges.append(edge)
            begin = position[other]
            if begin < 0:
                position[other] = len(path)
                path.append(other)
                continue

            plus, minus = edges[begin::2], edges[begin+1::2]
            # Prefer the smaller adjustment unless the corner dictates
            # the direction needed for the nearest (ties-to-even) total.
            forward = min(1 - max(weights[i] for i in plus), min(weights[i] for i in minus))
            backward = min(1 - max(weights[i] for i in minus), min(weights[i] for i in plus))
            change = {}
            if shared:
                for group, sign in ((plus, 1), (minus, -1)):
                    for i in group:
                        if slack <= i < slack + w:
                            col = columns[i - slack]
                            change[col] = change.get(col, 0) + sign
            if corner in plus:
                reverse = not round_up
            elif corner in minus:
                reverse = round_up
            elif change:
                def cost(step):
                    return sum((error[c] + step*d)**2 for c, d in change.items())
                reverse = cost(-backward) < cost(forward)
            else:
                reverse = backward < forward
            for col, delta in change.items():
                error[col] += delta * (-backward if reverse else forward)
            if reverse:
                plus, minus = minus, plus
            amount = backward if reverse else forward
            for index in plus:
                weights[index] += amount
            for index in minus:
                weights[index] -= amount
            # Retain the prefix up to the first saturated edge.
            while epsilon < weights[edges[begin]] < 1 - epsilon:
                begin += 1
            for node in path[begin+1:]:
                position[node] = -1
            del path[begin+1:]
            del edges[begin:]

    return np.rint(weights[:len(fractions)])


def _round_alpha(alpha, np, links=None):
    """Preserve integral footprint totals and balance their rows and columns."""
    values = np.clip(alpha, 0, 255)
    whole = np.floor(values)
    rows, cols = np.nonzero(values != whole)
    if not len(rows):
        return whole
    fractions = values[rows, cols] - whole[rows, cols]
    round_up = round(values.sum()) > whole.sum() + math.floor(fractions.sum())
    labels = _footprints(values > 1e-9, np, links)[rows, cols]
    # A single fractional pixel already rounds within its mark's bounds.
    # Such pixels need no extra slack rows or columns.
    labels[np.bincount(labels)[labels] == 1] = 0
    # Use canvas-wide line sums whenever they respect each footprint.
    # Otherwise constrain the marks explicitly, keeping one axis global.
    # Check both orientations before accepting any drift on the other axis.
    best = math.inf
    for shared, local in ((rows, cols), (cols, rows)):
        candidate = _balance(shared, local, fractions, np.zeros_like(labels), round_up, np)
        errors = np.bincount(labels, candidate - fractions)
        if np.all(np.abs(errors[1:]) < 1 - 1e-9):
            rounded = candidate
            break
        _, marks = np.unique(labels, return_inverse=True)
        candidate = _balance(shared, local, fractions, marks, round_up, np)
        drift = np.abs(np.bincount(local, candidate - fractions)).max()
        if drift < best:
            rounded, best = candidate, drift
        if best < 1 - 1e-9:
            break
    whole[rows, cols] += rounded
    return whole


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
    translated = (np.array_equal(masks[0], masks[1]) or
                  (align_centroids and (y1-y0, x1-x0) == (v1-v0, u1-u0)
                   and np.array_equal(masks[0][y0:y1, x0:x1], masks[1][v0:v1, u0:u1])))

    centers = [(np.nonzero(mask)[1].mean(), np.nonzero(mask)[0].mean()) for mask in masks]
    motion = tuple(b - a for a, b in zip(*centers)) if align_centroids else (0, 0)
    yy, xx = np.indices((h, w), dtype=float)
    blended = np.zeros((h, w, 4), dtype=float)
    links = np.zeros((2, h, w), dtype=bool)
    shifts = [tuple(_pixel_shift(offset * d) for d in motion) for offset in (-t, 1-t)]
    matching = None
    if not translated:
        distance = np.zeros((h, w), dtype=float)
        extended = np.zeros_like(blended)
        classes = [(data[:, :, 3] > 0).astype(np.uint8) + mask.astype(np.uint8)
                   for data, mask in zip((aa, bb), masks)]
        first, second = (_corners(ink, dx, dy, np)
                         for ink, (dx, dy) in zip(classes, shifts))
        alphas = [_corners(data[:, :, 3], dx, dy, np)
                  for data, (dx, dy) in zip((aa, bb), shifts)]
        neighbors = []
        for mask, (dx, dy) in zip(masks, shifts):
            padded = np.pad(mask, 1)
            adjacent = np.zeros_like(mask)
            for oy in range(3):
                for ox in range(3):
                    adjacent |= padded[oy:oy+h, ox:ox+w]
            neighbors.append(_corners(adjacent, dx, dy, np))
        matching, changing = _corner_weights(first, second, motion, shifts, alphas, neighbors, np)
    for side, (data, mask, (dx, dy), weight) in enumerate(zip((aa, bb), masks, shifts, (1-t, t))):
        x, y = xx + dx, yy + dy
        # Sample before extending colors so unchanged, antialiased edges
        # retain their own opacity, even below the binary mask threshold.
        rgba = data.astype(float)
        rgba[:, :, :3] *= rgba[:, :, 3:]
        blended += weight * _sample(rgba, x, y, 0, np, links, corners=matching[side] if matching is not None else None)
        if not translated:
            # Cover every bilinear sampling neighbor, including outside the canvas.
            left, right = max(1, math.ceil(-dx)), max(1, math.ceil(dx))
            top, bottom = max(1, math.ceil(-dy)), max(1, math.ceil(dy))
            padded = np.pad(mask, ((top, bottom), (left, right)))
            inside, _, _ = _edt(~padded, np)
            outside, ny, nx = _edt(padded, np)
            distance += weight * _sample(inside - outside, x+left, y+top, 0, np)
            # The field supplies coverage. Extend foreground opacity and color
            # together so transparent pixels do not attenuate the shape twice.
            ny = ny[top:top+h, left:left+w] - top
            nx = nx[top:top+h, left:left+w] - left
            hidden = data[:, :, 3] == 0
            rgba[hidden] = rgba[ny[hidden], nx[hidden]]
            extended += weight * _sample(rgba, x, y, 0, np, corners=changing[side], clamp=True)

    if not translated:
        coverage = np.clip(distance + .5, 0, 1)
        blended += extended * coverage[..., None]

    alpha = blended[:, :, 3]
    rgb = blended[:, :, :3]
    np.divide(rgb, alpha[..., None], out=rgb, where=alpha[..., None] > 0)
    output = np.empty((h, w, 4), dtype=np.uint8)
    output[:, :, :3] = np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)
    output[:, :, 3] = _round_alpha(alpha, np, links)
    output[output[:, :, 3] == 0, :3] = 0
    return Image.fromarray(output, 'RGBA')
