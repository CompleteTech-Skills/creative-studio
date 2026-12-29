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
MASK_ALPHA = 128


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


def _sample(array, x, y, outside, np, links=None, corners=None, nearest=None, crossings=None):
    """Bilinear sample, optionally extending foreground from the padded EDT."""
    h, w = array.shape[:2]
    x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
    dx, dy = x - x0, y - y0
    result = np.zeros(x.shape + array.shape[2:], dtype=np.float64)
    for i, (ox, oy, weight) in enumerate(((0, 0, (1-dx)*(1-dy)), (1, 0, dx*(1-dy)),
                                           (0, 1, (1-dx)*dy), (1, 1, dx*dy))):
        if not weight.any():
            continue
        xx, yy = x0 + ox, y0 + oy
        valid = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        sy, sx = np.clip(yy, 0, h-1), np.clip(xx, 0, w-1)
        values = array[sy, sx]
        if links is not None:
            # A fractional shift can close a one-pixel gap. Neighboring
            # outputs along that axis then belong together only if they
            # share an inked source pixel in the bilinear filter.
            ink = valid & (weight > 0) & (values[:, :, 3] > 0)
            if ox == 0:
                links[0] |= (dx == 0) | ink
            if oy == 0:
                links[1] |= (dy == 0) | ink
        corner_weight = weight if corners is None else weight * corners[i]
        if nearest is not None:
            ny, nx, top, left, mask, other_fallback = nearest
            edge_share, core_opacity = crossings[i]
            alpha = values[..., 3]
            off_mask = ~valid | ~mask[sy, sx]
            if other_fallback:
                # Excess over a faint-only core belongs to the original ink.
                off_mask &= ~(valid & (core_opacity > 0) & (alpha > core_opacity))
            recover = (valid & off_mask & (alpha > 0) & (weight > 0)
                       & (edge_share > 0))
            extend = off_mask & ((corner_weight > 0) | recover)
            # Look up the actual positions, including those outside the canvas.
            py, px = yy[extend] + top, xx[extend] + left
            foreground = array[ny[py, px] - top, nx[py, px] - left]
            # Restore only the foreground excess above ink already blended
            # directly. A one-level crossing at the threshold has no extra
            # contrast to support opacity beyond the opposing core. As the
            # crossing gets stronger, let the foreground supply more opacity.
            recovered = foreground[recover[extend]]
            edge_alpha, core_alpha = alpha[recover], core_opacity[recover]
            contrast = (MASK_ALPHA - 1 - edge_alpha) + (core_alpha - MASK_ALPHA)
            excess = np.minimum(recovered[:, 3], core_alpha + contrast) - edge_alpha
            fraction = weight[recover] * edge_share[recover] * np.maximum(excess, 0) / recovered[:, 3]
            result[recover] += recovered * fraction[:, None]
            values[extend] = foreground
            valid |= extend
        if array.ndim == 3:
            valid, corner_weight = valid[..., None], corner_weight[..., None]
        result += np.where(valid, values, outside) * corner_weight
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


def _filter_groups(motion, shifts):
    """Keep corresponding rows or columns together on whole-pixel axes."""
    fx, fy = (_pixel_shift(d) % 1 for d in motion)
    (ax, ay), (bx, by) = [(x % 1.0, y % 1.0) for x, y in shifts]
    if fx and fy:
        filters = tuple(((1-x)*(1-y), x*(1-y), (1-x)*y, x*y)
                        for x, y in ((ax, ay), (bx, by)))
        yield (0, 1, 2, 3), 1., filters
    elif fx:
        for row, weight in enumerate((1-ay, ay)):
            yield (2*row, 2*row+1), weight, ((1-ax, ax), (1-bx, bx))
    elif fy:
        for col, weight in enumerate((1-ax, ax)):
            yield (col, col+2), weight, ((1-ay, ay), (1-by, by))
    else:
        for k, weight in enumerate(((1-ax)*(1-ay), ax*(1-ay), (1-ax)*ay, ax*ay)):
            yield (k,), weight, ((1.,), (1.,))


def _corner_weights(first, second, motion, shifts, alphas, np):
    """Split the filter between premultiplied ink and distance coverage."""
    def ratio(part, total):
        return np.divide(part, total, out=np.zeros_like(total), where=total > 0)

    matches = [[None]*4 for _ in range(2)]
    shared_empty = [[None]*4 for _ in range(2)]
    crossings = [[None]*4 for _ in range(2)]
    shared = total = 0.
    bx, by = (coordinate % 1.0 for coordinate in shifts[1])
    second_weights = ((1-bx)*(1-by), bx*(1-by), (1-bx)*by, bx*by)
    for group, weight, filters in _filter_groups(motion, shifts):
        if not weight and not any(second_weights[k] for k in group):
            continue
        # Each filter mixes the same classes with its own bilinear weights.
        # At an integer crossing the departing neighbor's weight tends to zero.
        faint, core = [], []
        core_alpha, faint_alpha = [], []
        for side, corners in enumerate((first, second)):
            weights = filters[side]
            solid = [w * (corners[k] == 2) for k, w in zip(group, weights)]
            fringe = [w * (corners[k] == 1) for k, w in zip(group, weights)]
            core.append(sum(solid))
            faint.append(sum(fringe))
            core_alpha.append(sum(w * alphas[side][k] for k, w in zip(group, solid)))
            faint_alpha.append(sum(w * alphas[side][k] for k, w in zip(group, fringe)))

        # Two sparse silhouettes can have equal weights yet be disjoint.
        # Only their combined coverage above one must overlap.
        shared_core = np.maximum(core[0] + core[1] - 1, 0)
        core_share = [ratio(shared_core, amount) for amount in core]
        core_opacity = [ratio(alpha, amount) for alpha, amount in zip(core_alpha, core)]
        shared_ink = shared_core
        edge_share = []
        for side in (0, 1):
            other = 1-side
            # A threshold crossing preserves the common opacity of the
            # overlapping edge and core. The excess follows the distance.
            overlap = np.maximum(faint[side] + core[other] - 1, 0)
            edge_opacity = ratio(faint_alpha[side], faint[side])
            common = overlap * np.minimum(edge_opacity, core_opacity[other])
            edge_share.append(ratio(common, faint_alpha[side]))
            core_share[other] += ratio(common, core_alpha[other])
            shared_ink = shared_ink + ratio(common, np.maximum(edge_opacity, core_opacity[other]))

        empty = [np.maximum(1-f-c, 0) for f, c in zip(faint, core)]
        occupied = 1 - empty[0] * empty[1]
        total += weight * occupied
        # Outside both cores, faint ink blends directly with faint ink or
        # transparency. Count each pairing once, even for fractional shifts.
        shared += weight * (shared_ink + faint[0] * faint[1]
                            + faint[0] * empty[1] + empty[0] * faint[1])

        for side, corners in enumerate((first, second)):
            other = 1-side
            # _sample supplies the corner's own weight, so a faint match
            # needs just the opposite filter's contribution.
            faint_share = 1 - core[other]
            for k in group:
                ink = corners[k]
                share = np.where(ink == 2, core_share[side], faint_share + edge_share[side])
                # An empty corner paired with faint ink contributes
                # transparent black, without extending a nearby core into it.
                share = np.where(ink == 0, faint[other], share)
                matches[side][k] = np.clip(share, 0, 1)
                shared_empty[side][k] = (ink == 0) * empty[other]
                crossings[side][k] = edge_share[side], core_opacity[other]

    # Shared transparent corners extend foreground in proportion to the
    # changing ink. Wholly empty filters still use the distance field.
    unchanged = np.clip(ratio(shared, total), 0, 1)
    changes = [[None if share is None else 1 - share - empty * unchanged
                for share, empty in zip(ink, blank)]
               for ink, blank in zip(matches, shared_empty)]
    return matches, changes, crossings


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
    masks, fallback = [], []
    for data in (aa, bb):
        mask = data[:, :, 3] >= MASK_ALPHA
        fallback.append(not mask.any())
        if fallback[-1]:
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
    motion = tuple(_pixel_shift(b - a) for a, b in zip(*centers)) if align_centroids else (0, 0)
    yy, xx = np.indices((h, w), dtype=float)
    blended = np.zeros((h, w, 4), dtype=float)
    links = np.zeros((2, h, w), dtype=bool)
    first_shift = tuple(_pixel_shift(-t * d) for d in motion)
    second_shift = tuple(first + int(d) if d % 1 == 0 else _pixel_shift((1-t) * d)
                         for first, d in zip(first_shift, motion))
    shifts = (first_shift, second_shift)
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
        matching, changing, crossings = _corner_weights(first, second, motion, shifts, alphas, np)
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
            # together so off-mask pixels do not attenuate the shape twice.
            extended += weight * _sample(rgba, x, y, 0, np, corners=changing[side],
                                         nearest=(ny, nx, top, left, mask, fallback[1-side]),
                                         crossings=crossings[side])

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
