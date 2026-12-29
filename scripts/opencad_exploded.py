"""Calculate deterministic explosions from assembled world-space AABBs.

Each part has an id, bounds [minimum, maximum], optional parent id and axis.
A node with children is an assembly: its bounds locate its leader, and its
leaf descendants define its geometry. Offsets are world-space translations.
Unresolved leaf pairs refer to the full explosion, regardless of factor.
This calculation makes no claim about collision-free movement between states.
"""
import math
import sys
from collections import namedtuple
from fractions import Fraction


# Bound pair comparisons independently of the translation limit.
_MAX_PAIR_CHECKS = 250_000


def _finite(value):
    if not math.isfinite(value):
        raise ValueError("derived geometry must be finite")
    return value


def _check_extents(original_lo, original_hi, lo, hi):
    for a, b, left, right in zip(original_lo, original_hi, lo, hi):
        if a < b and left == right:
            raise ValueError("positive bounds extent collapsed after rounding")


_Face = namedtuple("_Face", "rounded exact")


def _face(bound, offset):
    # Applying a returned float offset converts an integer bound first.
    rounded = _finite(float(bound) + offset)
    exact = Fraction(bound) + Fraction(offset) if offset else Fraction(bound)
    return _Face(rounded, exact)


def _extreme(faces, choose):
    # Different leaves can supply the two extremes after conversion.
    return _Face(choose(f.rounded for f in faces), choose(f.exact for f in faces))


def _leader(node, offset):
    # Round each endpoint independently. Translation can cancel the large
    # part of a midpoint and expose bits lost in the rounded start.
    center = [(Fraction(a) + Fraction(b)) / 2 for a, b in zip(node['lo'], node['hi'])]
    try:
        end = [float(c + Fraction(d)) for c, d in zip(center, offset)]
    except OverflowError as exc:
        raise ValueError("derived geometry must be finite") from exc
    return {'start': [float(c) for c in center], 'end': end}


def _scaled_direction(vector):
    # Measure travel and retries by the largest component. The Euclidean
    # length of a diagonal move can overflow even when every offset fits.
    # A ratio can underflow even when the resulting translation is large enough
    # to separate the boxes along that axis.
    scale = Fraction(max(map(abs, vector)))
    if not scale:
        return None
    return tuple(Fraction(x) / scale for x in vector)


def _radial_direction(a, b):
    # Twice the center difference stays exact even when the two midpoints
    # round to the same float.
    delta = [(b_lo.exact + b_hi.exact) - (a_lo.exact + a_hi.exact)
             for a_lo, a_hi, b_lo, b_hi in zip(*a, *b)]
    return _scaled_direction(delta) or (1, 0, 0)


def _vector(value, label):
    if (not isinstance(value, (list, tuple)) or len(value) != 3 or
            any(isinstance(x, bool) or not isinstance(x, (int, float)) or
                not math.isfinite(x) for x in value)):
        raise ValueError(f'{label} must contain three finite numbers')
    return tuple(value)


def explode(parts, factor=1.0, *, clearance=0.01, max_moves=10000):
    """Return offsets, leader segments and overlapping leaf pairs.

    A fresh full explosion is calculated on every call, then scaled by factor.
    Input order breaks ties. At most 512 nodes and max_moves translations are
    allowed. Sibling comparisons are also bounded; remaining leaf overlaps
    are reported if either budget is exhausted. Overlap in either exact or
    float-translated bounds counts. Moves that cannot achieve the
    requested clearance after rounding raise ValueError, as do established
    gaps left short without an overlap after later moves. Rounding that
    collapses a positive leaf extent also raises ValueError.
    """
    if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(factor) or not 0 <= factor <= 1:
        raise ValueError('factor must be finite and between zero and one')
    if isinstance(clearance, bool) or not isinstance(clearance, (int, float)) or not math.isfinite(clearance) or clearance <= 0:
        raise ValueError('clearance must be finite and positive')
    clearance = Fraction(clearance)
    if isinstance(max_moves, bool) or not isinstance(max_moves, int) or max_moves < 0:
        raise ValueError('max_moves must be a nonnegative integer')
    if not isinstance(parts, (list, tuple)) or len(parts) > 512:
        raise ValueError('parts must be a sequence of at most 512 nodes')
    nodes = {}
    children = {None: []}
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError('each part must be a dictionary')
        key = part.get('id')
        if not isinstance(key, str) or not key or key in nodes:
            raise ValueError('part id must be a unique nonempty string')
        bounds = part.get('bounds')
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError('bounds must contain minimum and maximum vectors')
        lo, hi = (_vector(v, 'bounds') for v in bounds)
        if any(a > b for a, b in zip(lo, hi)):
            raise ValueError('bounds minimum exceeds maximum')
        _check_extents(lo, hi, tuple(map(float, lo)), tuple(map(float, hi)))
        axis = None
        if 'axis' in part:
            axis = _scaled_direction(_vector(part['axis'], 'axis'))
            if axis is None:
                raise ValueError('axis must be finite and nonzero')
        nodes[key] = {'lo': lo, 'hi': hi, 'axis': axis, 'parent': part.get('parent')}
        children[key] = []
    for key, node in nodes.items():
        parent = node['parent']
        if parent is not None and (not isinstance(parent, str) or parent not in nodes):
            raise ValueError(f'unknown parent for {key}')
        children[parent].append(key)
    order = []
    stack = list(reversed(children[None]))
    while stack:
        key = stack.pop()
        order.append(key)
        stack.extend(reversed(children[key]))
    if len(order) != len(nodes):
        raise ValueError('parent cycle detected')
    leaves, subtrees = {}, {}
    for key in reversed(order):
        subtrees[key] = [key] + [item for child in children[key] for item in subtrees[child]]
        leaves[key] = ([key] if not children[key] else
                       [item for child in children[key] for item in leaves[child]])
    offsets = {key: [0.0, 0.0, 0.0] for key in nodes}

    def translated_bounds(key, positions):
        node = nodes[key]
        offset = positions[key]
        lo = [_face(a, x) for a, x in zip(node["lo"], offset)]
        hi = [_face(b, x) for b, x in zip(node["hi"], offset)]
        # A wider sibling can hide a collapsed leaf in the group envelope.
        _check_extents(node["lo"], node["hi"],
                       [f.rounded for f in lo], [f.rounded for f in hi])
        return lo, hi

    def envelope(key, positions=offsets):
        boxes = [translated_bounds(k, positions) for k in leaves[key]]
        if len(boxes) == 1:
            return boxes[0]
        lows, highs = zip(*boxes)
        return ([_extreme(axis, min) for axis in zip(*lows)],
                [_extreme(axis, max) for axis in zip(*highs)])

    def overlap(a, b):
        # Test whole boxes independently. Mixing axes from different
        # representations could report an overlap that exists in neither.
        return (all(a[0][i].rounded < b[1][i].rounded and
                    b[0][i].rounded < a[1][i].rounded for i in range(3)) or
                all(a[0][i].exact < b[1][i].exact and
                    b[0][i].exact < a[1][i].exact for i in range(3)))

    def rounded_gap(left, right):
        # Float subtraction can round a short gap up to the clearance.
        return Fraction(right.rounded) - Fraction(left.rounded)

    def has_clearance(left, right):
        return rounded_gap(left, right) >= clearance and right.exact - left.exact >= clearance

    def separated(a, b):
        return any(has_clearance(a[1][i], b[0][i]) or
                   has_clearance(b[1][i], a[0][i]) for i in range(3))

    # Only moves establish clearance. Originally touching siblings may stay so.
    cleared_pairs = {key: {} for key in children}
    moves = 0
    pair_checks = 0

    def pass_level(siblings):
        nonlocal moves, pair_checks
        if len(siblings) < 2:
            return
        boxes = {key: envelope(key) for key in siblings}
        seen = set()
        while moves < max_moves and pair_checks < _MAX_PAIR_CHECKS:
            placement = tuple(tuple(offsets[leaf])
                              for key in siblings for leaf in leaves[key])
            if placement in seen:
                break
            seen.add(placement)
            before = moves
            for index, key in enumerate(siblings):
                for other in siblings[:index]:
                    if moves >= max_moves or pair_checks >= _MAX_PAIR_CHECKS:
                        return
                    pair_checks += 1
                    a, b = boxes[other], boxes[key]
                    if not overlap(a, b):
                        continue
                    direction = nodes[key]['axis']
                    if direction is None:
                        direction = _radial_direction(a, b)
                    distances = []
                    for i, component in enumerate(direction):
                        if not component:
                            continue
                        left, right = (a, b) if component > 0 else (b, a)
                        high, low = left[1][i], right[0][i]
                        # The rounded faces may already be apart even when
                        # the exact boxes overlap. Travel must cover both.
                        depth = max(rounded_gap(low, high), high.exact - low.exact)
                        distance = (depth + clearance) / abs(component)
                        distances.append((distance, i))
                    distance, axis = min(distances)
                    component = direction[axis]
                    side = 0 if component > 0 else 1
                    outward = math.inf if side == 0 else -math.inf
                    limit = None
                    for retries_left in range(7, -1, -1):
                        try:
                            delta = [float(distance * ratio) for ratio in direction]
                        except OverflowError as exc:
                            raise ValueError("derived geometry must be finite") from exc
                        proposed = {
                            descendant: [_finite(offset + step)
                                         for offset, step in zip(offsets[descendant], delta)]
                            for descendant in subtrees[key]
                        }
                        moved = envelope(key, proposed)
                        if separated(a, moved):
                            break
                        if limit is None:
                            # Allow up to one extra clearance along the limiting axis.
                            limit = min(distance + clearance / abs(component),
                                        Fraction(sys.float_info.max))
                        if distance >= limit or not retries_left:
                            break
                        # A shorter move can still round outward. Reserve the
                        # final attempt for the largest allowed distance.
                        if retries_left == 1:
                            distance = limit
                            continue
                        face = moved[side][axis]
                        left, right = (a[1][axis], face) if side == 0 else (face, a[0][axis])
                        target = None
                        if rounded_gap(left, right) < clearance:
                            target = math.nextafter(face.rounded, outward)
                            if not math.isfinite(target):
                                distance = limit
                                continue
                        exact_short = right.exact - left.exact < clearance
                        rounded_distance = float(distance)
                        travel = (math.nextafter(rounded_distance, math.inf)
                                  if rounded_distance <= distance else rounded_distance)
                        bound = "lo" if side == 0 else "hi"
                        for leaf in leaves[key]:
                            origin = nodes[leaf][bound][axis]
                            total = proposed[leaf][axis]
                            rounds_to_face = target is not None and float(origin) + total == face.rounded
                            sets_exact_face = exact_short and Fraction(origin) + Fraction(total) == face.exact
                            if not (rounds_to_face or sets_exact_face):
                                continue
                            inherited = Fraction(offsets[leaf][axis])
                            if rounds_to_face:
                                start = Fraction(float(origin)) + inherited
                                boundary = (Fraction(face.rounded) + Fraction(target)) / 2
                                threshold = (boundary - start) / component
                                # Cross the midpoint even when a tie rounds inward.
                                if threshold < limit:
                                    step = float(threshold)
                                    if step <= threshold:
                                        step = math.nextafter(step, math.inf)
                                    travel = max(travel, step)
                                else:
                                    travel = limit
                            # A large inherited offset can absorb a step in travel.
                            next_total = math.nextafter(total, outward)
                            if not math.isfinite(next_total):
                                travel = limit
                                break
                            travel = max(travel, (Fraction(next_total) - inherited) / component)
                        distance = Fraction(min(travel, limit))
                    if not separated(a, moved):
                        raise ValueError('requested clearance cannot be achieved after rounding')
                    # A common translation can round differently at each leaf.
                    # Recheck gaps still present before this move, since earlier
                    # child expansion may itself have introduced new overlaps.
                    for parent in subtrees[key]:
                        for left, right in cleared_pairs[parent]:
                            if pair_checks >= _MAX_PAIR_CHECKS:
                                return
                            pair_checks += 1
                            if (not separated(envelope(left, proposed), envelope(right, proposed))
                                    and separated(envelope(left), envelope(right))):
                                raise ValueError('nested clearance lost after rounding')
                    cleared_pairs[nodes[key]['parent']][other, key] = None
                    offsets.update(proposed)
                    boxes[key] = moved
                    moves += 1
            if moves == before:
                break

    # Move sibling groups before expanding children, then separate expanded
    # envelopes bottom-up. Repeated passes handle newly introduced overlaps.
    pass_level(children[None])
    for key in order:
        pass_level(children[key])
    for key in reversed(order):
        pass_level(children[key])
    pass_level(children[None])
    # Later sibling moves or child expansion can shorten an established
    # gap without causing another overlap. Audit once even on budget exits.
    # There are at most n*(n-1)/2 sibling pairs across the entire tree.
    final = {key: envelope(key) for key in order}
    for pairs in cleared_pairs.values():
        for left, right in pairs:
            a, b = final[left], final[right]
            if not overlap(a, b) and not separated(a, b):
                raise ValueError('sibling clearance lost after later moves')
    leaf_ids = [key for key in order if not children[key]]
    unresolved = [[a, b] for i, a in enumerate(leaf_ids) for b in leaf_ids[i + 1:]
                  if overlap(final[a], final[b])]
    scaled = {key: [x * factor for x in offsets[key]] for key in nodes}
    if 0 < factor < 1:
        for key in leaf_ids:
            translated_bounds(key, scaled)
    leaders = {key: _leader(node, scaled[key]) for key, node in nodes.items()}
    return {'offsets': scaled, 'leaders': leaders, 'unresolved': unresolved}
