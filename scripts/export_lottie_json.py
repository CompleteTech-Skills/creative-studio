"""Export the static, per-bone subset of validated 2D vector rigs to Lottie v5.

Inputs must already satisfy vector_rig2d_contracts.validate_contract. This module
performs the additional cross-document and representability checks needed for export.
"""
from __future__ import annotations

import math
import re
from fractions import Fraction


def _property(value):
    return {'a': 0, 'k': value}


def _transform(anchor, position, scale, rotation):
    return {'a': _property(anchor), 'p': _property(position), 's': _property(scale),
            'r': _property(rotation), 'o': _property(100)}


def _multiply(left, right):
    a, b, c, d = left
    e, f, g, h = right
    return [a*e+c*f, b*e+d*f, a*g+c*h, b*g+d*h]


def _apply(matrix, point):
    a, b, c, d, e, f = matrix
    x, y = point
    return [a*x + c*y + e, b*x + d*y + f]


def _compose(parent, child):
    return _multiply(parent[:4], child[:4]) + _apply(parent, child[4:])


class _Bound:
    """Rational midpoint and absolute error through affine composition."""

    def __init__(self, value, error=0):
        self.value = value
        self.error = error

    def __neg__(self):
        return _Bound(-self.value, self.error)

    def __add__(self, other):
        if not isinstance(other, _Bound):
            other = _Bound(other)
        return _Bound(self.value + other.value, self.error + other.error)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __abs__(self):
        return abs(self.value) + self.error

    def __mul__(self, other):
        if not isinstance(other, _Bound):
            other = _Bound(other)
        error = abs(self.value)*other.error + self.error*abs(other)
        return _Bound(self.value*other.value, error)

    __rmul__ = __mul__


def _rotation_components(rotation):
    # Reduce the exact degree value before converting to radians. In
    # particular, quarter turns have no residual or uncertainty.
    degrees = Fraction(rotation)
    turns = round(degrees / 90)
    remainder = degrees - 90*turns
    if not remainder:
        return ((1, 0), (0, 1), (-1, 0), (0, -1))[turns % 4]

    # Fixed-point Taylor sums on [-pi/4, pi/4], independent of platform
    # libm. The truncated pi and rounding x cost < 1 unit together.
    unit = 10**36
    pi = 3141592653589793238462643383279502884
    x = round(remainder * pi / 180)

    def series(start, term):
        total = term
        for n in range(start + 2, 37, 2):
            term = (-term*x*x) // (unit*unit*n*(n-1))
            total += term
        # Each recurrence contracts previous error by at least half and
        # adds < 1 unit. At most 19 terms each err by < 2 units, the
        # omitted tail is < 1/37!, and sin and cos are 1-Lipschitz.
        return _Bound(Fraction(total, unit), Fraction(40, unit))

    c, s = series(0, unit), series(1, x)
    return ((c, s), (-s, c), (-c, -s), (s, -c))[turns % 4]


def _reconstruct(anchor, position, scale, rotation):
    cosine, sine = _rotation_components(rotation)
    sx, sy = (Fraction(value)/100 for value in scale)
    linear = [cosine*sx, sine*sx, -sine*sy, cosine*sy]
    offset = _apply(linear + [0, 0], list(map(Fraction, anchor)))
    return linear + [Fraction(p) - v for p, v in zip(position, offset)]


def _check_precision(error_sq, what, stroke_sq=0, turn_sq=0):
    # Compare the sum of the lengths to 0.001 pixels without rounding.
    tolerance_sq = Fraction(1, 1_000_000)
    if turn_sq:
        # Square sqrt(error_sq) + sqrt(stroke_sq) <= tolerance - sqrt(turn_sq).
        # This leaves another comparison of two radicals against a rational.
        remaining = tolerance_sq + turn_sq - error_sq - stroke_sq
        if turn_sq > tolerance_sq or remaining < 0:
            raise ValueError(f'{what} loses precision at composition scale')
        error_sq, stroke_sq = 4 * error_sq * stroke_sq, 4 * tolerance_sq * turn_sq
        tolerance_sq = remaining**2
    remaining = tolerance_sq - error_sq - stroke_sq
    if remaining < 0 or remaining**2 < 4 * error_sq * stroke_sq:
        raise ValueError(f'{what} loses precision at composition scale')


def _handle_offset(vertex, key):
    return [h - p for p, h in zip(vertex['point'], vertex[key])]


def _controls(vertex):
    """Pair each absolute control with its recovery from Lottie's rounded offset."""
    point = list(map(Fraction, vertex['point']))

    def handle(key):
        offsets = _handle_offset(vertex, key)
        return list(map(Fraction, vertex[key])), [p + Fraction(d) for p, d in zip(point, offsets)]

    return (point, point), handle('handle_in'), handle('handle_out')


def _tangent(point, near, far, end):
    # At either end of a cubic, look inward to the first distinct control
    # or the opposite endpoint. Rounding can change which one that is.
    for control in (near, far, end):
        if control != point:
            return control[0] - point[0], control[1] - point[1]
    return 0, 0


def _turn_error_sq(before, after):
    """Upper bound on squared distance between two unit tangents."""
    if before == after:
        return 0
    x, y = before
    u, v = after
    if x*u + y*v <= 0:
        return 4
    # For acute angles, 2(1 - cos) <= 2 sin².
    return 2 * (x*v - y*u)**2 / ((x*x + y*y) * (u*u + v*v))


def _uses_miter(left, right, limit_sq):
    # Both directions point away from the join. A miter fits when the
    # cosine of their angle is <= 1 - 2/limit². Compare signed squares.
    x, y = left
    u, v = right
    dot = x*u + y*v
    cutoff = 1 - 2 / limit_sq
    return dot*abs(dot) <= cutoff*abs(cutoff) * (x*x + y*y) * (u*u + v*v)


def _stroke_turn_sq(vertices, closed, stroke):
    """Bound cap and join displacement in units of the stroke radius."""
    if all(a == b for vertex in vertices for a, b in vertex):
        return 0
    segments = []
    for i in range(len(vertices) if closed else len(vertices) - 1):
        p, _, outgoing = vertices[i]
        q, incoming, _ = vertices[(i + 1) % len(vertices)]
        start = tuple(_tangent(*cubic) for cubic in zip(p, outgoing, incoming, q))
        end = tuple(_tangent(*cubic) for cubic in zip(q, incoming, outgoing, p))
        if start[0] != (0, 0):  # Skip constant cubics when finding adjacent tangents.
            segments.append((start, end))

    turn_sq = max((_turn_error_sq(*pair) for segment in segments for pair in segment), default=0)
    if not turn_sq:
        return 0
    # A square corner rotates at sqrt(2) times the radius.
    bound = turn_sq * (2 if not closed and stroke['cap'] == 'square' else 1)
    if stroke['join'] == 'miter':
        limit_sq = Fraction(stroke['miter_limit'])**2
        for i in range(0 if closed else 1, len(segments)):
            left, right = segments[i-1][1], segments[i][0]
            before, after = (_uses_miter(a, b, limit_sq) for a, b in zip(left, right))
            if before != after:
                # Crossing the cutoff replaces the tip with a bevel.
                return max(bound, 4 * limit_sq)
            if before:
                # The tip is 2n/|n|² for the sum n of the unit normals.
                # Its change is 2|n-n'|/(|n||n'|), with |n| >= 2/limit.
                change_sq = max(_turn_error_sq(*left), _turn_error_sq(*right))
                bound = max(bound, min(4 * limit_sq, limit_sq**2 * change_sq))
    return bound


def _stroke_errors_sq(stroke, contour, source, emitted, vertices):
    if not stroke:
        return 0, 0
    # Bound the local offset from the centerline in units of half-width.
    # Square cap corners reach sqrt(2), and only joins can reach the miter limit.
    reach_sq = 2 if not contour['closed'] and stroke['cap'] == 'square' else 1
    if stroke['join'] == 'miter' and (contour['closed'] or len(contour['vertices']) > 2):
        reach_sq = max(reach_sq, Fraction(stroke['miter_limit'])**2)
    # Split the displacement into a change of matrix at the recovered
    # offset and a change of offset under the original world matrix.
    radius_sq = (Fraction(stroke['width']) / 2)**2
    linear_sq = sum(abs(e - s)**2 for e, s in zip(emitted[:4], source[:4]))
    turn_sq = _stroke_turn_sq(vertices, contour['closed'], stroke)
    if turn_sq:
        turn_sq *= sum(s*s for s in source[:4])
    return linear_sq * reach_sq * radius_sq, turn_sq * radius_sq


def _check_stroke_transform(stroke, source, fit):
    if not stroke or stroke['width_mode'] == 'transform':
        return
    # Even an exactly reconstructed layer scales its stroke. Check the exact
    # world columns before rounding can hide a change in width.
    a, b, c, d = source[:4]
    scale_sq = a*a + b*b
    similar = scale_sq > 0 and scale_sq == c*c + d*d and a*c + b*d == 0
    if stroke['width_mode'] == 'uniform' and not similar:
        raise ValueError('Uniform stroke under nonuniform transform is unsupported')
    if stroke['width_mode'] == 'fixed' and (not similar or scale_sq != Fraction(fit)**2):
        raise ValueError('Fixed stroke under scaling is unsupported')


def _check_artwork(paths, bones, transforms, fit):
    # Bones need not be in parent order. Compose both chains once, including
    # the translations of descendants of a rounded rotation or scale.
    worlds = {}
    for path in paths:
        current = path['bone']
        chain = []
        while current is not None and current not in worlds:
            chain.append(current)
            current = bones[current]['parent']
        for key in reversed(chain):
            source, emitted = transforms[key]
            if current is not None:
                parent, exported_parent = worlds[current]
                source = _compose(parent, source)
                emitted = _compose(exported_parent, emitted)
            worlds[key] = source, emitted
            current = key
        source, emitted = worlds[path['bone']]
        _check_stroke_transform(path['stroke'], source, fit)
        for contour in path['outline']:
            # A Bezier curve's error is bounded by its largest control point error.
            error_sq = 0
            vertices = []
            for vertex in contour['vertices']:
                controls = _controls(vertex)
                if path['stroke']:
                    vertices.append(controls)
                for original, recovered in controls:
                    x, y = _apply(source, original)
                    u, v = _apply(emitted, recovered)
                    error_sq = max(error_sq, abs(u - x)**2 + abs(v - y)**2)
            stroke_sq, turn_sq = _stroke_errors_sq(path['stroke'], contour, source, emitted, vertices)
            _check_precision(error_sq, 'Path geometry', stroke_sq, turn_sq)


def _color(value):
    return [int(value[i:i+2], 16) / 255 for i in (1, 3, 5)] + [1]


def _shape(path):
    items = []
    for contour in path['outline']:
        vertices = contour['vertices']
        points = [v['point'][:] for v in vertices]
        def offsets(handle):
            return [_handle_offset(v, handle) for v in vertices]
        items.append({'ty': 'sh', 'ks': _property({'v': points, 'i': offsets('handle_in'),
                                                    'o': offsets('handle_out'), 'c': contour['closed']})})
    stroke = path['stroke']
    if stroke is not None:
        items.append({'ty': 'st', 'c': _property(_color(stroke['color'])), 'o': _property(stroke['opacity']*100),
                      'w': _property(stroke['width']), 'lc': {'butt': 1, 'round': 2, 'square': 3}[stroke['cap']],
                      'lj': {'miter': 1, 'round': 2, 'bevel': 3}[stroke['join']], 'ml': stroke['miter_limit']})
    fill = path['fill']
    if fill is not None:
        items.append({'ty': 'fl', 'c': _property(_color(fill['color'])), 'o': _property(fill['opacity']*100),
                      'r': {'nonzero': 1, 'evenodd': 2}[fill['rule']]})
    items.append({'ty': 'tr', **_transform([0, 0], [0, 0], [100, 100], 0)})
    return {'ty': 'gr', 'nm': path['id'], 'it': items}


def export_lottie(rig, profile, clip=None):
    """Return a static composition, or animate it from a validated puppet clip."""
    if profile['layer_mapping']['mode'] != 'per-bone':
        raise ValueError('Only per-bone layers are supported')
    if rig['omitted_features']:
        raise ValueError('Omitted SVG features cannot be exported')
    bones = {bone['id']: bone for bone in rig['bones']}
    names = {item['rig_id']: item['layer_name'] for item in profile['layer_mapping']['names']}
    if not set(names) <= set(bones):
        raise ValueError('Layer mapping references an unknown bone')
    names = {bone_id: names.get(bone_id, bone_id) for bone_id in bones}
    if len(set(names.values())) != len(names):
        raise ValueError('Duplicate resolved layer name')
    indices = {bone['id']: i + 1 for i, bone in enumerate(rig['bones'])}
    # A layer is indivisible: paths on one bone must form one contiguous run.
    seen, previous = set(), None
    for path in rig['paths']:
        bone = path['bone']
        if bone != previous:
            if bone in seen:
                raise ValueError('Per-bone layers cannot preserve interleaved paths')
            seen.add(bone)
            previous = bone
    x, y, width, height = rig['view_box']
    fit = min(profile['width']/width, profile['height']/height)
    if not math.isfinite(fit):
        raise ValueError('Non-finite view box fit')
    padding = [(profile['width']-width*fit)/2, (profile['height']-height*fit)/2]
    local = {}
    for bone in rig['bones']:
        a, b, c, d, e, f = bone['matrix']
        sx = math.hypot(a, b)
        # Even tiny discarded shear can be magnified by an ancestor. Require
        # exactly orthogonal input columns, using exact arithmetic on the input
        # numbers so cancellation or underflow cannot hide a nonzero dot product.
        fa, fb, fc, fd = map(Fraction, (a, b, c, d))
        determinant = fa*fd - fb*fc
        if not determinant or fa*fc + fb*fd:
            raise ValueError('Sheared or singular bone transform is unsupported')
        # A subnormal determinant can retain its sign but lose most of its precision.
        sy = math.hypot(c, d)
        if determinant < 0:
            sy = -sy
        local[bone['id']] = (sx, sy, math.degrees(math.atan2(b, a)))

    # Keep ancestor products exact for the pivot check, even if large
    # terms cancel. Cache prefixes for deep or unordered hierarchies.
    linear_worlds = {None: [Fraction(fit), 0, 0, Fraction(fit)]}

    def world(bone_id):
        chain = []
        while bone_id not in linear_worlds:
            chain.append(bone_id)
            bone_id = bones[bone_id]['parent']
        matrix = linear_worlds[bone_id]
        for key in reversed(chain):
            part = list(map(Fraction, bones[key]['matrix'][:4]))
            matrix = linear_worlds[key] = _multiply(matrix, part)
        return matrix

    transforms = {}
    layers = []
    for bone in rig['bones']:
        a, b, c, d, e, f = bone['matrix']
        px, py = bone['pivot']
        sx, sy, rotation = local[bone['id']]
        translation = [Fraction(e), Fraction(f)]
        pivot = [a*px+c*py, b*px+d*py]
        if bone['parent'] is None:
            # Subtract the view origin before scaling to preserve centering.
            translation = [(v - Fraction(origin))*Fraction(fit) + Fraction(pad)
                           for v, origin, pad in zip(translation, (x, y), padding)]
            pivot = [v*fit for v in pivot]
            sx, sy = sx*fit, sy*fit
        try:
            position = [v + float(t) for v, t in zip(pivot, translation)]
        except OverflowError as exc:
            raise ValueError('Non-finite bone translation') from exc
        scale = [sx*100, sy*100]
        if not all(map(math.isfinite, position + scale)):
            raise ValueError('Non-finite bone transform')
        emitted = _reconstruct(bone['pivot'], position, scale, rotation)
        factor = Fraction(fit) if bone['parent'] is None else 1
        source = [Fraction(value)*factor for value in (a, b, c, d)] + translation
        transforms[bone['id']] = source, emitted
        dx, dy = emitted[4] - translation[0], emitted[5] - translation[1]
        if bone['parent'] is not None and (abs(dx) or abs(dy)):
            # Only ancestors magnify this error. Root positions already include fit.
            u, v, w, z = world(bone['parent'])
            dx, dy = u*dx + w*dy, v*dx + z*dy
        _check_precision(abs(dx)**2 + abs(dy)**2, 'Bone translation')
        layer = {'ty': 4, 'ind': indices[bone['id']], 'nm': names[bone['id']],
                 'ks': _transform(bone['pivot'][:], position, scale, rotation),
                 'ip': 0, 'op': 1, 'st': 0, 'sr': 1,
                 'shapes': [_shape(path) for path in reversed(rig['paths']) if path['bone'] == bone['id']]}
        if bone['parent'] is not None:
            layer['parent'] = indices[bone['parent']]
        layers.append(layer)
    _check_artwork(rig['paths'], bones, transforms, fit)
    # Layers are front-to-back; bones without artwork can sit anywhere.
    order = {bone_id: i for i, bone_id in enumerate(dict.fromkeys(p['bone'] for p in rig['paths']))}
    layers.sort(key=lambda layer: order.get(rig['bones'][layer['ind']-1]['id'], -1), reverse=True)
    duration = 1
    if clip is not None:
        from vector_clip2d_contracts import validate_against_rig
        validate_against_rig(clip, rig)
        allowed = profile.get('easing_modes', [])
        for track in clip['tracks']:
            if track['property'] == 'weight':
                raise ValueError('Shape weight animation is unsupported')
            for key in track['keyframes'][:-1]:
                if key['easing'] not in allowed:
                    raise ValueError('Clip easing mode is not allowed by profile')
        fps_ratio = Fraction(profile['fps']['numerator'] * clip['fps']['denominator'],
                             profile['fps']['denominator'] * clip['fps']['numerator'])
        duration = clip['duration_frames'] * fps_ratio
        # Layers may have been sorted for painter order; identify them by stable index.
        layers_by_index = {layer['ind']: layer for layer in layers}
        by_id = {bone['id']: layers_by_index[indices[bone['id']]] for bone in rig['bones']}
        for track in clip['tracks']:
            layer = by_id[track['target']]
            prop = track['property']
            keyframes = track['keyframes']
            base = layer['ks'][{'translation': 'p', 'rotation': 'r', 'scale': 's'}.get(prop, 'o')]['k']
            bone = bones[track['target']]
            a, b, c, d = bone['matrix'][:4]
            root_factor = fit if bone['parent'] is None else 1
            if prop == 'rotation':
                fa, fb, fc, fd = map(Fraction, (a, b, c, d))
                nonuniform_rest = fa*fa + fb*fb != fc*fc + fd*fd
                if nonuniform_rest:
                    for left, right in zip(keyframes, keyframes[1:]):
                        if left['easing'] != 'hold' and left['value'] != right['value']:
                            raise ValueError('Animated pose introduces unsupported shear')
            converted = []
            for key in keyframes:
                frame = float(Fraction(key['frame']) * fps_ratio)
                value = key['value']
                if prop == 'translation':
                    # Rest matrix acts before the clip pose, so translation is
                    # carried through its linear part into the parent's axes.
                    value = [base[0] + root_factor * (a*value[0] + c*value[1]),
                             base[1] + root_factor * (b*value[0] + d*value[1])]
                elif prop == 'rotation':
                    # The rotation is representable only when the composed
                    # rest and pose axes stay orthogonal (no hidden shear).
                    fa, fb, fc, fd = map(Fraction, (a, b, c, d))
                    angle = Fraction(value) % 180
                    if angle and (fa*fc + fb*fd != 0 or fa*fa + fb*fb != fc*fc + fd*fd):
                        raise ValueError('Animated pose introduces unsupported shear')
                    value = [base + value]
                elif prop == 'scale': value = [base[i] * value[i] for i in range(2)]
                else: value = [value]
                converted.append((frame, value, key))
            if prop == 'opacity':
                for group in layer['shapes']:
                    for item in group['it']:
                        if item['ty'] in ('fl', 'st'):
                            item['o'] = {'a': 1, 'k': [dict(t=t, s=[item['o']['k'] * k['value']],
                                **({'e': [item['o']['k'] * converted[i+1][1][0]],
                                    **_easing_fields(k)} if i + 1 < len(converted) else {}))
                                for i, (t, _, k) in enumerate(converted)]}
                continue
            prop_name = {'translation': 'p', 'rotation': 'r', 'scale': 's'}[prop]
            layer['ks'][prop_name] = {'a': 1, 'k': [dict(t=t, s=v,
                **({'e': converted[i+1][1], **_easing_fields(k)} if i + 1 < len(converted) else {}))
                for i, (t, v, k) in enumerate(converted)]}
        for layer in layers:
            layer['op'] = float(duration)
    result = {'v': '5.7.0', 'fr': profile['fps']['numerator']/profile['fps']['denominator'],
              'ip': 0, 'op': float(duration) if clip is not None else 1,
              'w': profile['width'], 'h': profile['height'], 'layers': layers}
    validate_lottie(result)
    return result


def _easing_fields(key):
    easing = key.get('easing')
    if easing == 'hold':
        return {'h': 1}
    if easing == 'cubic-bezier':
        return {'o': {'x': key['handle_out']['time'], 'y': key['handle_out']['value']},
                'i': {'x': key['handle_in']['time'], 'y': key['handle_in']['value']}}
    return {'o': {'x': 0.333, 'y': 0.333}, 'i': {'x': 0.667, 'y': 0.667}}


def validate_lottie(composition):
    """Check composition fields, finite JSON numbers and layer parent integrity."""
    def finite(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError('Non-finite number in composition')
        if isinstance(value, dict):
            for item in value.values():
                finite(item)
        elif isinstance(value, list):
            for item in value:
                finite(item)

    def animated(value):
        if isinstance(value, list):
            for item in value:
                animated(item)
            return
        if not isinstance(value, dict):
            return
        if value.get('a') == 1:
            keys = value.get('k')
            if not isinstance(keys, list) or not keys:
                raise ValueError('Invalid animated property keys')
            previous = None
            for index, key in enumerate(keys):
                if not isinstance(key, dict) or type(key.get('t')) not in (int, float):
                    raise ValueError('Invalid animated keyframe')
                if previous is not None and key['t'] <= previous:
                    raise ValueError('Animated keyframes must be strictly increasing')
                if not composition['ip'] <= key['t'] <= composition['op']:
                    raise ValueError('Animated keyframe is outside the composition interval')
                previous = key['t']
                if (not isinstance(key.get('s'), list) or not key['s'] or
                        any(type(component) not in (int, float) for component in key['s'])):
                    raise ValueError('Animated keyframe has an invalid start value')
                if 'e' in key and (not isinstance(key['e'], list) or len(key['e']) != len(key['s']) or
                                   any(type(component) not in (int, float) for component in key['e'])):
                    raise ValueError('Animated keyframe value count mismatch')
                if index + 1 < len(keys) and 'e' not in key:
                    raise ValueError('Animated keyframe is missing an end value')
                if 'h' in key and key['h'] != 1:
                    raise ValueError('Invalid animated hold flag')
                if ('i' in key) != ('o' in key):
                    raise ValueError('Animated easing handles must be paired')
                for handle in ('i', 'o'):
                    if handle in key:
                        part = key[handle]
                        if (not isinstance(part, dict) or set(part) != {'x', 'y'} or
                                type(part['x']) not in (int, float) or type(part['y']) not in (int, float) or
                                not 0 <= part['x'] <= 1):
                            raise ValueError('Invalid animated easing handle')
        for item in value.values():
            animated(item)
    if not isinstance(composition, dict) or not all(k in composition for k in ('v', 'fr', 'ip', 'op', 'w', 'h', 'layers')):
        raise ValueError('Missing composition fields')
    finite(composition)
    if not isinstance(composition['v'], str) or not re.fullmatch(r'5\.\d+\.\d+', composition['v']):
        raise ValueError('Expected Lottie v5 version')
    for key in ('fr', 'ip', 'op', 'w', 'h'):
        if type(composition[key]) not in (int, float):
            raise ValueError('Invalid composition number')
    if composition['fr'] <= 0 or composition['w'] <= 0 or composition['h'] <= 0 or composition['op'] <= composition['ip']:
        raise ValueError('Invalid composition dimensions, rate or interval')
    if any(isinstance(composition[key], float) and not composition[key].is_integer() for key in ('w', 'h')):
        raise ValueError('Composition dimensions must be whole pixels')
    animated(composition)
    if not isinstance(composition['layers'], list):
        raise ValueError('Invalid layers')
    parents = {}
    for layer in composition['layers']:
        if not isinstance(layer, dict) or type(layer.get('ind')) is not int or layer['ind'] in parents:
            raise ValueError('Invalid or duplicate layer index')
        parent = layer.get('parent')
        if parent is not None and type(parent) is not int:
            raise ValueError('Invalid parent index')
        parents[layer['ind']] = parent
    done = set()
    for index in parents:
        trail = set()
        while index is not None and index not in done:
            if index not in parents or index in trail:
                raise ValueError('Dangling or cyclic layer parent')
            trail.add(index)
            index = parents[index]
        done.update(trail)
    return composition
