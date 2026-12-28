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


def _reconstruct(anchor, position, scale, rotation):
    # Keep the emitted numbers exact after evaluating the rotation so that
    # cancellation in the hierarchy cannot hide a displacement.
    angle = math.radians(rotation)
    cosine, sine = Fraction(math.cos(angle)), Fraction(math.sin(angle))
    sx, sy = (Fraction(value)/100 for value in scale)
    linear = [cosine*sx, sine*sx, -sine*sy, cosine*sy]
    offset = _apply(linear + [0, 0], list(map(Fraction, anchor)))
    return linear + [Fraction(p) - v for p, v in zip(position, offset)]


def _check_precision(error_sq, what, stroke_sq=0):
    # One thousandth of a composition pixel.
    # Compare sqrt(error_sq) + sqrt(stroke_sq) to the tolerance exactly.
    remaining = Fraction(1, 1_000_000) - error_sq - stroke_sq
    if remaining < 0 or remaining**2 < 4 * error_sq * stroke_sq:
        raise ValueError(f'{what} loses precision at composition scale')


def _stroke_error_sq(stroke, contour, source, emitted):
    if not stroke:
        return 0
    # Bound the local offset from the centerline in units of half-width.
    # Square cap corners reach sqrt(2), and only joins can reach the miter limit.
    reach_sq = 2 if not contour['closed'] and stroke['cap'] == 'square' else 1
    if stroke['join'] == 'miter' and (contour['closed'] or len(contour['vertices']) > 2):
        reach_sq = max(reach_sq, Fraction(stroke['miter_limit'])**2)
    # The Frobenius norm bounds the displacement of any unit direction.
    linear_sq = sum((e - s)**2 for e, s in zip(emitted[:4], source[:4]))
    return linear_sq * reach_sq * (Fraction(stroke['width']) / 2)**2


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
            for vertex in contour['vertices']:
                point = vertex['point']
                for key in ('point', 'handle_in', 'handle_out'):
                    target = vertex[key]
                    original = list(map(Fraction, target))
                    # Lottie stores handles as rounded offsets from the vertex.
                    recovered = original if key == 'point' else [
                        Fraction(p) + Fraction(h - p) for p, h in zip(point, target)]
                    x, y = _apply(source, original)
                    u, v = _apply(emitted, recovered)
                    error_sq = max(error_sq, (u - x)**2 + (v - y)**2)
            stroke_sq = _stroke_error_sq(path['stroke'], contour, source, emitted)
            _check_precision(error_sq, 'Path geometry', stroke_sq)


def _color(value):
    return [int(value[i:i+2], 16) / 255 for i in (1, 3, 5)] + [1]


def _shape(path):
    items = []
    for contour in path['outline']:
        vertices = contour['vertices']
        points = [v['point'][:] for v in vertices]
        def offsets(handle):
            return [[v[handle][i] - v['point'][i] for i in range(2)] for v in vertices]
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


def export_lottie(rig, profile):
    """Return a static one-frame composition, or raise ValueError if unsupported."""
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
    def world(bone_id):
        matrix = [fit, 0, 0, fit]
        chain = []
        while bone_id is not None:
            bone = bones[bone_id]
            chain.append(bone['matrix'][:4])
            bone_id = bone['parent']
        for part in reversed(chain):
            matrix = _multiply(matrix, part)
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
        if bone['parent'] is not None and (dx or dy):
            # Only ancestors magnify this error. Root positions already include fit.
            parent = world(bone['parent'])
            if not all(map(math.isfinite, parent)):
                raise ValueError('Non-finite parent transform')
            u, v, w, z = map(Fraction, parent)
            dx, dy = u*dx + w*dy, v*dx + z*dy
        _check_precision(dx*dx + dy*dy, 'Bone translation')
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
    result = {'v': '5.7.0', 'fr': profile['fps']['numerator']/profile['fps']['denominator'],
              'ip': 0, 'op': 1, 'w': profile['width'], 'h': profile['height'], 'layers': layers}
    validate_lottie(result)
    return result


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
