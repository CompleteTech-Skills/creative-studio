"""Bind the visible artwork admitted by vector_svg; evaluate cubic geometry without drawing it."""
from __future__ import annotations

import math

from rig_errors import RigError
from vector_clip2d_contracts import PROPERTIES, pose_matrix
from vector_rig2d_contracts import COORDINATES, LIMITS, RIG, VERSION, validate_contract
import vector_svg as svg


def _fail(message):
    raise RigError('VECTOR_BIND', message, stage='vector-rig2d-bind')


def _extrema(p, q, r, s):
    """Interior extrema of one component of a cubic, not its control polygon."""
    # Derivative / 3 = a*t**2 + 2*b*t + c.
    c, b = q - p, r - 2*q + p
    a = s - 3*r + 3*q - p
    if a == 0:
        roots = (-c / (2*b),) if b else ()
    else:
        discriminant = b*b - a*c
        if discriminant <= 0:
            return
        numerator = -b - math.copysign(math.sqrt(discriminant), b)
        roots = (numerator / a, c / numerator)
    for t in roots:
        if 0 < t < 1:
            u = 1 - t
            yield u**3*p + 3*u*t*(u*q + t*r) + t**3*s


def _needs_binding(node):
    # An anchor requires its whole transform chain but does not supply bounds
    # for an ancestor. _center rejects ancestors without a resolvable pivot.
    if node.transform_origin is not None:
        return True
    if isinstance(node, svg.Group):
        return any(_needs_binding(child) for child in node.children)
    return bool(node.subpaths)


def _segments(subpath):
    # The reader keeps M…Z for stroke caps. Treat it as a zero-length line
    # so bounds, the vertex budget and the two-vertex outline agree.
    return subpath.segments or ((subpath.start,),)


def _center(node):
    # Descendants can rotate or shear. Transform the actual cubics before
    # finding extrema; transforming a child's bounding rectangle is not tight.
    low, high = [math.inf, math.inf], [-math.inf, -math.inf]

    def visit(item, matrix):
        if isinstance(item, svg.Group):
            for child in item.children:
                visit(child, svg._multiply(matrix, child.matrix))
            return
        for subpath in item.subpaths:
            previous = svg._apply(matrix, subpath.start)
            for segment in _segments(subpath):
                points = [svg._apply(matrix, point) for point in segment]
                for axis, values in enumerate(zip(previous, *points)):
                    ends = (values[0], values[-1])
                    if len(values) == 4:
                        ends += tuple(_extrema(*values))
                    low[axis] = min(low[axis], *ends)
                    high[axis] = max(high[axis], *ends)
                previous = points[-1]

    visit(node, svg.IDENTITY)
    if not all(math.isfinite(x) for x in low + high):
        _fail('A bone needs finite geometry or an explicit pivot.')
    return [(a + b) / 2 for a, b in zip(low, high)]


def _local_pivot(matrix, point, size):
    # Invert viewport x layer matrix, the forward mapping used by vector_svg_decomp.
    if not (isinstance(point, (list, tuple)) and len(point) == 2 and
            all(type(x) in (int, float) and 0 <= x <= side for x, side in zip(point, size))):
        _fail('A decomposition pivot must be a point in the source image.')
    a, b, c, d, e, f = matrix
    determinant = a*d - b*c
    if not determinant:
        _fail('Cannot map a decomposition pivot through a singular transform.')
    x, y = point[0] - e, point[1] - f
    return [(d*x - c*y) / determinant, (a*y - b*x) / determinant]


def _reuses_start(subpath):
    # The closing cubic's incoming handle belongs to the first vertex. A
    # single-segment loop still needs two vertices in the rig contract.
    return subpath.closed and len(subpath.segments) > 1 and subpath.segments[-1][-1] == subpath.start


def _outline(subpath):
    def vertex(point):
        return dict(point=list(point), handle_in=list(point), handle_out=list(point), mode='corner')

    vertices = [vertex(subpath.start)]
    for segment in _segments(subpath):
        end = vertex(segment[-1])
        if len(segment) == 3:
            vertices[-1]['handle_out'] = list(segment[0])
            end['handle_in'] = list(segment[1])
        vertices.append(end)
    if _reuses_start(subpath):
        vertices[0]['handle_in'] = vertices.pop()['handle_in']
    return dict(closed=subpath.closed, vertices=vertices)


def _path(node, name, bone):
    fill, stroke = node.fill, node.stroke
    if node.opacity != 1 and fill and stroke:
        _fail('The rig cannot fade a composite of fill and stroke.')
    return dict(id=name, svg_id=node.svg_id, bone=bone, outline=[_outline(s) for s in node.subpaths],
                fill=fill and dict(color='#' + bytes(fill.color).hex(), rule=node.fill_rule,
                                   opacity=fill.opacity * node.opacity),
                stroke=stroke and dict(color='#' + bytes(stroke.color).hex(), opacity=stroke.opacity * node.opacity,
                                       width=stroke.width, width_mode='transform', cap=stroke.cap,
                                       join=stroke.join, miter_limit=stroke.miter_limit))


def bind_svg(data, *, rig_id='puppet', source_path=None, decomposition_pivots=None, width=None, height=None, dpi=None):
    """Bind SVG bytes. Source-pixel pivots address visible SVG IDs and use
    the same width/height or dpi arguments used for the decomposition.
    """
    document = svg.parse_svg(data)
    missing = svg.omitted(document)
    if missing:
        raise RigError('SVG_UNSUPPORTED', 'Cannot bind unsupported visible SVG features: ' +
                       ', '.join(sorted({item.feature for item in missing})) + '.', stage='vector-svg')
    if document.opacity != 1 or document.aspect != (.5, .5, False):
        _fail('Use an opaque root and centered meet view box for a vector rig.')
    layers = [layer for layer in document.layers if layer.visible and layer.node is not None]
    pivots = {} if decomposition_pivots is None else decomposition_pivots
    if not isinstance(pivots, dict) or any(not isinstance(key, str) for key in pivots):
        _fail('Map decomposition pivots to visible SVG IDs.')
    targets = {}
    def collect(node):
        if node is None:
            return
        if node.svg_id is not None:
            targets.setdefault(node.svg_id, []).append(node)
        if isinstance(node, svg.Group):
            for child in node.children:
                collect(child)
    for layer in layers:
        collect(layer.node)
    for layer in layers:
        if layer.id != layer.svg_id:
            targets.setdefault(layer.id, []).append(layer.node)
    if any(key not in targets for key in pivots):
        _fail('Each decomposition pivot must name a visible SVG element ID.')
    if any(len(targets[key]) != 1 for key in pivots):
        _fail('A decomposition pivot ID is ambiguous; use a unique visible SVG ID.')
    pivot_nodes = {targets[key][0]: key for key in pivots}
    targeted_nodes = set(pivot_nodes)

    def contains_target(node):
        return node in targeted_nodes or (isinstance(node, svg.Group) and
                                          any(contains_target(child) for child in node.children))

    if pivots:
        size, viewport = svg._viewport(document, width, height, dpi)
    elif any(value is not None for value in (width, height, dpi)):
        _fail('Pixel sizes apply only to decomposition pivots.')

    bones, paths = [], []
    vertex_count = 0

    def visit(node, parent, layer_id=None, ancestor_matrix=svg.IDENTITY):
        nonlocal vertex_count
        target_id = pivot_nodes.get(node)
        if target_id is None and layer_id in pivots:
            target_id = layer_id
        if target_id is None and not _needs_binding(node) and not contains_target(node):
            return
        group = isinstance(node, svg.Group)
        if group and node.opacity != 1:
            _fail('The rig cannot composite group opacity.')
        # Keep a transformed shape in its own space: baking the matrix into
        # its points would lose anisotropic stroke scaling.
        if group or parent is None or node.matrix != svg.IDENTITY or node.transform_origin is not None:
            if len(bones) >= LIMITS['bones']:
                _fail('Too many bones for a vector rig.')
            bone = dict(id=f'bone-{len(bones) + 1}', parent=parent, svg_id=node.svg_id, matrix=list(node.matrix))
            bones.append(bone)
            parent = bone['id']
        else:
            bone = None
        if group:
            for child in node.children:
                visit(child, parent, ancestor_matrix=svg._multiply(ancestor_matrix, node.matrix))
        elif node.subpaths:
            if len(paths) >= LIMITS['paths'] or len(node.subpaths) > LIMITS['subpaths']:
                _fail('Too many paths or subpaths for a vector rig.')
            for sub in node.subpaths:
                vertex_count += len(_segments(sub)) + (0 if _reuses_start(sub) else 1)
            if vertex_count > LIMITS['vertices']:
                _fail('Too many vertices for a vector rig.')
            paths.append(_path(node, f'path-{len(paths) + 1}', parent))
        if bone is not None:
            if target_id is not None:
                transform = svg._multiply(viewport, svg._multiply(ancestor_matrix, node.matrix))
                pivot = _local_pivot(transform, pivots[target_id], size)
                bone.update(pivot=pivot, pivot_source='decomposition')
            elif node.transform_origin is not None:
                bone.update(pivot=list(node.transform_origin), pivot_source='svg-attribute')
            else:
                bone.update(pivot=_center(node), pivot_source='bounds-center')

    for layer in layers:
        visit(layer.node, None, layer.id)
    source = None if source_path is None else dict(path=source_path, sha256=document.sha256, bytes=len(data))
    rig = dict(schema_version=1, kind=RIG, version=VERSION, id=rig_id, source=source,
               coordinates=COORDINATES.copy(), view_box=list(document.view_box), bones=bones,
               paths=paths, shape_keys=[], omitted_features=[])
    validate_contract(rig)
    _world_matrices(bones, {})  # Check the same rest-transform bound as the baker.
    return rig


def _world_matrices(bones, poses, *, fail=_fail):
    """Compose validated bones in any list order, sharing the baker's transform bound."""
    by_id = {bone['id']: bone for bone in bones}
    matrices = {}
    for name in by_id:
        chain, current = [], name
        while current is not None and current not in matrices:
            chain.append(current)
            current = by_id[current]['parent']
        matrix = matrices[current] if current is not None else svg.IDENTITY
        for key in reversed(chain):
            bone = by_id[key]
            matrix = svg._multiply(matrix, bone['matrix'])
            if key in poses:
                matrix = svg._multiply(matrix, pose_matrix(bone['pivot'], **poses[key]))
            if not all(math.isfinite(x) and abs(x) <= 1e12 for x in matrix):
                fail('The combined bone transform is too large.')
            matrices[key] = matrix
    return matrices


def evaluate_outlines(rig, poses=None):
    """Return world-space outlines by path ID for explicit bone transforms, not timeline samples."""
    validate_contract(rig)
    if rig['kind'] != RIG or rig['omitted_features'] or rig.get('extensions'):
        _fail('Expected a complete vector puppet rig without extensions.')
    poses = {} if poses is None else poses
    if not isinstance(poses, dict) or poses.keys() - {bone['id'] for bone in rig['bones']}:
        _fail('Map poses to existing bone IDs.')
    for pose in poses.values():
        if not isinstance(pose, dict) or pose.keys() - {'translation', 'rotation', 'scale'}:
            _fail('Give translation, rotation or scale for each posed bone.')
        for name, value in pose.items():
            rule = PROPERTIES[name]
            values = [value] if name == 'rotation' else value
            if not (isinstance(values, (tuple, list)) and len(values) == (1 if name == 'rotation' else 2) and
                    all(type(x) in (float, int) and rule['minimum'] <= x <= rule['maximum'] for x in values)):
                _fail('Pose values must respect the clip property limits.')
    matrices = _world_matrices(rig['bones'], poses)

    def transform(vertex, matrix):
        return dict(mode=vertex['mode'], **{name: list(svg._apply(matrix, vertex[name]))
                                            for name in ('point', 'handle_in', 'handle_out')})

    return {path['id']: [dict(closed=sub['closed'], vertices=[transform(v, matrices[path['bone']])
                                                             for v in sub['vertices']])
                         for sub in path['outline']] for path in rig['paths']}
