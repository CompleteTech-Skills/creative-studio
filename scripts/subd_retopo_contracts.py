"""Additive subdivision, retopology and displacement v1 contracts; importing them loads no numeric backend.

A subdivision spec binds a control cage to its creases and an output budget. A
retopology report records what was counted on a mesh. A displacement spec binds
the surfaces and the encoding of a bake. Validation checks shape, bounds and
internal consistency. It never reads a mesh, and a declared count is a claim.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from functools import lru_cache
from numbers import Real
import unicodedata

from model3d_contracts import IDENTIFIER_PATTERN, LIMITS as MODEL3D_LIMITS, schemas as model3d_schemas
from rig_contracts import arr, obj, ref
from rig_errors import JsonFloat, RigError, RoundedJsonInteger, finite_json, portable_name, require

VERSION = '1.0.0'
SURFACE, REPORT, DISPLACEMENT = KINDS = ('subd-surface-spec', 'quad-retopo-report', 'multires-displacement-spec')
OPERATIONS = ('catmull-clark-subdivision', 'quad-retopology', 'multires-displacement-bake')
BOUNDARIES = ('edge_only', 'edge_and_corner')
UV_BOUNDARIES = ('none', *BOUNDARIES)
BIT_DEPTHS = ('float32_exr', 'uint16_png')
# A quad renders as two triangles, so the Model3D triangle ceiling allows half as many faces.
LIMITS = dict(levels=5, faces=MODEL3D_LIMITS['triangles'] // 2, vertices=MODEL3D_LIMITS['vertices'],
              memory_bytes=MODEL3D_LIMITS['memory_bytes'], creases=65536, image_size=8192, margin_px=256)
BUDGET = ('faces', 'vertices', 'memory_bytes')
RATIO_TOLERANCE = Decimal('1e-9')


def _need(condition, code, message, **details):
    prefix = '' if code.startswith('MODEL3D_') else 'SUBD_RETOPO_'
    require(condition, prefix + code, message, stage='subd-retopo', **details)


def _nullable(schema):
    return {'anyOf': [schema, {'type': 'null'}]}


@lru_cache(maxsize=1)
def _definitions():
    # One portable path and digest contract rather than an independent policy.
    file = model3d_schemas()['model3d.schema.json']['$defs']['file']['properties']
    file = obj({name: file[name] for name in ('path', 'sha256', 'bytes')})
    identifier = dict(type='string', pattern=IDENTIFIER_PATTERN)
    version = dict(type='string', maxLength=64,
                   pattern=r'^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?![\s\S])')
    label = dict(type='string', minLength=1, maxLength=1024,
                 pattern=r'^[^\x00-\x1f\x7f\ud800-\udfff]+(?![\s\S])')
    unit = dict(type='number', minimum=0, maximum=1)

    def whole(maximum, minimum=0):
        return dict(type='integer', minimum=minimum, maximum=maximum)

    def document(kind, fields):
        fields = dict(schema_version={'const': 1}, kind={'const': kind}, id=identifier, version=version, **fields)
        # The Model3D extension list: later work can attach payloads without a new version.
        return obj(dict(fields, extensions=arr(obj(dict(namespace=identifier, payload=ref('file'))), 0, 32)),
                   list(fields))

    vertex = whole(LIMITS['vertices'] - 1)
    # The first level turns every face corner into a face, so no cage may have more corners than that ceiling.
    surface = document(SURFACE, dict(
        cage=obj(dict(file=ref('file'), vertices=whole(LIMITS['vertices'], 3), edges=whole(LIMITS['faces'], 3),
                      faces=whole(LIMITS['faces'], 1), face_corners=whole(LIMITS['faces'], 3))),
        level=whole(LIMITS['levels'], 1),
        limit_surface=dict(type='boolean'), boundary={'enum': list(BOUNDARIES)},
        edge_creases=arr(obj(dict(vertices=arr(vertex, 2, 2), weight=unit)), 0, LIMITS['creases']),
        vertex_creases=arr(obj(dict(vertex=vertex, weight=unit)), 0, LIMITS['creases']),
        uv_boundary={'enum': list(UV_BOUNDARIES)},
        limits=obj({name: whole(LIMITS[name], 1) for name in BUDGET})))

    faces, sides = MODEL3D_LIMITS['triangles'], 3 * MODEL3D_LIMITS['triangles']
    report = document(REPORT, dict(
        source=ref('file'), output=_nullable(ref('file')),
        tools=arr(obj(dict(name=label, version=_nullable(label))), 1, 32),
        target_faces=_nullable(whole(LIMITS['faces'], 1)), symmetry_axis={'enum': ['x', 'y', 'z', None]},
        preserve_sharp=_nullable(dict(type='boolean')),
        status={'enum': ['completed', 'failed']},
        result=_nullable(obj(dict(
            vertices=whole(LIMITS['vertices'], 3), edges=whole(sides, 3), triangles=whole(faces), quads=whole(faces),
            ngons=whole(faces), face_corners=whole(sides, 3), boundary_edges=whole(sides),
            non_manifold_edges=whole(sides), interior_vertices=whole(LIMITS['vertices']),
            interior_valence4_vertices=whole(LIMITS['vertices']), singularity_poles=whole(LIMITS['vertices']),
            quad_ratio=unit, interior_valence4_ratio=_nullable(unit),
            signed_volume_m3=_nullable(dict(type='number', minimum=-1e27, maximum=1e27)))))))

    displacement = document(DISPLACEMENT, dict(
        base_cage=ref('file'), surface=ref('file'), sculpt=ref('file'),
        channels={'enum': ['height', 'vector']}, space={'enum': ['tangent', 'object']},
        bit_depth={'enum': list(BIT_DEPTHS)}, scale_m=dict(type='number', minimum=1e-9, maximum=1e6), midlevel=unit,
        image=obj(dict(width=whole(LIMITS['image_size'], 1), height=whole(LIMITS['image_size'], 1),
                       margin_px=whole(LIMITS['margin_px'])))))
    return dict(file=file, documents=dict(zip(KINDS, (surface, report, displacement))))


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    definitions = deepcopy(_definitions())
    return {kind + '.schema.json': {
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': 'Hatch ' + kind.replace('-', ' ') + ' v1',
        'description': 'Structural validation only; runtime checks counts, budgets, consistency and exact payloads.',
        '$defs': {'file': deepcopy(definitions['file'])}, **document}
        for kind, document in definitions['documents'].items()}


def _file_fields(value):
    if value['kind'] == SURFACE:
        yield '/cage/file/path', value['cage']['file']
    else:
        for name in ('source', 'output', 'base_cage', 'surface', 'sculpt'):
            if value.get(name) is not None:
                yield f'/{name}/path', value[name]
    for index, item in enumerate(value.get('extensions', [])):
        yield f'/extensions/{index}/payload/path', item['payload']


def file_references(value):
    """Return the payloads a structurally valid document declares, in document order."""
    return [item for _, item in _file_fields(value)]


def _exact(value):
    return value.decimal if isinstance(value, JsonFloat) else value


def crease_sharpness(weight):
    """Convert a 0 to 1 crease weight to OpenSubdiv and OpenUSD sharpness, where 10 never softens.

    This is Blender's mapping for its crease_edge and crease_vert attributes.
    """
    _need(isinstance(weight, Real) and not isinstance(weight, bool) and 0 <= _exact(weight) <= 1,
          'CREASE', 'A crease weight must be a finite number from 0 to 1.')
    weight = float(weight)
    return 10 * weight * weight


def _whole(value, minimum, maximum):
    return (isinstance(value, Real) and not isinstance(value, (bool, RoundedJsonInteger)) and
            minimum <= value <= maximum and value == int(value))


def _max_interior_ends(inner, interior):
    # Only an edge joining two interior vertices contributes a second end,
    # and each such pair can be joined just once.
    return inner + min(inner, interior * (interior - 1) // 2)


def _cycle_faces(boundary, interior, faces):
    # When E = V every degree is two. Each simple cycle uses at least three
    # vertices and carries one boundary face or two coincident interior faces.
    if 0 < boundary < 3 or 0 < interior < 3:
        return False
    fewest = int(boundary > 0) + 2 * int(interior > 0)
    most = boundary // 3 + 2 * (interior // 3)
    # With fewer than six boundary vertices the boundary cycle count is fixed.
    return fewest <= faces <= most and (boundary >= 6 or faces % 2 == int(boundary > 0))


def _paired_cycles_fit(interior, triangles, quads, ngons, extra):
    # Each interior cycle consumes two equal faces. Choose how many pairs of
    # each type use the interior vertices. Extra n-gon corners go in pairs
    # there, and any leftover corners must fit at least one boundary n-gon.
    if not interior:
        return True
    for t in range(min(4, triangles // 2 + 1)):
        for q in range(min(3, quads // 2 + 1)):
            # Four triangles and three quads each use 12 vertices. For fixed
            # residues every multiple of 12 up to this limit is attainable.
            groups = (triangles // 2 - t) // 4 + (quads // 2 - q) // 3
            left = interior - 3 * t - 4 * q
            if 0 <= left <= 12 * groups and left % 12 == 0:
                return True
            if ngons and ngons % 2 == 0 and extra % 2 == 0:
                rest = left - (5 * ngons + extra) // 2
                if 0 <= rest <= 12 * groups and rest % 12 == 0:
                    return True
            # If both kinds of cycle have n-gons, twelve more pairs cost
            # five groups. Test just the residues, skipping large counts.
            maximum = (ngons - 1) // 2
            for n in range(1, min(12, maximum) + 1):
                rest = left - 5 * n
                more = min((maximum - n) // 12, rest // 60)
                rest -= 60 * more
                if more >= 0 and rest - 12 * min(groups, rest // 12) <= extra // 2:
                    return True
    return False


def _two_sizes_fit(target, a_lo, a_hi, b_lo, b_hi):
    if a_lo > a_hi or b_lo > b_hi:
        return False
    lo = max(b_lo, (target - 3 * a_hi + 3) // 4)
    hi = min(b_hi, (target - 3 * a_lo) // 4)
    if lo > hi:
        return False
    return lo + (target - lo) % 3 <= hi


def _surplus_fits(vertices, copies, target, cycles):
    """Can two nonnegative integer allocations on these cycles have this dot product?"""
    small, large = sorted((vertices, copies))
    if not 0 <= target <= small * large:
        return False
    if target in (0, small * large) or small == 1:
        return True
    if cycles == 2:
        # Split the smaller total. Each unit moved to the longer part
        # increases the dot product by the difference of the two parts.
        for first in range(min(small // 2, target // large) + 1):
            rest = target - first * large
            step = small - 2 * first
            if rest == 0 or (0 < rest <= step * large and rest % step == 0):
                return True
        return False

    # For target = q*small + r, put r units opposite q+1 and the
    # remaining small-r opposite q. A third cycle takes any unused units.
    q, r = divmod(target, small)
    if 2 * q + int(r > 0) <= large:
        return True
    # Above half capacity the largest part must exceed half of small.
    # If it gets large-left units, the rest contribute between zero and
    # (small-part)*left. These bounds narrow the search and each recursive
    # step at least halves the smaller total.
    for part in range(small, (target - 1) // large, -1):
        gap = part * large - target
        least = (gap + part - 1) // part
        most = gap // (2 * part - small)
        for left in range(least, most + 1):
            if _surplus_fits(small - part, left, part * left - gap, cycles - 1):
                return True
    return False


def _ngon_multi_fits(vertices, ngons, extra):
    if ngons == 0:
        return vertices == 0 and extra == 0
    if ngons < 3 or vertices < 5:
        return False
    if extra == ngons * (vertices - 5):
        return True
    max_k = min(ngons // 3, vertices // 5)
    k_lo = max(2, (vertices - extra // 3 + 4) // 5)
    for cycles in range(k_lo, max_k + 1):
        # Reserve five vertices and three copies per cycle. Each extra
        # vertex already adds three corners. Further corners must come
        # from whole extra copies of the cycles that got those vertices.
        length = vertices - 5 * cycles
        copies = ngons - 3 * cycles
        target = extra - 3 * length
        if target > length * copies:
            break  # More cycles can only reduce capacity.
        if _surplus_fits(length, copies, target, cycles):
            return True
    return False


def _pure_multi_fits(multi, triangles, quads, ngons, extra):
    if any(count in (1, 2) for count in (triangles, quads, ngons)) or (not ngons and extra):
        return False
    t_lo, t_hi = int(triangles > 0), triangles // 3
    q_lo, q_hi = int(quads > 0), quads // 3
    if not ngons:
        return _two_sizes_fit(multi, t_lo, t_hi, q_lo, q_hi)
    if extra % ngons == 0 and _two_sizes_fit(multi - 5 - extra // ngons, t_lo, t_hi, q_lo, q_hi):
        return True
    if ngons < 6:
        return False
    lo_m = max(10, multi - 3 * t_hi - 4 * q_hi)
    hi_m = multi - 3 * t_lo - 4 * q_lo
    if lo_m > hi_m:
        return False
    if extra:
        if extra < 3:
            return False
        div = extra // 3
        max_k = min(ngons // 3, (ngons + 3 - (extra + div - 1) // div) // 3)
        if max_k < 2:
            return False
        lo_m = max(lo_m, 10 + (extra + ngons - 4) // (ngons - 3))
        hi_m = min(hi_m, 5 * max_k + div)
    else:
        hi_m = min(hi_m, 5 * (ngons // 3))
    if lo_m > hi_m:
        return False
    for m in (*range(lo_m, min(hi_m + 1, lo_m + 20)), *range(max(lo_m + 20, hi_m - 19), hi_m + 1)):
        if _two_sizes_fit(multi - m, t_lo, t_hi, q_lo, q_hi) and _ngon_multi_fits(m, ngons, extra):
            return True
    return False


def _bi_fits(boundary, interior, triangles, quads, ngons, extra):
    if min(triangles, quads, ngons, extra) < 0 or (not ngons and extra):
        return False
    return (_cycle_faces(boundary, interior, triangles + quads + ngons) and
            _paired_cycles_fit(interior, triangles, quads, ngons, extra))


def _fixed_ngons_fit(boundary, interior, multi, sides, triangles, quads, ngons, extra, nm, em):
    nbi, ebi = ngons - nm, extra - em
    if nm in (1, 2) or min(nbi, ebi, nm, em) < 0 or (not nm and em) or (not nbi and ebi):
        return False
    rem = sides - 5 * nm - em
    if rem < 0:
        return False
    q_lo = max(0, (rem - 3 * triangles + 3) // 4)
    q_hi = min(quads, rem // 4)
    q0 = q_lo + (rem - q_lo) % 3
    if q0 > q_hi:
        return False
    t0 = (rem - 4 * q0) // 3
    j_max = (q_hi - q0) // 3
    j_q3 = (max(0, 3 - q0) + 2) // 3
    j_t3 = (t0 - 3) // 4
    fewest = int(boundary > 0) + 2 * int(interior > 0)
    most = boundary // 3 + 2 * (interior // 3)
    f0 = (triangles - t0) + (quads - q0) + nbi
    pivots = (0, j_max, j_q3, j_t3, max(j_q3, fewest - f0), min(j_t3, most - f0),
              (t0 - multi) // 4, (multi // 4 * 3 - q0) // 3,
              (t0 - triangles + 2 * (interior // 3)) // 4, (quads - 2 * (interior // 4) - q0) // 3)
    for j in {c + d for c in pivots for d in range(-6, 7) if 0 <= c + d <= j_max}:
        qm, tm = q0 + 3 * j, t0 - 4 * j
        if (_bi_fits(boundary, interior, triangles - tm, quads - qm, nbi, ebi) and
                _pure_multi_fits(multi, tm, qm, nm, em)):
            return True
    return False


def _cycle_sizes_fit(boundary, interior, multi, sides, triangles, quads, ngons, extra):
    # On a degree-two component every face follows the entire cycle. All
    # edges of that cycle therefore have the same number of incident faces.
    if any(0 < count < 3 for count in (boundary, interior, multi)):
        return False
    if not multi:
        return _bi_fits(boundary, interior, triangles, quads, ngons, extra)
    if not boundary and not interior:
        return _pure_multi_fits(multi, triangles, quads, ngons, extra)
    # Single multi-sided cycle.
    copies, remainder = divmod(sides, multi)
    if not remainder and _bi_fits(boundary, interior, triangles - copies * (multi == 3),
                                  quads - copies * (multi == 4), ngons - copies * (multi >= 5),
                                  extra - copies * max(0, multi - 5)):
        return True
    # All n-gons on boundary/interior, or all n-gons on multi-sided cycles.
    if _fixed_ngons_fit(boundary, interior, multi, sides, triangles, quads, ngons, extra, 0, 0):
        return True
    if ngons < 3:
        return False
    if _fixed_ngons_fit(boundary, interior, multi, sides, triangles, quads, ngons, extra, ngons, extra):
        return True
    if ngons < 4:
        return False
    # Split n-gons: at least one on boundary/interior and at least three on multi.
    bi_corners = boundary + 2 * interior
    fewest = int(boundary > 0) + 2 * int(interior > 0)
    most = boundary // 3 + 2 * (interior // 3)
    step = 2 if not boundary else 1
    min_nbi = 2 if not boundary else 1
    for t_on in (0, 1):
        if t_on and triangles < 3:
            continue
        for q_on in (0, 1):
            if q_on and quads < 3:
                continue
            min_nm = 6 if not t_on and not q_on else 3
            min_multi = 10 if not t_on and not q_on else 3 * t_on + 4 * q_on + 5
            if multi < min_multi or ngons < min_nbi + min_nm:
                continue
            if not boundary and ((not t_on and triangles % 2) or (not q_on and quads % 2)):
                continue
            max_tm = (sides - 5 * min_nm - 12 * q_on) // 3
            max_qm = (sides - 5 * min_nm - 9 * t_on) // 4
            t_lo, t_hi = ((max(0, triangles - max_tm), min(triangles - 3, (bi_corners - 5 * min_nbi) // 3))
                          if t_on else (triangles, triangles))
            q_lo, q_hi = ((max(0, quads - max_qm), min(quads - 3, (bi_corners - 5 * min_nbi) // 4))
                          if q_on else (quads, quads))
            if not boundary:
                t_lo += t_lo % 2
                t_hi -= t_hi % 2
                q_lo += q_lo % 2
                q_hi -= q_hi % 2
            if t_lo > t_hi or q_lo > q_hi:
                continue
            n_lo = max(min_nbi, fewest - t_hi - q_hi, (bi_corners - 3 * t_hi - 4 * q_hi - extra + 4) // 5)
            n_hi = min(ngons - min_nm, most - t_lo - q_lo, (bi_corners - 3 * t_lo - 4 * q_lo) // 5)
            if not boundary:
                n_lo += n_lo % 2
                n_hi -= n_hi % 2
            if n_lo > n_hi:
                continue
            if interior:
                if 3 * (t_hi // 2) + 4 * (q_hi // 2) + 5 * (n_hi // 2) + extra // 2 < interior:
                    continue
                if n_hi < 2 and not _two_sizes_fit(interior, 0, t_hi // 2, 0, q_hi // 2):
                    continue
            avail_m = triangles + quads + ngons - max(fewest, t_lo + q_lo + n_lo)
            if avail_m < 3 * t_on + 3 * q_on + min_nm:
                continue
            if t_on and q_on:
                max_sides = 21 + (avail_m - 6) * (multi - 7)
            elif t_on:
                max_sides = 9 + (avail_m - 3) * (multi - 3)
            elif q_on:
                max_sides = 12 + (avail_m - 3) * (multi - 4)
            else:
                max_sides = 15 + (avail_m - 3) * (multi - 5)
            if sides > max_sides:
                continue
            if not t_on and not q_on:
                nm_lo = ngons - n_hi
                if nm_lo // 3 >= multi // 5 and sides < 5 * nm_lo + 3 * (multi % 5):
                    continue
            # Check exact feasibility for forced and bounded splits.
            t_count = (t_hi - t_lo) // step + 1
            q_count = (q_hi - q_lo) // step + 1
            n_count = (n_hi - n_lo) // step + 1
            if t_count * q_count * n_count <= 512:
                for t_bi in range(t_lo, t_hi + 1, step):
                    q_top = min(q_hi, (bi_corners - 3 * t_bi - 5 * min_nbi) // 4)
                    if not boundary:
                        q_top -= q_top % 2
                    for q_bi in range(q_lo, q_top + 1, step):
                        rem_bi = bi_corners - 3 * t_bi - 4 * q_bi
                        lo = max(n_lo, fewest - t_bi - q_bi, (rem_bi - extra + 4) // 5)
                        hi = min(n_hi, most - t_bi - q_bi, rem_bi // 5)
                        if not boundary:
                            lo += lo % 2
                            hi -= hi % 2
                        for n_bi in range(lo, hi + 1, step):
                            e_bi = rem_bi - 5 * n_bi
                            if (_bi_fits(boundary, interior, t_bi, q_bi, n_bi, e_bi) and
                                    _pure_multi_fits(multi, triangles - t_bi, quads - q_bi,
                                                     ngons - n_bi, extra - e_bi)):
                                return True
                continue
            return True
    return False


def _euler_fits(vertices, edges, faces, boundary, interior):
    # Each connected manifold component has Euler characteristic at most 2 if closed
    # (>= 3 interior vertices and >= 2 faces) and at most 1 if open (>= 3 boundary edges and >= 1 face).
    euler = vertices - edges + faces
    if boundary == 0:
        max_closed = min(vertices // 3, faces // 2)
        if euler > 2 * max_closed:
            return False
        components = max(1, (euler + 1) // 2)
    else:
        max_closed = min(interior // 3, (faces - 1) // 2)
        max_open = min(boundary // 3, faces)
        if euler > 2 * max_closed + max_open:
            return False
        closed = min(max_closed, max(0, euler - 1) // 2)
        components = closed + max(1, euler - 2 * closed)
    largest = vertices - 3 * (components - 1)
    return 2 * edges <= 6 * (components - 1) + largest * (largest - 1)


def _crease_components(adjacent, check_cut=False):
    # Return vertex count, edge count and bipartiteness per component, or None if check_cut
    # finds a cut vertex (removing a manifold vertex leaves its neighbours connected).
    # Use an explicit stack because a crease chain can exceed the recursion limit.
    order, low, color, components = {}, {}, {}, []
    for root in adjacent:
        if root in order:
            continue
        color[root] = 0
        bipartite = True
        ends = 0
        start = len(order)
        order[root] = low[root] = start
        stack = [(root, iter(adjacent[root]))]
        children = 0
        while stack:
            node, neighbours = stack[-1]
            for other in neighbours:
                ends += 1
                if other not in order:
                    color[other] = 1 - color[node]
                    if node == root:
                        children += 1
                        if check_cut and children > 1:
                            return None
                    order[other] = low[other] = len(order)
                    stack.append((other, iter(adjacent[other])))
                    break
                if color[node] == color[other]:
                    bipartite = False
                if check_cut:
                    low[node] = min(low[node], order[other])
            else:
                stack.pop()
                if stack and check_cut:
                    parent = stack[-1][0]
                    if parent != root and low[node] >= order[parent]:
                        return None
                    low[parent] = min(low[parent], low[node])
        components.append((len(order) - start, ends // 2, bipartite))
    return components


def _loops_fit(lengths, count, target):
    """Can exactly count loops supply target edges?"""
    if not 0 <= count <= len(lengths):
        return False
    if count > len(lengths) // 2:
        count, target = len(lengths) - count, sum(lengths) - target
    if not count:
        return target == 0
    lengths.sort(reverse=True)
    low, high = sum(lengths[-count:]), sum(lengths[:count])
    if not low < target < high:
        return target in (low, high)
    # Bit s of reachable[k] marks a sum of s edges from k loops. Process
    # repeated lengths in binary batches so even many short loops stay cheap.
    reachable = [1] + [0] * count
    mask = (1 << (target + 1)) - 1
    used = 0
    for length, copies in Counter(lengths).items():
        batch = 1
        while copies:
            take = min(batch, copies)
            for k in range(min(count, used + take), take - 1, -1):
                reachable[k] |= (reachable[k - take] << (take * length)) & mask
            used += take
            copies -= take
            batch *= 2
    return bool(reachable[count] >> target)


def _subset_sums(lengths, limit, start=1):
    reachable = start
    mask = (1 << (limit + 1)) - 1
    for length, copies in Counter(lengths).items():
        if length > limit:
            continue
        batch = 1
        while copies:
            take = min(batch, copies)
            reachable |= (reachable << (take * length)) & mask
            copies -= take
            batch *= 2
    return reachable


def _side_cycles(total, free, long_paths, pairs_only, excess):
    if total == 0:
        return 0, 0
    if total < 3:
        return None
    if free >= pairs_only:
        return 1, (total - excess) // 3
    return 1, long_paths + free + (pairs_only - free) // 2


def _degree_two_creases_fit(vertices, faces, boundary, loops, paths, max_new):
    interior = vertices - boundary
    loop_total, path_total = sum(loops), sum(paths)
    free = vertices - loop_total - path_total
    cycles = len(loops)
    loop_counts, path_counts = Counter(loops), Counter(paths)
    product = 1
    for counts in (loop_counts, path_counts):
        for copies in counts.values():
            product *= copies + 1
            if product > 256:
                break
        if product > 256:
            break
    if product <= 256:
        # Check exact boundary/interior splits of whole loops and paths.
        loop_states = [(0, 0)]
        for length, copies in loop_counts.items():
            loop_states = [(size + take * length, count + take)
                           for size, count in loop_states
                           for take in range(copies + 1)
                           if size + take * length <= boundary]
        valid_loops = []
        for size_b, count_b in loop_states:
            rem_b, rem_i = boundary - size_b, interior - (loop_total - size_b)
            if rem_i >= 0 and rem_b not in (1, 2) and rem_i not in (1, 2):
                valid_loops.append((count_b, rem_b, rem_i))
        if not valid_loops:
            return False
        total_m2 = path_counts.get(2, 0)
        total_p3 = len(paths) - total_m2
        total_exc = sum(max(0, size - 3) for size in paths)
        path_states = [(0, 0, 0, 0)]
        for length, copies in path_counts.items():
            is2 = int(length == 2)
            is3 = 1 - is2
            exc = max(0, length - 3)
            path_states = [(size + take * length, p3 + take * is3, m2 + take * is2, ex + take * exc)
                           for size, p3, m2, ex in path_states
                           for take in range(copies + 1)
                           if size + take * length <= boundary]
        for count_b, rem_b, rem_i in valid_loops:
            count_i = cycles - count_b
            for size_pb, p3_b, m2_b, exc_b in path_states:
                free_b, free_i = rem_b - size_pb, rem_i - (path_total - size_pb)
                if free_b < 0 or free_i < 0:
                    continue
                b_rng = _side_cycles(rem_b, free_b, p3_b, m2_b, exc_b)
                i_rng = _side_cycles(rem_i, free_i, total_p3 - p3_b, total_m2 - m2_b, total_exc - exc_b)
                if b_rng is None or i_rng is None:
                    continue
                b_lo, b_hi = b_rng
                i_lo, i_hi = i_rng
                if count_b + b_lo + 2 * (count_i + i_lo) <= faces <= count_b + b_hi + 2 * (count_i + i_hi):
                    if b_hi > b_lo or (faces - (count_b + b_lo)) % 2 == 0:
                        return True
        return False
    # For large piece sets, check reachable loop and path sums plus unmarked vertices.
    loop_sums = _subset_sums(loops, min(boundary, loop_total))
    if boundary <= loop_total and (loop_sums >> boundary) & 1:
        k_lo = max(1, 2 * cycles - faces + 2)
        k_hi = min(cycles, boundary // 3, 2 * (cycles + max_new) - faces)
        if k_lo % 2 != faces % 2:
            k_lo += 1
        if k_lo <= k_hi:
            return True
    if interior <= loop_total and (loop_sums >> (loop_total - interior)) & 1:
        if max(1, faces - cycles - max_new) <= min(cycles, interior // 3, faces - cycles - 1):
            return True
    lo_s, hi_s = max(0, loop_total - interior + 3), min(loop_total, boundary - 3)
    if lo_s <= hi_s:
        start = (loop_sums >> lo_s) & ((1 << (hi_s - lo_s + 1)) - 1)
        if start:
            limit = min(boundary, loop_total + path_total)
            both = _subset_sums(paths, limit, start=start << lo_s)
            lo_t = max(0, boundary - free)
            if lo_t <= limit and ((both >> lo_t) & ((1 << (limit - lo_t + 1)) - 1)):
                return True
    return False


def _triangle_creases_fit(adjacent, pairs, faces, boundary):
    # Keep only counts for candidate triangles. A dense graph can have
    # many more candidates than the cage has faces.
    neighbours = {vertex: set(others) for vertex, others in adjacent.items()}
    choices = {(a, b): len(neighbours[a] & neighbours[b]) for a, b in pairs}
    forced_boundary = isolated_edges = 0
    for (a, b), count in choices.items():
        if not count:
            return False
        if count == 1:
            # Only an isolated triangle may be doubled without pinching a vertex.
            if len(neighbours[a]) == len(neighbours[b]) == 2:
                isolated_edges += 1
            else:
                forced_boundary += 1
    if forced_boundary > boundary:
        return False
    # Once the border is accounted for, every other edge needs two faces.
    needed = 2 if forced_boundary == boundary else 1
    if needed == 2:
        faces -= isolated_edges // 3
    pending = [edge for edge, count in choices.items() if count <= needed]
    forced, sides = set(), Counter()

    def use_side(u, v):
        sides[u, v] += 1
        if sides[u, v] == 1:
            return True
        # Filling this edge rules out each unused triangle on it.
        # Remove the edge so no triangle is ruled out twice.
        neighbours[u].remove(v)
        neighbours[v].remove(u)
        for w in neighbours[u] & neighbours[v]:
            if tuple(sorted((u, v, w))) in forced:
                continue
            for other in (u, v):
                edge = (other, w) if other < w else (w, other)
                choices[edge] -= 1
                if choices[edge] < needed:
                    return False
                if choices[edge] == needed:
                    pending.append(edge)
        return True

    while pending:
        a, b = pending.pop()
        if b not in neighbours[a]:
            continue
        for c in neighbours[a] & neighbours[b]:
            triangle = tuple(sorted((a, b, c)))
            if triangle in forced:
                continue
            forced.add(triangle)
            if len(forced) > faces:
                return False
            x, y, z = triangle
            if not (use_side(x, y) and use_side(x, z) and use_side(y, z)):
                return False
    return True


def _creases_fit(cage, pairs, degree):
    vertices, edges, faces, corners = (int(cage[name]) for name in ('vertices', 'edges', 'faces', 'face_corners'))
    boundary = 2 * edges - corners
    # A manifold vertex meets one face per edge, less one on the border.
    if max(degree.values(), default=0) > faces + 1 or sum(d > faces for d in degree.values()) > boundary:
        return False
    remaining = edges - len(pairs)
    unseen = vertices - len(degree)
    ones = sum(ends == 1 for ends in degree.values())
    needy = unseen + ones
    needed = 2 * unseen + ones
    if (2 if unseen else (1 if ones else 0)) > remaining:
        return False
    # Remaining edges cannot reuse pairs already creased inside the needy vertex set.
    used_in_needy = sum(degree[first] == 1 and degree[second] == 1 for first, second in pairs)
    if needed > remaining + min(remaining, needy * (needy - 1) // 2 - used_in_needy):
        return False
    if edges != vertices and not pairs:
        return True
    adjacent = {}
    for first, second in pairs:
        adjacent.setdefault(first, []).append(second)
        adjacent.setdefault(second, []).append(first)
    if edges != vertices:
        parts = _crease_components(adjacent, check_cut=not remaining)
        if parts is None:
            return False
        sizes = [size for size, _, _ in parts]
        euler = vertices - edges + faces
        if not remaining:
            components = len(sizes)
            # Every face alternates colors in a bipartite component. Bound
            # each component by both its available sides and its Euler limit.
            capacity = triangular = 0
            for size, count, bipartite in parts:
                maximum = min(count - size + 2, 2 * count // (4 if bipartite else 3))
                capacity += maximum
                if not bipartite:
                    triangular += maximum
            if faces > capacity or corners < 4 * faces - triangular or (not triangular and corners % 2):
                return False
            if corners == 3 * faces and not _triangle_creases_fit(adjacent, pairs, faces, boundary):
                return False
            if not boundary:
                return faces >= 2 * components and euler <= 2 * components
            total = open_min = 0
            for size in sorted(sizes, reverse=True):
                total += size
                open_min += 1
                if total >= boundary:
                    break
            open_count = max(open_min, 2 * components - faces)
            return open_count <= min(components, boundary // 3) and euler <= 2 * components - open_count
        # Adding the remaining edges can only merge crease components, and every
        # final component needs at least three vertices.
        small = unseen + sum(size for size in sizes if size < 3)
        max_components = sum(size >= 3 for size in sizes) + small // 3
        if not boundary:
            return euler <= 2 * max_components
        max_closed = min(max_components - 1, (vertices - boundary) // 3, (faces - 1) // 2)
        max_open = min(boundary // 3, faces)
        return euler <= min(max_components + max_closed, 2 * max_closed + max_open)
    # When E = V every vertex has degree two, so each closed cycle of creases is a full component.
    seen, loops, paths = set(), [], []
    for start in adjacent:
        if start in seen:
            continue
        stack, size, closed = [start], 0, True
        seen.add(start)
        while stack:
            node = stack.pop()
            size += 1
            if len(adjacent[node]) != 2:
                closed = False
            for neighbour in adjacent[node]:
                if neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        # Even an unfinished path must stay in one component.
        if size > max(boundary, vertices - boundary):
            return False
        if closed:
            # A completed loop cannot grow. Removing it from either set
            # must leave zero vertices or enough for another cycle.
            if not any(count == size or count >= size + 3 for count in (boundary, vertices - boundary)):
                return False
            loops.append(size)
        else:
            paths.append(size)
    cycles = len(loops)
    rest = vertices - sum(loops)
    if 0 < rest < 3:
        return False
    # Each component uses one face, plus another for each closed surface.
    interior = vertices - boundary
    free = rest - sum(paths)
    path_excess = sum(max(0, size - 3) for size in paths)
    pairs_only = paths.count(2)
    max_new = (0 if not rest else ((rest - path_excess) // 3 if free >= pairs_only else
                                   len(paths) - pairs_only + free + (pairs_only - free) // 2))
    fewest = max(cycles + int(rest > 0), faces - interior // 3, (faces + int(boundary > 0) + 1) // 2)
    most = min(cycles + max_new, (faces + boundary // 3) // 2, faces - int(interior > 0))
    if fewest > most:
        return False
    if rest:
        if most > cycles + 1:
            if not boundary or not interior:
                return True
            if not free and not pairs_only and fewest == cycles + len(paths):
                return _loops_fit(loops + paths, 2 * fewest - faces, boundary)
            return _degree_two_creases_fit(vertices, faces, boundary, loops, paths, max_new)
        # All remaining vertices must form one more loop.
        loops.append(rest)
    # Doubling every loop would give two faces each. Each single
    # loop removes one face and contributes its length to the border.
    return _loops_fit(loops, 2 * len(loops) - faces, boundary)


def _is_graphical(runs, max_crossing):
    # Erdős-Gallai checked at the end of each equal-degree run (and where a run crosses k = d).
    merged, total = {}, 0
    for value, count in runs:
        if count > 0:
            merged[value] = merged.get(value, 0) + count
            total += value * count
    if total % 2:
        return False
    items = sorted(merged.items(), reverse=True)
    vertices = sum(count for _, count in items)

    def holds(k):
        if k <= 0 or k > vertices:
            return True
        lhs, rhs, take_left = 0, k * (k - 1), k
        for value, count in items:
            take = min(take_left, count)
            lhs += take * value
            take_left -= take
            rest = count - take
            if rest:
                rhs += rest * min(value, k)
        # At most k*(k-1) ends stay within the first k vertices. The
        # others must cross the cut, using sides on the reported faces.
        return lhs <= min(rhs, k * (k - 1) + max_crossing)

    prefix = 0
    for value, count in items:
        # Within a run, the crossing demand peaks halfway to the degree.
        for k in (value, (value + 1) // 2):
            if prefix < k < prefix + count and not holds(k):
                return False
        prefix += count
        if not holds(prefix):
            return False
    return True


def _pole_runs(poles, total, max_pole):
    if poles == 0:
        return [[]] if total == 0 else []
    if total < 2 * poles or total > poles * max_pole:
        return []
    if total <= 3 * poles or total >= 5 * poles:
        quotient, remainder = divmod(total, poles)
        return [[(quotient + 1, remainder), (quotient, poles - remainder)]]
    if max_pole < 5:
        return []
    high_min = (total - 3 * poles + max_pole - 4) // (max_pole - 3)
    high_max = (total - 2 * poles) // 3
    if high_min > high_max:
        return []
    pivot = (total - 3 * poles + 1) // 2
    candidates = []
    for high in sorted({count for count in (pivot - 1, pivot) if high_min <= count <= high_max}):
        low_sum = min(3 * (poles - high), total - 5 * high)
        high_sum = total - low_sum
        qh, rh = divmod(high_sum, high)
        runs = [(qh + 1, rh), (qh, high - rh)]
        if poles - high:
            ql, rl = divmod(low_sum, poles - high)
            runs.extend([(ql + 1, rl), (ql, poles - high - rl)])
        candidates.append(runs)
    return candidates


def _valences_fit(vertices, edges, inner, outer, regular, poles, max_pole, max_crossing):
    vertices, edges, inner, outer, regular, poles, max_pole = (
        int(vertices), int(edges), int(inner), int(outer), int(regular), int(poles), int(max_pole))
    remaining = 2 * edges - 4 * regular
    interior = regular + poles
    low = max(2 * poles, remaining - outer * (vertices - 1))
    high = min(poles * max_pole, _max_interior_ends(inner, interior) - 4 * regular, remaining - 2 * outer)
    if low > high:
        return False
    if outer == 0:
        pole_totals = (remaining,) if low <= remaining <= high else ()
    else:
        free = poles + outer
        if remaining <= 3 * free or remaining >= 5 * free:
            ideal = (remaining * poles) // free
        elif remaining <= 3 * poles + 4 * outer:
            ideal = 3 * poles
        elif remaining >= 5 * poles + 4 * outer:
            ideal = 5 * poles
        else:
            ideal = remaining - 4 * outer
        target = min(high, max(low, ideal))
        pole_totals = sorted({total for total in (target - 1, target, target + 1) if low <= total <= high})
    for pole_total in pole_totals:
        outer_runs = []
        if outer:
            qo, ro = divmod(remaining - pole_total, outer)
            outer_runs = [(qo + 1, ro), (qo, outer - ro)]
        for pole_runs in _pole_runs(poles, pole_total, max_pole):
            if _is_graphical([(4, regular), *outer_runs, *pole_runs], max_crossing):
                return True
    return False


def subdivided_counts(cage, level):
    """Return the exact element counts of a manifold cage after Catmull-Clark subdivision.

    Every face corner becomes one quad, so only the first level depends on the face sizes.
    """
    _need(_whole(level, 1, LIMITS['levels']), 'LEVEL', 'Expected a whole subdivision level from 1 to 5.',
          asset='/level')
    fields = _definitions()['documents'][SURFACE]['properties']['cage']['properties']
    names = ('vertices', 'edges', 'faces', 'face_corners')
    _need(isinstance(cage, Mapping) and all(
        _whole(cage.get(name), fields[name]['minimum'], fields[name]['maximum']) for name in names),
        'CAGE', 'Expected bounded whole counts for the cage.', asset='/cage')
    vertices, edges, faces, corners = (int(cage[name]) for name in names)
    # A manifold edge has one or two sides. Every vertex is used, and so has at least two edges.
    # Open borders are disjoint loops of at least three distinct vertices.
    boundary = 2 * edges - corners
    interior = vertices - boundary
    _need((boundary == 0 or 3 <= boundary <= vertices) and
          2 * interior <= _max_interior_ends(edges - boundary, interior) and
          3 * faces <= corners <= faces * vertices and
          vertices <= edges <= corners <= min(2, faces) * edges and
          (edges != vertices or _cycle_faces(boundary, interior, faces)) and
          _euler_fits(vertices, edges, faces, boundary, interior),
          'CAGE', 'The counts cannot belong to one manifold cage.', asset='/cage')
    for _ in range(int(level)):
        vertices, edges, faces, corners = vertices + edges + faces, 2 * edges + corners, corners, 4 * corners
    return dict(vertices=vertices, edges=edges, faces=faces, face_corners=corners)


def _surface(value):
    cage = value['cage']
    counts = subdivided_counts(cage, value['level'])
    vertices, edges = int(cage['vertices']), int(cage['edges'])
    pairs, corner_ids = set(), set()
    degree = Counter()
    for index, crease in enumerate(value['edge_creases']):
        first, second = int(crease['vertices'][0]), int(crease['vertices'][1])
        # One spelling for each edge, so a repeat cannot hide behind the other direction.
        _need(first < second < vertices, 'CREASE', 'Name two vertices of the cage, the lower index first.',
              asset=f'/edge_creases/{index}/vertices')
        _need((first, second) not in pairs, 'CREASE', 'Each edge may have one crease.', asset=f'/edge_creases/{index}')
        pairs.add((first, second))
        degree.update((first, second))
    _need(len(pairs) <= edges, 'CREASE', 'There are more creased edges than edges in the cage.', asset='/edge_creases')
    _need(_creases_fit(cage, pairs, degree), 'CREASE', 'The creased edges cannot fit the declared manifold cage.',
          asset='/edge_creases')
    for index, crease in enumerate(value['vertex_creases']):
        vertex = crease['vertex']
        _need(vertex < vertices, 'CREASE', 'Name a vertex of the cage.', asset=f'/vertex_creases/{index}/vertex')
        _need(vertex not in corner_ids, 'CREASE', 'Each vertex may have one crease.', asset=f'/vertex_creases/{index}')
        corner_ids.add(vertex)
    # Three float32 coordinates per vertex and four uint32 indices per quad.
    counts['memory_bytes'] = 12 * counts['vertices'] + 16 * counts['faces']
    for name in BUDGET:
        limit = value['limits'][name]
        _need(counts[name] <= limit, 'MODEL3D_TOPOLOGY_LIMIT', f'The subdivided surface exceeds its {name} budget.',
              asset='/limits/' + name, expected=limit, observed=counts[name])


def _ratio_fits(value, part, total):
    if not total or value is None:
        return not total and value is None
    number = value.decimal if isinstance(value, JsonFloat) else Decimal(str(value))
    # Compare the original token times the count with exact decimal limits.
    # Round outwards so even a long token just beyond a limit stays outside.
    with localcontext() as context:
        context.prec = 28
        tolerance = RATIO_TOLERANCE * total
        context.rounding = ROUND_FLOOR
        if number * total < part - tolerance:
            return False
        context.rounding = ROUND_CEILING
        return number * total <= part + tolerance


def _triangle_volume_fits(vertices, poles, pole_ends, forced_twos):
    # A degree-two vertex forces an isolated doubled triangle. Reserve
    # whole triples, leaving poles of degree three or at least five.
    twos = 3 * ((forced_twos + 2) // 3)
    # Each further triple adds three surplus ends and reduces capacity.
    # Only a surplus of one or a parity gap can require a second try.
    for reserved in (twos, twos + 3):
        left = poles - reserved
        size = vertices - reserved
        surplus = pole_ends - 2 * reserved - 3 * left
        if left < 0 or (vertices > poles and size < 5):
            return False
        if not left:
            return surplus == 0
        if size < 4 or surplus > (size - 4) * left:
            return False
        # Each remaining pole can take zero or 2..size-4 extra ends.
        if surplus == 0 or (surplus >= 2 and (size >= 7 or (size == 6 and surplus % 2 == 0))):
            return True
    return False


def _result(value):
    def check(condition, message, name=''):
        _need(condition, 'TOPOLOGY', message, asset='/result' + name)

    vertices, edges, corners = int(value['vertices']), int(value['edges']), int(value['face_corners'])
    triangles, quads, ngons = int(value['triangles']), int(value['quads']), int(value['ngons'])
    boundary, nonmanifold = int(value['boundary_edges']), int(value['non_manifold_edges'])
    interior, regular, poles = (int(value[name]) for name in
                                ('interior_vertices', 'interior_valence4_vertices', 'singularity_poles'))
    faces = triangles + quads + ngons
    ngon_corners = corners - 3 * triangles - 4 * quads
    check(faces > 0 and (not quads or vertices >= 4) and 5 * ngons <= ngon_corners <= vertices * ngons,
          'Face corners must agree with the face counts.')
    check(2 * edges <= vertices * (vertices - 1), 'Each edge needs a distinct vertex pair.', '/edges')
    check(boundary + nonmanifold <= edges, 'A defect count exceeds its element count.')
    # Each corner starts one side. Inner edges have two sides, boundary edges one, nonmanifold edges three or more.
    # A simple face can contribute at most one side to any edge.
    inner = edges - boundary - nonmanifold
    nonmanifold_sides = corners - boundary - 2 * inner
    check((not inner or faces >= 2) and 3 * nonmanifold <= nonmanifold_sides <= faces * nonmanifold,
          'Face and edge counts cannot belong to one mesh.')
    # An interior vertex touches no boundary or nonmanifold edge, and each of those edges has two ends.
    outer, open_edges = vertices - interior, boundary + nonmanifold
    check(2 <= outer <= 2 * open_edges if open_edges else outer == 0,
          'Interior vertices must agree with the boundary and nonmanifold edges.', '/interior_vertices')
    check(2 * open_edges <= outer * (outer - 1),
          'Boundary and nonmanifold edges need distinct outer vertex pairs.', '/interior_vertices')
    check(regular + poles == interior, 'Every interior vertex is either regular or a pole.', '/singularity_poles')
    # Each face contributes two sides at every vertex, so odd-sided edges have even
    # degree at every outer vertex: at most 2 * floor((outer - 1) / 2) each.
    max_odd_edges = outer * ((outer - 1) // 2)
    # Without multi-sided edges, boundary cycles may share vertices but cannot have loose ends.
    if boundary and not nonmanifold:
        check(3 <= outer <= boundary <= max_odd_edges and
              (outer % 2 == 0 or max_odd_edges - boundary not in (1, 2)),
              'Boundary edges must form cycles.', '/boundary_edges')
    if nonmanifold:
        # Each face contributes two sides at each vertex. Odd-sided edges
        # therefore form cycles. Each even nonmanifold edge needs >= 4 sides.
        min_odd = max(nonmanifold_sides % 2, 4 * nonmanifold - nonmanifold_sides)
        max_odd = min(nonmanifold, max_odd_edges - boundary)
        if faces % 2 == 0:
            max_odd = min(max_odd, faces * nonmanifold - nonmanifold_sides)
        else:
            min_odd = max(min_odd, nonmanifold_sides - (faces - 1) * nonmanifold)
        # Odd edges use at most one vertex each in their cycles. Each
        # remaining even edge can account for at most two more outer vertices.
        max_odd = min(max_odd, 2 * open_edges - outer - boundary)
        required = max(min_odd, 3 - boundary)
        required += (nonmanifold_sides - required) % 2
        if outer % 2 and max_odd_edges - (boundary + required) in (1, 2):
            required += 2
        check(boundary + min_odd == 0 or required <= max_odd,
              'Odd-sided edges must form cycles.')
        if nonmanifold == 1:
            # Each side needs another edge at each endpoint. Reusing a
            # neighbour costs an inner edge, and the two ends cannot share it.
            check(nonmanifold_sides <= vertices - 2 + inner // 2,
                  'The shared edge needs more distinct neighbours.')
            if triangles == nonmanifold_sides == faces:
                # Every other vertex completes one triangle or a doubled
                # pair. Only the latter uses two inner edges.
                check(edges == 1 + 2 * (vertices - 2) and inner == 2 * interior and not regular,
                      'The triangle fan must account for every vertex and edge.')
    if edges == vertices:
        check(outer == open_edges and _cycle_sizes_fit(boundary, interior, nonmanifold, nonmanifold_sides,
                                                       triangles, quads, ngons, ngon_corners - 5 * ngons),
              'Faces on a degree-two component must all follow the same cycle.')
    check(value['signed_volume_m3'] is None or
          (open_edges == 0 and (vertices - edges + faces) % 2 == 0 and
           _euler_fits(vertices, edges, faces, 0, vertices)),
          'Only a closed manifold mesh has a volume.', '/signed_volume_m3')
    # Each remaining vertex needs at least two distinct neighbours. Only outer vertices
    # may still have valence four. Each interior vertex has one face per incident edge.
    max_interior = min(vertices - 1, faces)
    max_pole = 3 if max_interior == 4 else max_interior
    # Each polygon crosses a cut an even number of times. A triangle
    # supplies at most two crossing sides, and every closed edge uses two.
    max_crossing = edges if open_edges else (corners - triangles) // 2
    check((not regular or max_interior >= 4) and
          4 * regular <= _max_interior_ends(inner, regular) and
          4 * regular + 2 * poles <= _max_interior_ends(inner, interior) and
          _valences_fit(vertices, edges, inner, outer, regular, poles, max_pole, max_crossing),
          'This many vertices of valence 4 cannot fit the edge count.', '/interior_valence4_vertices')
    if not open_edges and triangles == faces:
        # At an interior vertex of degree two, both triangles use the same
        # three edges. An unpaired triangle needs three neighbours across
        # its edges, hence at least four vertices of degree three or more.
        pole_ends = 2 * edges - 4 * regular
        forced_twos = max(0, 3 * poles - pole_ends)
        if value['signed_volume_m3'] is not None:
            # With no surplus edges every component is two oppositely
            # wound triangles on the same three points.
            check(edges != vertices or _exact(value['signed_volume_m3']) == 0,
                  'Doubled triangles enclose zero volume.', '/signed_volume_m3')
            check(_triangle_volume_fits(vertices, poles, pole_ends, forced_twos),
                  'Degree-two vertices must form isolated triangles for a volume.', '/signed_volume_m3')
        if vertices - forced_twos < 4:
            # All triangles are paired. Each contributes two edges at each
            # vertex, so poles have even degree two or at least six.
            check(pole_ends == 2 * poles or (max_pole >= 6 and pole_ends >= 2 * poles + 4),
                  'Paired triangles require even valences.', '/interior_valence4_vertices')
    for name, part, total in (('quad_ratio', quads, faces), ('interior_valence4_ratio', regular, interior)):
        check(_ratio_fits(value[name], part, total),
              'A ratio must follow from its counts, and is null when there is nothing to count.', '/' + name)


def _report(value):
    completed, output = value['status'] == 'completed', value['output']
    _need((value['result'] is not None) == completed, 'STATUS', 'Exactly the completed runs have a result.',
          asset='/result')
    # Without a target the run only audits its source, and the result describes that mesh.
    _need((output is not None) == (completed and value['target_faces'] is not None), 'OUTPUT',
          'Exactly the completed runs with a target have an output.', asset='/output')
    audit = value['target_faces'] is None
    _need(not audit or value['symmetry_axis'] is None, 'OUTPUT', 'An audit cannot request symmetry.',
          asset='/symmetry_axis')
    _need(audit == (value['preserve_sharp'] is None), 'OUTPUT',
          'Exactly the runs with a target say whether sharp edges are kept.', asset='/preserve_sharp')
    if completed:
        _result(value['result'])


def _displacement(value):
    _need(value['channels'] == 'vector' or value['space'] == 'tangent', 'ENCODING',
          'A height is measured along the surface normal, so its space is tangent.', asset='/space')
    _need(value['bit_depth'] != 'float32_exr' or _exact(value['midlevel']) == 0, 'ENCODING',
          'Float pixels hold signed values, so their midlevel is 0.', asset='/midlevel')

    image = value['image']
    channels = 3 if value['channels'] == 'vector' else 1
    size = int(image['width']) * int(image['height']) * channels * (4 if value['bit_depth'] == 'float32_exr' else 2)
    _need(size <= MODEL3D_LIMITS['file_bytes'], 'LIMIT', 'Uncompressed pixels exceed the file limit.',
          asset='/image', expected=MODEL3D_LIMITS['file_bytes'], observed=size)


_SEMANTICS = dict(zip(KINDS, (_surface, _report, _displacement)))
# These files play different parts in one run, so none may stand in for another.
_SEPARATE = {REPORT: ('source', 'output'), DISPLACEMENT: ('base_cage', 'surface', 'sculpt')}


def check_surface(displacement, surface):
    """Check that a displacement spec and the subdivision spec it names use the same cage.

    The caller still has to compare the subdivision spec with its declared SHA-256.
    """
    for value, kind in ((displacement, DISPLACEMENT), (surface, SURFACE)):
        validate_contract(value)
        _need(value['kind'] == kind, 'KIND', 'Expected a different kind of document.', expected=kind)
    base, cage = displacement['base_cage'], surface['cage']['file']
    _need((base['sha256'], base['bytes']) == (cage['sha256'], cage['bytes']), 'SURFACE',
          'The subdivision spec describes another cage.', asset='/surface')
    _inventory(displacement, surface)
    return displacement


@lru_cache(maxsize=1)
def _validator_class():
    from jsonschema import Draft202012Validator, validators

    types = Draft202012Validator.TYPE_CHECKER

    def exact_integer(checker, value):
        return not isinstance(value, RoundedJsonInteger) and types.is_type(value, 'integer')

    def exact_bound(keyword):
        validate = Draft202012Validator.VALIDATORS[keyword]

        def compare(validator, bound, value, schema):
            if isinstance(value, (JsonFloat, int)) and isinstance(bound, float):
                # Neither 1e-9 nor 1e27 is exactly representable as a float.
                bound = Decimal(str(bound))
            value = _exact(value)
            yield from validate(validator, bound, value, schema)

        return compare

    bounds = {key: exact_bound(key) for key in ('minimum', 'maximum')}
    return validators.extend(Draft202012Validator, bounds, type_checker=types.redefine('integer', exact_integer))


def _schema_error(value, schema):
    """Return the first error, followed into the first branch of a nullable field."""
    # The version uses const alone, which compares a rounded float equal to 1.
    _need(not isinstance(value.get('schema_version'), RoundedJsonInteger), 'SCHEMA',
          'Expected an exact schema version.', asset='/schema_version')
    error = next(_validator_class()(schema).iter_errors(value), None)
    while error and error.context:
        error = next(item for item in error.context if item.schema_path[0] == 0)
    return error


def validate_contract(value):
    """Validate strict shape and internal consistency; never read files or run an operation."""
    finite_json(value)
    kind = value.get('kind') if isinstance(value, dict) else None
    _need(isinstance(kind, str) and kind in KINDS, 'KIND', 'Expected a versioned subdivision or retopology document.',
          expected=list(KINDS))
    try:
        error = _schema_error(value, schemas()[kind + '.schema.json'])
    except ImportError as exc:
        raise RigError('SUBD_RETOPO_DEPENDENCY', 'Install requirements-rig.txt for contract validation.',
                       stage='subd-retopo') from exc
    if error:
        # Library messages repeat the rejected value or field name, which may be a local path.
        # Only a missing field's name comes from the schema.
        message, expected = 'This value is not valid here.', {error.validator: error.validator_value}
        if error.validator in ('required', 'pattern'):
            message, expected = error.message if error.validator == 'required' else message, None
        elif error.validator == 'additionalProperties':
            message, expected = 'This object has an unknown field.', list(error.schema['properties'])
        raise RigError('SUBD_RETOPO_SCHEMA', message, stage='subd-retopo', expected=expected,
                       asset='/' + '/'.join(map(str, error.absolute_path)))
    _SEMANTICS[kind](value)
    _inventory(value)
    separate = [value[name]['path'] for name in _SEPARATE.get(kind, ()) if value[name] is not None]
    _need(len(set(separate)) == len(separate), 'PATH', 'Each of these files needs its own path.',
          expected=list(_SEPARATE.get(kind, ())))
    return value


def _inventory(value, surface=None):
    """Check all declarations sharing one project root and byte budget."""
    fields = list(_file_fields(value))
    if surface is not None:
        fields.extend(('/surface' + pointer, item) for pointer, item in _file_fields(surface))
    files, aliases = {}, {}
    for pointer, item in fields:
        try:
            path = portable_name(item['path'])
        except RigError:
            raise RigError('RIG_PATH', 'Expected a portable relative path.', stage='subd-retopo',
                           asset=pointer) from None
        alias = unicodedata.normalize('NFC', path).casefold()
        _need(path == unicodedata.normalize('NFC', path) and aliases.setdefault(alias, path) == path, 'PATH',
              'Paths must use Unicode NFC and must not case-collide.', asset=pointer)
        _need(files.setdefault(path, item) == item, 'HASH_CONFLICT', 'Conflicting records for the same path.',
              asset=pointer)
    _need(sum(item['bytes'] for item in files.values()) <= MODEL3D_LIMITS['total_bytes'], 'LIMIT',
          'Declared payloads exceed the total file limit.', expected=MODEL3D_LIMITS['total_bytes'])
