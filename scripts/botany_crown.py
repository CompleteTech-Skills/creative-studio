"""Build bounded, deterministic low-poly foliage for botanical tree frames."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CrownMesh:
    """Indexed crown geometry, with one normal and UV per vertex."""
    vertices: tuple
    triangles: tuple
    uvs: tuple
    normals: tuple
    leaf_count: int


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def _unit(v):
    scale = max(abs(x) for x in v)
    if not math.isfinite(scale) or scale == 0:
        return None
    scaled = tuple(x/scale for x in v)
    length = math.hypot(*scaled)
    return tuple(x/length for x in scaled)


def _group_size(mode, whorl_size):
    return 2 if mode == 'opposite' else whorl_size if mode == 'whorled' else 1


def _leaf_angle(mode, node, within_group, whorl_size):
    if mode == 'alternate':
        return math.pi * node
    if mode == 'opposite':
        return math.pi/2 * node + math.pi * within_group
    if mode == 'whorled':
        return math.pi/whorl_size * node + math.tau * within_group / whorl_size
    return math.radians(137.50776405003785) * node


def build_crown(segments, *, leaf_length, leaf_width, leaves_per_twig,
                phyllotaxis='alternate', whorl_size=None, twig_angle_deg=45.0,
                mode='blade', max_leaves=10000, max_vertices=100000,
                max_triangles=100000):
    """Return cambered indexed cards on terminal segments.

    ``segments`` use the native tree frame ``(right, forward, tangent)`` and
    endpoint coordinates. ``mode='spray'`` makes two crossed cards per leaf.
    ``leaves_per_twig`` counts blades. Modes with whorls place them in groups
    at each axial node; node groups sit at equal interior intervals along the
    twig. Output coordinates remain in the input branch frame.
    """
    if not isinstance(segments, (tuple, list)):
        raise ValueError('segments must be a sequence')
    if phyllotaxis not in ('alternate', 'opposite', 'whorled', 'fibonacci'):
        raise ValueError('unsupported phyllotaxis')
    if phyllotaxis == 'whorled' and (type(whorl_size) is not int or not 3 <= whorl_size <= 12):
        raise ValueError('whorl_size must be an integer from 3 to 12')
    if mode not in ('blade', 'spray'):
        raise ValueError('mode must be blade or spray')
    for name, value in (('leaf_length', leaf_length), ('leaf_width', leaf_width)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    if type(leaves_per_twig) is not int or not 1 <= leaves_per_twig <= 10000:
        raise ValueError('leaves_per_twig must be an integer from 1 to 10000')
    if isinstance(twig_angle_deg, bool) or not isinstance(twig_angle_deg, (int, float)) or not math.isfinite(twig_angle_deg):
        raise ValueError('twig_angle_deg must be finite')
    for name, value in (('max_leaves', max_leaves), ('max_vertices', max_vertices), ('max_triangles', max_triangles)):
        if type(value) is not int or value < 0:
            raise ValueError(f'{name} must be a nonnegative integer')

    child_count = [0] * len(segments)
    for segment in segments:
        start, end = getattr(segment, 'start', None), getattr(segment, 'end', None)
        if start is None or end is None or len(start) != 3 or len(end) != 3:
            raise ValueError('segments require finite start and end points')
        delta = tuple(end[i]-start[i] for i in range(3))
        if any(not math.isfinite(x) for x in (*start, *end)) or _unit(delta) is None:
            raise ValueError('degenerate segment')
        parent = getattr(segment, 'parent', None)
        if parent is not None:
            if type(parent) is not int or not 0 <= parent < len(segments):
                raise ValueError('invalid segment parent')
            child_count[parent] += 1
    terminal_count = sum(count == 0 for count in child_count)
    group_size = _group_size(phyllotaxis, whorl_size)
    nodes_per_twig = (leaves_per_twig + group_size - 1) // group_size
    requested = terminal_count * leaves_per_twig
    leaf_count = min(requested, max_leaves)
    # Sample the ordered twig/node slots at equal intervals. Midpoint sampling
    # gives a stable, evenly spread subset even when the budget is very small.
    selected = set()
    if leaf_count == requested:
        selected.update(range(requested))
    elif leaf_count:
        selected.update(math.floor((i + .5) * requested / leaf_count) for i in range(leaf_count))
    blades_per_leaf = 2 if mode == 'spray' else 1
    vertex_count = leaf_count * blades_per_leaf * 4
    triangle_count = leaf_count * blades_per_leaf * 2
    if vertex_count > max_vertices or triangle_count > max_triangles:
        raise ValueError('crown mesh exceeds vertex or triangle budget')

    vertices, triangles, uvs, normals = [], [], [], []
    terminal_ordinal = 0
    twig_angle = math.radians(twig_angle_deg)
    for index, segment in enumerate(segments):
        if child_count[index]:
            continue
        frame = getattr(segment, 'frame', None)
        if not isinstance(frame, (tuple, list)) or len(frame) != 3:
            raise ValueError('segment frame must have three axes')
        right, forward, axis = (_unit(tuple(vector)) for vector in frame)
        if right is None or forward is None or axis is None:
            raise ValueError('segment frame axes must be nonzero')
        if abs(sum(right[j]*forward[j] for j in range(3))) > 1e-5 or abs(sum(axis[j]*right[j] for j in range(3))) > 1e-5 or abs(sum(axis[j]*forward[j] for j in range(3))) > 1e-5:
            raise ValueError('segment frame axes must be orthogonal')
        for node in range(nodes_per_twig):
            fraction = (node + 1) / (nodes_per_twig + 1)
            origin = tuple(segment.start[j] + fraction*(segment.end[j]-segment.start[j]) for j in range(3))
            for within_group in range(min(group_size, leaves_per_twig-node*group_size)):
                blade_ordinal = node*group_size + within_group
                slot = terminal_ordinal * leaves_per_twig + blade_ordinal
                if slot not in selected:
                    continue
                theta = _leaf_angle(phyllotaxis, node, within_group, whorl_size)
                radial = tuple(math.cos(theta)*forward[j] - math.sin(theta)*right[j] for j in range(3))
                midrib = _unit(tuple(math.cos(twig_angle)*axis[j] + math.sin(twig_angle)*radial[j] for j in range(3)))
                upper = _unit(tuple(math.sin(twig_angle)*axis[j] - math.cos(twig_angle)*radial[j] for j in range(3)))
                side0 = _unit(_cross(midrib, upper))
                if midrib is None or upper is None or side0 is None:
                    raise ValueError('degenerate leaf frame')
                rotations = (0.0, math.pi/2) if mode == 'spray' else (0.0,)
                for roll in rotations:
                    side = _unit(tuple(math.cos(roll)*side0[j] + math.sin(roll)*upper[j] for j in range(3)))
                    normal = _unit(_cross(side, midrib))
                    base = len(vertices)
                    for u, v in ((0., 0.), (1., 0.), (1., 1.), (0., 1.)):
                        lateral = (u - .5) * leaf_width
                        along = v * leaf_length
                        camber = .10 * leaf_width * (1 - (2*u-1)**2)
                        vertices.append(tuple(origin[j] + midrib[j]*along + side[j]*lateral + normal[j]*camber for j in range(3)))
                        uvs.append((u, v))
                        normals.append(normal)
                    triangles.extend(((base, base+1, base+2), (base, base+2, base+3)))
        terminal_ordinal += 1
    return CrownMesh(tuple(vertices), tuple(triangles), tuple(uvs), tuple(normals), leaf_count)
