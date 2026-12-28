"""Build a rectangular signage backing mesh from a validated signage record.

``build_plate`` returns vertices in meters, outward-wound indexed triangles,
 and the plate material slot. Bores use 32 straight segments; their polygonal
 area is about 0.64% smaller than the specified circular clearance area.
 The front is at z=0 and the back at z=-thickness. No lettering is made.
"""
import math

from typography_contracts import SIGNAGE, SCREW_HOLES_M, validate_contract
from typography_caps import _bridge_holes, _clip_ears, _usable_cap_triangle

BORE_SEGMENTS = 32


def build_plate(spec):
    """Validate *spec* and construct its flat or front-chamfered plate."""
    validate_contract(spec)
    if spec['kind'] != SIGNAGE:
        raise ValueError('Expected a cad-signage-spec.')
    plate = spec['plate']
    if plate['shape'] not in ('rect', 'chamfered'):
        raise ValueError('Unsupported plate shape: ' + plate['shape'])
    w, h, t = (plate[k] for k in ('width_m', 'height_m', 'thickness_m'))
    chamfer = plate.get('chamfer_m', 0)

    def rectangle(inset):
        x, y = w/2-inset, h/2-inset
        return [(-x, -y), (x, -y), (x, y), (-x, y)]

    rings = [rectangle(chamfer)]
    for hole in spec['mounting_holes']:
        x, y = hole['position_m']
        radius = SCREW_HOLES_M[hole['screw']]/2
        # Clockwise: the solid is on the left of every boundary.
        rings.append([(x + radius*math.cos(-2*math.pi*i/BORE_SEGMENTS),
                       y + radius*math.sin(-2*math.pi*i/BORE_SEGMENTS)) for i in range(BORE_SEGMENTS)])

    points = [p for ring in rings for p in ring]
    boundaries = []
    start = 0
    for ring in rings:
        boundaries.append(list(range(start, start+len(ring))))
        start += len(ring)
    # The contract ensures separated circles and a positive rim. Use the same
    # bridge and ear predicates as the bounded glyph cap helper, without its
    # glyph-specific 256-point input limit (a plate can have 64 holes).
    def triangulate(coords):
        boundary = _bridge_holes(coords, boundaries)
        faces, remaining = _clip_ears(coords, boundary, 0, 0, 0)
        if len(remaining) != 3 or not _usable_cap_triangle(*(coords[i] for i in remaining), 0):
            raise ValueError('Plate cannot be triangulated without degeneracy.')
        return faces + [remaining]

    caps = triangulate(points)

    n = len(points)
    vertices = [(x, y, 0) for x, y in points]
    # Back uses the full outer rectangle; holes have the same positions.
    back = rectangle(0) + points[4:]
    vertices.extend((x, y, -t) for x, y in back)
    triangles = [tuple(face) for face in caps]
    back_caps = triangulate(back) if chamfer else caps
    triangles.extend((a+n, c+n, b+n) for a, b, c in back_caps)

    def wall(top, bottom):
        for i, a in enumerate(top):
            b = top[(i+1) % len(top)]
            c, d = bottom[(i+1) % len(top)], bottom[i]
            triangles.extend(((a, d, c), (a, c, b)))

    for ring in boundaries[1:]:
        wall(ring, [i+n for i in ring])
    if chamfer:
        middle = list(range(len(vertices), len(vertices)+4))
        vertices.extend((x, y, -chamfer) for x, y in rectangle(0))
        wall(boundaries[0], middle)
        wall(middle, [i+n for i in boundaries[0]])
    else:
        wall(boundaries[0], [i+n for i in boundaries[0]])
    return dict(vertices=vertices, triangles=triangles, material_slot=spec['plate_material_slot'])
