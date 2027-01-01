"""Metric flanged quarter-bend pipe geometry in canonical metres.

The result is a sampled mesh assembly. It is intended for environment layout,
not engineering certification or native CAD interchange.
"""
import math

import numpy as np

from opencad_bolt_pattern import expand_pattern
from rig_models import Geometry, Mesh, validate_geometry
from typography_caps import triangulate_rings


MAX_RESOLUTION = 256


def _positive(config, name):
    value = config.get(name)
    if isinstance(value, bool):
        raise ValueError(f'{name} must be positive and finite')
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'{name} must be positive and finite') from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be positive and finite')
    return value / 1000


def _drilled_flange(name, center, axis, outer, inner, bolt_centers, hole_radius,
                    thickness, n):
    """Closed polygonal flange with a bore and a bolt circle of through holes."""
    center = np.asarray(center, dtype=float)
    axis = np.asarray(axis, dtype=float)
    ref = np.array([0., 0., 1.]) if abs(axis[2]) < .9 else np.array([1., 0., 0.])
    x = np.cross(ref, axis); x /= np.linalg.norm(x)
    y = np.cross(axis, x)
    count = len(bolt_centers)
    hole_steps = 8
    # Keep the cap triangles comfortably above GLB float32 precision at
    # meter-scale coordinates; pipe sweep resolution remains independent.
    ring_steps = min(n, 24, (256 - count * hole_steps) // 2)
    if ring_steps < 12:
        raise ValueError('bolt count exceeds the bounded flange tessellation budget')
    def circle(cx, cy, radius, steps, direction=1, phase=0):
        return [(cx + radius*math.cos(direction*math.tau*(i+phase)/steps),
                 cy + radius*math.sin(direction*math.tau*(i+phase)/steps)) for i in range(steps)]
    rings = [circle(0, 0, outer, ring_steps), circle(0, 0, inner, ring_steps, -1)]
    for placement in bolt_centers:
        offset = np.asarray(placement, dtype=float) - center
        rings.append(circle(float(np.dot(offset, x)), float(np.dot(offset, y)),
                            hole_radius, hole_steps, -1, .37))
    profile, cap, boundaries = triangulate_rings(rings)
    profile = np.asarray(profile, dtype=float)
    m = len(profile)
    points = np.empty((2*m, 3), dtype=float)
    for i, (u, v) in enumerate(profile):
        base = center + u*x + v*y
        points[i] = base - thickness/2*axis
        points[m+i] = base + thickness/2*axis
    faces = []
    for a, b, c in cap:
        faces.extend(((m+a, m+b, m+c), (c, b, a)))
    for boundary in boundaries:
        for i, a in enumerate(boundary):
            b = boundary[(i+1) % len(boundary)]
            faces.extend(((a, b, m+b), (a, m+b, m+a)))
    return Mesh(name, points, np.asarray(faces, dtype=np.int64), name=name)


def _pipe_mesh(bore, outer, radius, length, n, arc_steps):
    """Loft the hollow section along the two straights and quarter arc."""
    path = []
    # start straight, then a tangent-continuous arc from +X to +Y
    for i in range(5):
        t = i / 4
        path.append(((-length + length*t, 0., 0.), (1., 0., 0.)))
    for i in range(1, arc_steps + 1):
        angle = -math.pi/2 + (math.pi/2)*i/arc_steps
        path.append(((radius*math.cos(angle), radius + radius*math.sin(angle), 0.),
                     (-math.sin(angle), math.cos(angle), 0.)))
    for i in range(1, 5):
        t = length*i/4
        path.append(((radius, radius+t, 0.), (0., 1., 0.)))
    rings = len(path)
    pos = np.empty((rings*2*n, 3), dtype=float)
    for k, (center, tangent) in enumerate(path):
        c = np.asarray(center); tangent = np.asarray(tangent)
        # radial frame in XY plane and fixed binormal Z
        normal = np.array([-tangent[1], tangent[0], 0.])
        for j in range(n):
            a = math.tau*j/n
            radial = math.cos(a)*normal + np.array([0., 0., math.sin(a)])
            pos[(k*2)*n+j] = c + outer*radial
            pos[(k*2+1)*n+j] = c + bore*radial
    faces = []
    for k in range(rings-1):
        for j in range(n):
            q=(j+1)%n; a=k*2*n+j; b=k*2*n+q; c=(k+1)*2*n+j; d=(k+1)*2*n+q
            ai=a+n; bi=b+n; ci=c+n; di=d+n
            faces.extend(((a,b,d),(a,d,c),(ai,di,bi),(ai,ci,di)))
    # End caps are annular strips, closing the hollow tube.
    for base, reverse in ((0, True), ((rings-1)*2*n, False)):
        for j in range(n):
            q=(j+1)%n; o=base+j; on=base+q; inn=base+n+j; innn=base+n+q
            tris=((o,on,innn),(o,innn,inn))
            faces.extend(tuple(reversed(t)) if reverse else t for t in tris)
    return Mesh('pipe_elbow', pos, np.asarray(faces, dtype=np.int64), name='pipe_elbow')


def flanged_pipe_elbow(config):
    """Return sampled pipe and two end flanges from metric millimetre config.

    The parameter mapping uses millimetres except for integer ``bolt_count``
    and ``resolution``. Coordinates are converted to canonical metres.
    """
    if not isinstance(config, dict):
        raise ValueError('config must be a mapping')
    bore = _positive(config, 'bore_diameter_mm') / 2
    wall = _positive(config, 'wall_thickness_mm')
    radius = _positive(config, 'bend_radius_mm')
    length = _positive(config, 'pipe_length_mm')
    flange_d = _positive(config, 'flange_outer_diameter_mm')
    flange_t = _positive(config, 'flange_thickness_mm')
    circle_d = _positive(config, 'bolt_circle_diameter_mm')
    hole_d = _positive(config, 'bolt_hole_diameter_mm')
    count = config.get('bolt_count')
    n = config.get('resolution', 48)
    if type(count) is not int or not 3 <= count <= 16:
        raise ValueError('bolt_count must be an integer from 3 to 16')
    if type(n) is not int or not 16 <= n <= MAX_RESOLUTION:
        raise ValueError(f'resolution must be an integer from 16 to {MAX_RESOLUTION}')
    outer = bore + wall
    if wall >= bore or radius <= outer or length <= outer:
        raise ValueError('wall, straight length and bend radius are incompatible')
    flange_r = flange_d/2
    flange_n = min(n, 24, (256 - count * 8) // 2)
    if flange_n < 12 or flange_r * math.cos(math.pi/flange_n) <= circle_d/2 + hole_d/2 or flange_r <= outer:
        raise ValueError('flange has insufficient outer margin')
    if circle_d/2 <= outer + hole_d/2:
        raise ValueError('bolt holes overlap the pipe bore or wall')
    pattern = dict(type='bolt_circle', count=count, pitch_diameter=circle_d,
                   clearance_diameter=hole_d)
    inlet = expand_pattern(pattern, dict(center=(0, 0, 0), normal=(1, 0, 0), reference=(0, 1, 0)))
    outlet = expand_pattern(pattern, dict(center=(0, 0, 0), normal=(0, 1, 0), reference=(1, 0, 0)))
    if any(math.hypot(p['center'][0], p['center'][1]) + hole_d/2 >= flange_r * math.cos(math.pi/flange_n)
           for p in inlet+outlet):
        raise ValueError('bolt hole has insufficient flange edge margin')
    # A major radius smaller than the outside tube radius self-intersects.
    arc_steps = max(8, min(n, math.ceil((math.pi/2) / max(2*math.acos(max(-1., 1.-.001/radius)), 1e-4))))
    meshes = [_pipe_mesh(bore, outer, radius, length, n, arc_steps)]
    # Flange centers coincide with the two pipe end planes, centered over the
    # end annuli. Their axes follow the local pipe tangents.
    inlet_center = np.array((-length, 0., 0.))
    outlet_center = np.array((radius, radius + length, 0.))
    inlet_bolts = [np.asarray(p['center']) + inlet_center for p in inlet]
    outlet_bolts = [np.asarray(p['center']) + outlet_center for p in outlet]
    meshes.append(_drilled_flange('flange_inlet', inlet_center, (1, 0, 0), flange_r,
                                  bore, inlet_bolts, hole_d/2, flange_t, n))
    meshes.append(_drilled_flange('flange_outlet', outlet_center, (0, 1, 0), flange_r,
                                  bore, outlet_bolts, hole_d/2, flange_t, n))
    # Keep the base centered in X/Z and place its bottom plane on canonical Y=0.
    all_points = np.concatenate([m.positions for m in meshes])
    lower, upper = all_points.min(axis=0), all_points.max(axis=0)
    shift = np.array(((lower[0] + upper[0])/2, lower[1], (lower[2] + upper[2])/2))
    for mesh in meshes:
        mesh.positions -= shift
    geometry = Geometry(meshes, [dict(name='Pipe and flange metal')])
    validate_geometry(geometry)
    return geometry
