"""Constant-width folded sheet-metal brackets in canonical meter coordinates."""
import math

import numpy as np

from opencad_sheetmetal import unfold
from rig_models import Geometry, Mesh

MAX_SEGMENTS_PER_BEND = 256


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def folded_bracket(spec, segments_per_bend=8):
    """Return an extruded, closed mesh for a validated SheetMetalSpec.

    Flange lengths retain the outside-corner convention used by ``unfold``.
    Circular bend surfaces use inside radius R and outside radius R+T.
    """
    if (isinstance(segments_per_bend, bool) or not isinstance(segments_per_bend, int)
            or not 2 <= segments_per_bend <= MAX_SEGMENTS_PER_BEND):
        raise ValueError(f'segments_per_bend must be between 2 and {MAX_SEGMENTS_PER_BEND}')
    unfold(spec)
    if not any(f.bend_angle_deg for f in spec.flanges):
        raise ValueError('folded bracket requires at least one bend')
    mid_r = spec.bend_radius_mm + spec.thickness_mm / 2
    # Include the first free end so the first straight flange is represented.
    centerline = [(0.0, 0.0)]
    heading = 0.0
    p = (0.0, 0.0)
    arc_info = [None]
    for i, flange in enumerate(spec.flanges):
        previous = spec.flanges[i-1] if i else None
        before = ((spec.bend_radius_mm + spec.thickness_mm) * math.tan(math.radians(previous.bend_angle_deg)/2)
                  if previous else 0.0)
        after = ((spec.bend_radius_mm + spec.thickness_mm) * math.tan(math.radians(flange.bend_angle_deg)/2)
                 if flange.bend_angle_deg else 0.0)
        run = flange.length_mm - before - after
        if run <= 0:
            raise ValueError('flange has no straight tangent run')
        d = (math.cos(heading), math.sin(heading))
        p = (p[0] + run*d[0], p[1] + run*d[1])
        centerline.append(p); arc_info.append(None)
        if flange.bend_angle_deg:
            turn = math.radians(flange.bend_angle_deg) * (1 if flange.direction == 'up' else -1)
            side = 1 if turn > 0 else -1
            normal = (-d[1]*side, d[0]*side)
            c = (p[0] + normal[0]*mid_r, p[1] + normal[1]*mid_r)
            a0 = math.atan2(p[1]-c[1], p[0]-c[0])
            # Treat the tangent start as an arc sample to keep both wall
            # offsets exactly radial at the bend entrance.
            arc_info[-1] = (c, a0, side)
            for k in range(1, segments_per_bend+1):
                a = a0 + turn*k/segments_per_bend
                p = (c[0]+mid_r*math.cos(a), c[1]+mid_r*math.sin(a))
                centerline.append(p); arc_info.append((c, a, side))
            heading += turn
    if len(centerline) > 50_000:
        raise ValueError('tessellation exceeds vertex limit')
    # Offset straight samples by their local tangent; arcs are evaluated at exact
    # radii so thickness is preserved along the bend.
    left, right = [], []
    h = spec.thickness_mm / 2
    for i, (x, y) in enumerate(centerline):
        info = arc_info[i]
        if info:
            (cx, cy), a, side = info
            inner = (cx+(mid_r-h)*math.cos(a), cy+(mid_r-h)*math.sin(a))
            outer = (cx+(mid_r+h)*math.cos(a), cy+(mid_r+h)*math.sin(a))
            left.append(inner if side > 0 else outer)
            right.append(outer if side > 0 else inner)
        else:
            a = centerline[max(0, i-1)]; b = centerline[min(len(centerline)-1, i+1)]
            dx, dy = b[0]-a[0], b[1]-a[1]
            norm = math.hypot(dx, dy)
            if not norm: raise ValueError('profile has a zero-length edge')
            nx, ny = -dy/norm, dx/norm
            left.append((x+h*nx, y+h*ny)); right.append((x-h*nx, y-h*ny))
    profile = left + right[::-1]
    n = len(profile)
    # Reject proper non-adjacent crossings before extrusion.
    def crossing(a, b, c, d):
        ab=(b[0]-a[0],b[1]-a[1]); ac=(c[0]-a[0],c[1]-a[1]); ad=(d[0]-a[0],d[1]-a[1])
        cd=(d[0]-c[0],d[1]-c[1]); ca=(a[0]-c[0],a[1]-c[1]); cb=(b[0]-c[0],b[1]-c[1])
        return _cross(ab,ac)*_cross(ab,ad)<0 and _cross(cd,ca)*_cross(cd,cb)<0
    for i in range(n):
        for j in range(i+2,n):
            if (j+1)%n == i: continue
            if crossing(profile[i],profile[(i+1)%n],profile[j],profile[(j+1)%n]):
                raise ValueError('folded profile self-intersects')
    area = sum(_cross(profile[i],profile[(i+1)%n]) for i in range(n))
    if abs(area) <= 1e-14: raise ValueError('folded profile is degenerate')
    if area < 0: profile.reverse()
    width = spec.width_mm / 1000
    positions = [(x/1000,y/1000,z) for z in (0.0,width) for x,y in profile]
    triangles=[]
    for i in range(n):
        j=(i+1)%n
        triangles.extend(((i,j,n+j),(i,n+j,n+i)))
    triangles.extend((0,i+1,i) for i in range(1,n-1))
    triangles.extend((n,n+i,n+i+1) for i in range(1,n-1))
    mesh=Mesh('folded-bracket',np.asarray(positions,dtype=np.float64),
              np.asarray(triangles,dtype=np.uint32),name='Folded bracket')
    material={'name':'Sheet metal','pbrMetallicRoughness':{'baseColorFactor':[0.72,0.74,0.78,1.0],
                                                           'metallicFactor':0.7,'roughnessFactor':0.35}}
    return Geometry([mesh],materials=[material])


def export_folded_bracket(spec, destination, *, segments_per_bend=8):
    """Export a folded bracket GLB through the existing rig_gltf contract."""
    from rig_gltf import export_geometry
    return export_geometry(folded_bracket(spec, segments_per_bend), destination,
                           provenance={'operation':'folded-sheet-metal-bracket','units':'meters'})
