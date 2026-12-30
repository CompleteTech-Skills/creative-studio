"""Cantilever snap-fit geometry and an elastic beam strain estimate.

Coordinates are meters, with the fixed root at x=0, beam thickness along Y,
width along Z, and the insertion ramp approaching the free end in +X.
"""
import math
from decimal import Decimal, localcontext

import numpy as np

from rig_models import Mesh
from model3d_topology import topology_report


def _number(name, value, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    try:
        value = float(value)
    except OverflowError:
        raise ValueError(f'{name} must be a finite number') from None
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f'{name} must be finite and {"nonnegative" if allow_zero else "positive"}')
    return value


def _compliance_integral(taper):
    # Integral of (1-u)^2 / (1-taper*u), from zero to one.
    # The series avoids cancellation of the closed form near zero taper.
    if taper < 0.1:
        return sum(2 * taper**n / ((n+1)*(n+2)*(n+3)) for n in range(16))
    return (-taper + 1.5*taper*taper - (1-taper)**2 * math.log1p(-taper)) / taper**3


def _exceeds_yield_precise(length, root_width, tip_width, thickness, deflection, yield_strain):
    # Recompute close comparisons from the decimal representations of the inputs,
    # without magnifying floating-point rounding in the beam formula.
    with localcontext() as context:
        context.prec = 60
        length, root, tip, thickness, deflection, limit = (
            Decimal(str(value)) for value in
            (length, root_width, tip_width, thickness, deflection, yield_strain)
        )
        taper = 1 - tip / root
        if tip == root:
            return 3 * deflection * thickness > 2 * limit * length**2
        if taper < Decimal('0.1'):
            integral = Decimal(0)
            power = Decimal(1)
            for n in range(100):
                term = 2 * power / ((n + 1) * (n + 2) * (n + 3))
                updated = integral + term
                if updated == integral:
                    break
                integral = updated
                power *= taper
        else:
            integral = (-taper + Decimal('1.5') * taper**2
                        - (1 - taper)**2 * (1 - taper).ln()) / taper**3
        return deflection * thickness > limit * 2 * length**2 * integral


def cantilever_snap_fit(*, length, root_width, tip_width, thickness,
                        barb_height, chamfer_length, deflection, yield_strain):
    """Return (indexed Mesh, diagnostics) or raise ValueError before returning.

    Width tapers linearly from root to tip; thickness is constant. The barb
    rises at x=length-chamfer_length, making a square retention shoulder,
    then slopes down to the tip as the insertion chamfer.

    Strain is the maximum surface bending strain from Euler-Bernoulli linear
    elasticity for a clamped, straight, rectangular beam with a transverse tip
    load, constant elastic modulus, small deflection, and no shear deformation.
    The root carries the maximum strain for this width taper. If k is
    1-tip_width/root_width and J=integral_0^1 (1-u)^2/(1-k*u) du,
    the imposed tip deflection d gives strain d*thickness/(2*length^2*J).
    The load and modulus cancel. The caller supplies the peak deflection,
    including any insertion clearance, and an appropriate material yield
    strain; equality passes. The barb, stress concentrations, anisotropy,
    creep, fatigue, nonlinear deflection and manufacturing effects are not
    modeled. This estimate is not a physical measurement or design approval.
    """
    length = _number('length', length)
    root_width = _number('root_width', root_width)
    tip_width = _number('tip_width', tip_width)
    thickness = _number('thickness', thickness)
    barb_height = _number('barb_height', barb_height)
    chamfer_length = _number('chamfer_length', chamfer_length)
    deflection = _number('deflection', deflection, allow_zero=True)
    yield_strain = _number('yield_strain', yield_strain)
    dimensions = (length, root_width, tip_width, thickness, barb_height, chamfer_length)
    if any(not 1e-9 <= value <= 1e3 for value in dimensions):
        raise ValueError('dimensions must be between 1e-9 and 1000 meters')
    if tip_width > root_width or tip_width / root_width < 1e-6:
        raise ValueError('tip_width must be between one millionth and all of root_width')
    if not 0 < chamfer_length < length:
        raise ValueError('chamfer_length must be less than length')
    taper = 1 - tip_width / root_width
    strain = (deflection / length) * (thickness / length) / (2 * _compliance_integral(taper))
    exceeds = strain > yield_strain
    if math.isfinite(strain) and math.isclose(strain, yield_strain, rel_tol=1e-12):
        exceeds = _exceeds_yield_precise(length, root_width, tip_width, thickness,
                                        deflection, yield_strain)
    if not math.isfinite(strain) or exceeds:
        raise ValueError(f'bending strain {strain:g} exceeds yield strain {yield_strain:g}')

    shoulder = length - chamfer_length
    middle_width = root_width + (tip_width-root_width) * (shoulder/length)
    # Each side follows the same counterclockwise outline in the XY plane.
    outline = [(0, 0, root_width), (shoulder, 0, middle_width),
               (length, 0, tip_width), (length, thickness, tip_width),
               (shoulder, thickness+barb_height, middle_width),
               (shoulder, thickness, middle_width), (0, thickness, root_width)]
    vertices = [(x, y, sign*w/2) for sign in (-1, 1) for x, y, w in outline]
    caps = [(0, 1, 5), (0, 5, 6), (1, 2, 3), (1, 3, 5), (5, 3, 4)]
    faces = [(c, b, a) for a, b, c in caps] + [(a+7, b+7, c+7) for a, b, c in caps]
    for i in range(7):
        j = (i+1) % 7
        faces.extend([(i, j, j+7), (i, j+7, i+7)])
    mesh = Mesh('cantilever-snap-fit', np.array(vertices, dtype=float),
                np.array(faces, dtype=np.int64), name='Cantilever snap-fit')
    report = topology_report(mesh)
    if any(report[key] for key in ('boundary_edges', 'inconsistent_edges',
                                    'degenerate_faces', 'nonmanifold_edges')):
        raise ValueError('dimensions produce a degenerate mesh')
    return mesh, {'strain': strain, 'yield_strain': yield_strain, 'within_yield': True}


def pcb_standoff_boss(*, height, wall, through_bore, insert_counterbore,
                      shoulder_depth, rib_count=0, rib_width=None, segments=48):
    """Build a watertight PCB boss in meters with its axis along +Y.

    ``through_bore`` and ``insert_counterbore`` are diameters. ``wall`` is
    radial wall thickness; ``rib_width`` is each gusset's tangential width at
    the boss outside wall. Ribs are evenly spaced and taper into the wall.
    The counterbore opens at the top and leaves a shoulder at
    ``height-shoulder_depth``.
    """
    height = _number('height', height)
    wall = _number('wall', wall)
    through_bore = _number('through_bore', through_bore)
    insert_counterbore = _number('insert_counterbore', insert_counterbore)
    shoulder_depth = _number('shoulder_depth', shoulder_depth)
    if isinstance(rib_count, bool) or not isinstance(rib_count, int) or rib_count < 0:
        raise ValueError('rib_count must be a nonnegative integer')
    if isinstance(segments, bool) or not isinstance(segments, int) or not 12 <= segments <= 256:
        raise ValueError('segments must be an integer between 12 and 256')
    if rib_count and rib_count > segments // 4:
        raise ValueError('rib_count exceeds tessellation limit')
    if rib_width is None:
        rib_width = wall * 0.5 if rib_count else 0.0
    else:
        rib_width = _number('rib_width', rib_width)
    dims = (height, wall, through_bore, insert_counterbore, shoulder_depth)
    if any(value < 1e-9 or value > 1e3 for value in dims):
        raise ValueError('dimensions must be between 1e-9 and 1000 meters')
    bore_radius = through_bore / 2
    cb_radius = insert_counterbore / 2
    outer_radius = bore_radius + wall
    if cb_radius <= bore_radius or cb_radius >= outer_radius:
        raise ValueError('insert_counterbore must fit inside the boss wall and exceed the through bore')
    if shoulder_depth >= height:
        raise ValueError('shoulder_depth must be less than height')
    if rib_count:
        rib_width = _number('rib_width', rib_width)
        if rib_width >= 2 * math.pi * outer_radius / rib_count:
            raise ValueError('rib spacing collides at the boss wall')
        if rib_width < 4 * math.pi * outer_radius / segments:
            raise ValueError('rib_width is below the angular tessellation resolution')
        if segments * (rib_count + 1) > 8192:
            raise ValueError('rib tessellation exceeds limit')

    # A radial profile is sampled at a bounded angular resolution. Ribs are
    # part of the outside contour, so their joins have no internal faces.
    count = segments
    angles = [2 * math.pi * i / count for i in range(count)]
    outer_rings = []
    for y in (0.0, height * 0.5, height):
        radii = []
        for angle in angles:
            extension = 0.0
            if rib_count and y < height * 0.5:
                half = rib_width / (2 * outer_radius)
                for k in range(rib_count):
                    center = 2 * math.pi * k / rib_count
                    delta = abs((angle - center + math.pi) % (2 * math.pi) - math.pi)
                    extension = max(extension, wall * max(0.0, 1.0 - delta / half))
                extension *= max(0.0, 1.0 - 2 * y / height)
            radii.append(outer_radius + extension)
        outer_rings.append((y, radii))

    positions = []
    def ring(y, radii):
        start = len(positions)
        positions.extend((r * math.cos(a), y, r * math.sin(a))
                         for r, a in zip(radii, angles))
        return start
    outer = [ring(y, radii) for y, radii in outer_rings]
    shoulder_y = height - shoulder_depth
    cb_floor = ring(shoulder_y, [cb_radius] * count)
    cb_lip = ring(height, [cb_radius] * count)
    bore_exit = ring(0.0, [bore_radius] * count)
    bore_shoulder = ring(shoulder_y, [bore_radius] * count)
    faces = []
    def bridge(a, b, reverse=False):
        for i in range(count):
            j = (i + 1) % count
            if reverse:
                faces.extend(((a+i, a+j, b+j), (a+i, b+j, b+i)))
            else:
                faces.extend(((a+i, b+j, a+j), (a+i, b+i, b+j)))
    for lower, upper in zip(outer, outer[1:]):
        bridge(lower, upper)
    bridge(cb_floor, cb_lip, True)
    bridge(bore_exit, bore_shoulder, True)
    for i in range(count):
        j = (i + 1) % count
        # Top annulus, counterbore floor, and bottom annulus.
        faces.extend(((outer[2]+i, cb_lip+j, outer[2]+j),
                      (outer[2]+i, cb_lip+i, cb_lip+j)))
        faces.extend(((cb_floor+i, bore_shoulder+j, cb_floor+j),
                      (cb_floor+i, bore_shoulder+i, bore_shoulder+j)))
        faces.extend(((outer[0]+i, outer[0]+j, bore_exit+j),
                      (outer[0]+i, bore_exit+j, bore_exit+i)))
    mesh = Mesh('pcb-standoff-boss', np.asarray(positions, dtype=float),
                np.asarray(faces, dtype=np.int64), name='PCB standoff boss')
    report = topology_report(mesh)
    if any(report[key] for key in ('boundary_edges', 'inconsistent_edges',
                                    'degenerate_faces', 'nonmanifold_edges')):
        raise ValueError('dimensions produce a degenerate mesh')
    return mesh, {'through_bore_radius': bore_radius, 'counterbore_radius': cb_radius,
                  'shoulder_height': height - shoulder_depth}
