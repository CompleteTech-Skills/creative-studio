"""Bounded, planar external involute spur gears, in metres and radians.

The polygon is counterclockwise and implicitly closed. Root connections are
radial extensions and circular chords, not a generated cutter trochoid. This
is a sampled profile, not a certification of manufacture or interference.
"""
import math

MAX_VERTICES = 100_000
MAX_SOLID_TRIANGLES = 2_000_000


def gear_profile(module_m, teeth_z, pressure_angle_deg=20.0, *, backlash_m=0.0, samples=12):
    """Return a counterclockwise list of (x, y) vertices centered at the origin.

    backlash_m reduces this gear's pitch-circle tooth thickness by that
    amount. The involute begins at the larger of base and root radii. Samples
    are placed on each flank on both sides of the pitch circle. Profiles whose
    samples collapse to zero-length edges are rejected.
    """
    def finite_number(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

    if not finite_number(module_m) or module_m <= 0:
        raise ValueError('module must be positive and finite')
    if not isinstance(teeth_z, int) or isinstance(teeth_z, bool) or teeth_z < 3:
        raise ValueError('teeth must be an integer of at least 3')
    if not isinstance(samples, int) or isinstance(samples, bool) or samples < 2:
        raise ValueError('samples must be an integer of at least 2')
    if teeth_z * (4 * samples + 6) > MAX_VERTICES:
        raise ValueError('profile exceeds vertex limit')
    if not finite_number(pressure_angle_deg) or not 0 < pressure_angle_deg < 90:
        raise ValueError('pressure angle must be between 0 and 90 degrees')
    if not finite_number(backlash_m) or backlash_m < 0:
        raise ValueError('backlash must be finite and nonnegative')
    pitch = module_m * teeth_z / 2
    root = pitch - 1.25 * module_m
    tip = pitch + module_m
    base = pitch * math.cos(math.radians(pressure_angle_deg))
    if not all(math.isfinite(r) and r > 0 for r in (pitch, root, tip, base)) or not root < pitch < tip:
        raise ValueError('impossible radii')
    start = max(root, base)
    inv_pitch = math.tan(math.radians(pressure_angle_deg)) - math.radians(pressure_angle_deg)
    half_pitch_tooth = math.pi / (2 * teeth_z) - backlash_m / (2 * pitch)

    def half_angle(radius):
        t = math.sqrt(max(0.0, (radius / base)**2 - 1))
        return half_pitch_tooth + inv_pitch - (t - math.atan(t))

    if not 0 < half_angle(tip) < half_angle(start) < math.pi / teeth_z:
        raise ValueError('tooth thickness or flank geometry is impossible')
    radii = [start + (pitch-start)*i/samples for i in range(samples)]
    radii += [pitch + (tip-pitch)*i/samples for i in range(samples+1)]
    # A root point is omitted when it coincides with the involute start.
    flank = [(r, half_angle(r)) for r in radii]
    tooth = []
    if root < start:
        tooth.append((root, -flank[0][1]))
    tooth.extend((r, -a) for r, a in flank)
    tooth.extend((r, a) for r, a in reversed(flank))
    if root < start:
        tooth.append((root, flank[0][1]))
    result = []
    for i in range(teeth_z):
        center = 2 * math.pi * i / teeth_z
        result.extend((r * math.cos(center+a), r * math.sin(center+a)) for r, a in tooth)
    if any(a == b for a, b in zip(result, result[1:] + result[:1])):
        raise ValueError('profile has unresolved zero-length edges')
    return result


def spur_pair(module_m, teeth_z1, teeth_z2, pressure_angle_deg=20.0, *, backlash_m=0.0, samples=12):
    """Lay out two gears on +X; backlash is total pitch-circle clearance.

    The first tooth is centered on +X. The second gear's initial rotation
    centers a tooth space on -X. Subsequent rotation is ratio * first rotation.
    """
    a = gear_profile(module_m, teeth_z1, pressure_angle_deg, backlash_m=backlash_m/2, samples=samples)
    b = gear_profile(module_m, teeth_z2, pressure_angle_deg, backlash_m=backlash_m/2, samples=samples)
    distance = module_m * (teeth_z1 + teeth_z2) / 2
    if not math.isfinite(distance):
        raise ValueError('impossible center distance')
    return {'profiles': (a, b), 'center_distance_m': distance,
            'ratio': -teeth_z1 / teeth_z2, 'phase_rad': math.pi - math.pi / teeth_z2}


def gear_solid(module_m, teeth_z, face_width_m, bore_diameter_m,
               pressure_angle_deg=20.0, *, helix_angle_deg=0.0,
               backlash_m=0.0, samples=12, max_twist_step_deg=5.0):
    """Return a capped indexed gear mesh with metre-space vertices and triangles.

    The planar profile is sampled at each axial layer. A signed helix angle
    produces a linear rotation of ``face_width * tan(beta) / pitch_radius``.
    The cap spans the annulus between the tooth outline and a matching-sample
    bore ring. ``triangles`` contains outward-wound vertex-index triples.
    """
    def finite_number(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

    if not finite_number(face_width_m) or face_width_m <= 0:
        raise ValueError('face width must be positive and finite')
    if not finite_number(bore_diameter_m) or bore_diameter_m <= 0:
        raise ValueError('bore diameter must be positive and finite')
    if not finite_number(helix_angle_deg) or not -45 < helix_angle_deg < 45:
        raise ValueError('helix angle must be between -45 and 45 degrees')
    if not finite_number(max_twist_step_deg) or not 0 < max_twist_step_deg <= 30:
        raise ValueError('maximum twist step must be between 0 and 30 degrees')
    profile = gear_profile(module_m, teeth_z, pressure_angle_deg,
                           backlash_m=backlash_m, samples=samples)
    pitch = module_m * teeth_z / 2
    root = pitch - 1.25 * module_m
    bore_radius = bore_diameter_m / 2
    if not math.isfinite(bore_radius) or not 0 < bore_radius < root:
        raise ValueError('bore must be smaller than the gear root diameter')

    twist = face_width_m * math.tan(math.radians(helix_angle_deg)) / pitch
    if not math.isfinite(twist):
        raise ValueError('impossible helix twist')
    intervals = max(1, math.ceil(abs(twist) / math.radians(max_twist_step_deg)))
    layers = intervals + 1
    n = len(profile)
    triangle_count = 4 * n * (layers - 1) + 2 * n
    if triangle_count > MAX_SOLID_TRIANGLES:
        raise ValueError('solid exceeds triangle limit')

    angles = []
    for x, y in profile:
        angle = math.atan2(y, x)
        if angles:
            while angle < angles[-1]:
                angle += 2 * math.pi
        angles.append(angle)
    outer_radii = [math.hypot(x, y) for x, y in profile]
    vertices = []
    for layer in range(layers):
        fraction = layer / (layers - 1)
        z = face_width_m * fraction
        rotation = twist * fraction
        for i, angle in enumerate(angles):
            a, r = angle + rotation, outer_radii[i]
            vertices.append((r * math.cos(a), r * math.sin(a), z))
        for i, angle in enumerate(angles):
            # Root connector edges can be radial, giving two identical outer
            # angles. A minute indexed offset keeps the polygonal bore ring
            # simple and avoids zero-area cap triangles at those edges.
            a = angle + rotation + 1e-8 * i / n
            vertices.append((bore_radius * math.cos(a), bore_radius * math.sin(a), z))

    faces = []
    for i in range(n):
        j = (i + 1) % n
        # The outer loop is counterclockwise and the bore loop is also
        # counterclockwise. Reverse the annulus ordering on the lower cap.
        faces.extend(((i, n + j, j), (i, n + i, n + j)))
        top = (layers - 1) * 2 * n
        faces.extend(((top + i, top + j, top + n + j),
                      (top + i, top + n + j, top + n + i)))
    for layer in range(layers - 1):
        low, high = layer * 2 * n, (layer + 1) * 2 * n
        for i in range(n):
            j = (i + 1) % n
            faces.extend(((low + i, low + j, high + j),
                          (low + i, high + j, high + i),
                          (low + n + i, high + n + i, high + n + j),
                          (low + n + i, high + n + j, low + n + j)))
    return {'vertices': tuple(vertices), 'triangles': tuple(faces),
            'pitch_radius_m': pitch, 'face_width_m': face_width_m,
            'bore_diameter_m': bore_diameter_m,
            'helix_angle_deg': helix_angle_deg, 'twist_rad': twist,
            'layers': layers}
