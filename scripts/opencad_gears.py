"""Bounded, planar external involute spur gears, in metres and radians.

The polygon is counterclockwise and implicitly closed. Root connections are
radial extensions and circular chords, not a generated cutter trochoid. This
is a sampled profile, not a certification of manufacture or interference.
"""
import math

MAX_VERTICES = 100_000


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
