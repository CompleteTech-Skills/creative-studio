"""Planar two-stage external gear layout; lengths are metres, angles radians."""
import math

from opencad_gears import spur_pair


def two_stage_gear_layout(module_m, teeth, input_angles_rad, *, plane_spacing_m,
                          pressure_angle_deg=20.0, backlash_m=0.0, samples=12):
    """Return four native profiles, 3D centres and rotations for each input angle.

    Gears are ordered input, intermediate wheel, intermediate driver, output.
    Both meshes lie along +X in XY planes separated along Z. The intermediate
    gears are rigidly aligned: their rotations are identical. Profiles are
    local XY polygons; rotate about their origins before translating to centres.
    Pressure angle follows the gear owner's degree-based parameter convention.
    This sampled layout does not certify interference or manufacture.
    """
    if (not isinstance(plane_spacing_m, (int, float)) or isinstance(plane_spacing_m, bool)
            or not math.isfinite(plane_spacing_m) or plane_spacing_m <= 0):
        raise ValueError('plane spacing must be positive and finite')
    z1, z2, z3, z4 = teeth
    pair1 = spur_pair(module_m, z1, z2, pressure_angle_deg,
                      backlash_m=backlash_m, samples=samples)
    pair2 = spur_pair(module_m, z3, z4, pressure_angle_deg,
                      backlash_m=backlash_m, samples=samples)
    distance1 = pair1['center_distance_m']
    distance2 = pair2['center_distance_m']
    output_x = distance1 + distance2
    if not math.isfinite(output_x):
        raise ValueError('impossible output centre')
    rotations = []
    for angle in input_angles_rad:
        if (not isinstance(angle, (int, float)) or isinstance(angle, bool)
                or not math.isfinite(angle)):
            raise ValueError('input angles must be finite numbers')
        intermediate = pair1['phase_rad'] + pair1['ratio'] * angle
        output = pair2['phase_rad'] + pair2['ratio'] * intermediate
        if not math.isfinite(intermediate) or not math.isfinite(output):
            raise ValueError('rotation is not finite')
        rotations.append((angle, intermediate, intermediate, output))
    return {
        'profiles': pair1['profiles'] + pair2['profiles'],
        'centers_m': ((0.0, 0.0, 0.0), (distance1, 0.0, 0.0),
                      (distance1, 0.0, plane_spacing_m), (output_x, 0.0, plane_spacing_m)),
        'output_ratio': pair1['ratio'] * pair2['ratio'],
        'rotations_rad': rotations,
    }
