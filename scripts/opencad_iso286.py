"""ISO 286 H7 hole and g6/h6/k6/p6 shaft fits, with deviations in µm.

The deviation rows below are tabulated values for ISO 286-2, 2010, for the
standard nominal diameter steps from 1 through 500 mm. Ranges use the ISO
convention (lower, upper]: a boundary belongs to the row ending there; 500 mm
is included in the final row. Input values are compared before any rounding.
This is a dimensional limit calculation, not a manufacturing certification.
"""

import math
import numbers


# (upper diameter, IT7, IT6, g upper, k upper, p lower), all deviations µm.
# The first interval starts at 1 mm; each subsequent interval is (previous, upper].
_ROWS = (
    (3, 10, 6, -2, 1, 4),
    (6, 12, 8, -4, 1, 5),
    (10, 15, 9, -5, 1, 6),
    (18, 18, 11, -6, 1, 8),
    (30, 21, 13, -7, 2, 9),
    (50, 25, 16, -9, 2, 11),
    (80, 30, 19, -10, 2, 13),
    (120, 35, 22, -12, 3, 15),
    (180, 40, 25, -14, 3, 17),
    (250, 46, 29, -15, 4, 20),
    (315, 52, 32, -17, 4, 23),
    (400, 57, 36, -18, 4, 25),
    (500, 63, 40, -20, 5, 27),
)


def _finite_number(value):
    return (isinstance(value, numbers.Real) and not isinstance(value, bool)
            and math.isfinite(value))


def calculate_fit(nominal_mm, designation):
    """Return ISO 286 limits and clearance for ``H7/<shaft grade>``.

    ``nominal_mm`` must be in [1, 500]. Results include deviations and sizes
    in micrometers and millimeters. Clearance is shaft-to-hole: positive means
    clearance; negative means interference. A zero minimum is classified as
    transition because line contact remains possible.
    """
    if not _finite_number(nominal_mm) or not 1 <= nominal_mm <= 500:
        raise ValueError('nominal diameter must be finite and between 1 and 500 mm')
    if not isinstance(designation, str) or designation not in ('H7/g6', 'H7/h6', 'H7/k6', 'H7/p6'):
        raise ValueError('unsupported fit designation')

    lower = 1
    for upper, it7, it6, g_upper, k_upper, p_lower in _ROWS:
        if (lower == 1 or nominal_mm > lower) and nominal_mm <= upper:
            break
        lower = upper
    hole_lower_um, hole_upper_um = 0, it7
    shaft_lower_um = {
        'g6': g_upper - it6,
        'h6': -it6,
        'k6': k_upper - it6,
        'p6': p_lower,
    }[designation[3:]]
    shaft_upper_um = shaft_lower_um + it6
    hole_min_mm = nominal_mm + hole_lower_um / 1000
    hole_max_mm = nominal_mm + hole_upper_um / 1000
    shaft_min_mm = nominal_mm + shaft_lower_um / 1000
    shaft_max_mm = nominal_mm + shaft_upper_um / 1000
    min_clearance_um = hole_lower_um - shaft_upper_um
    max_clearance_um = hole_upper_um - shaft_lower_um
    if min_clearance_um > 0:
        classification = 'clearance'
    elif max_clearance_um < 0:
        classification = 'interference'
    else:
        classification = 'transition'
    return {
        'designation': designation,
        'nominal_mm': nominal_mm,
        'interval_mm': [lower, upper],
        'interval_convention': '(lower, upper], except first interval includes 1 mm',
        'table_basis': 'ISO 286-2:2010 tabulated limits, deviations in µm',
        'hole': {'lower_deviation_um': hole_lower_um, 'upper_deviation_um': hole_upper_um,
                 'lower_limit_mm': hole_min_mm, 'upper_limit_mm': hole_max_mm},
        'shaft': {'lower_deviation_um': shaft_lower_um, 'upper_deviation_um': shaft_upper_um,
                  'lower_limit_mm': shaft_min_mm, 'upper_limit_mm': shaft_max_mm},
        'minimum_clearance_um': min_clearance_um,
        'maximum_clearance_um': max_clearance_um,
        'classification': classification,
    }
