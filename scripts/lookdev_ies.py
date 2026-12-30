"""Bounded LM-63 Type C text parsing and piecewise-linear photometry.

Vertical angles are measured from nadir. Missing vertical hemispheres contribute
zero. Horizontal symmetry is inferred from the grid endpoints. Flux is integrated
analytically for the same interpolation used by sample_candela.
"""
from bisect import bisect_right
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
import sys

MAX_TEXT = 4_000_000
MAX_ANGLES = 4096
MAX_SAMPLES = 500_000
MAX_VALUE = 1e100


def _bracket(grid, value, *, shift=0):
    """Return the nearer and farther indices, near distance and interval width."""
    if not shift and value < 0:
        shift = 360
    if shift:
        # Compare on the query's origin to retain small signed offsets.
        right = min(len(grid) - 1, bisect_right(grid, value, key=lambda angle: angle - shift))
        left_distance = math.fsum((shift, value, -grid[right - 1]))
        right_distance = (grid[right] - shift) - value
    else:
        right = min(len(grid) - 1, bisect_right(grid, value))
        left_distance = value - grid[right - 1]
        right_distance = grid[right] - value
    width = grid[right] - grid[right - 1]
    if left_distance <= right_distance:
        return right - 1, right, left_distance, width
    return right, right - 1, right_distance, width


def _interpolate(near, far, distance, width):
    # Compute the smaller weight directly. If it would be subnormal,
    # scale the intensity first to preserve its contribution.
    weight = distance / width
    if distance and weight < sys.float_info.min:
        return near + (far / width) * distance
    return near * (1 - weight) + far * weight


@dataclass(frozen=True)
class Photometry:
    version: str
    vertical_angles: tuple
    horizontal_angles: tuple
    candela: tuple
    lamp_count: int
    lumens_per_lamp: float

    def sample_candela(self, theta_deg, phi_deg):
        """Return interpolated candela at vertical theta and periodic azimuth phi."""
        # Integer azimuths are finite even beyond the range of a float.
        if not 0 <= theta_deg <= 180 or (not isinstance(phi_deg, int) and not math.isfinite(phi_deg)):
            raise ValueError('angles must be finite and theta must be in 0..180')
        vertical = self.vertical_angles
        if not vertical[0] <= theta_deg <= vertical[-1]:
            return 0.0
        v_near, v_far, distance, width = _bracket(vertical, theta_deg)
        # Preserve tiny vertical contributions until the horizontal blend is
        # complete. The sample bound leaves ample headroom for this scale.
        scale = 2.0**128
        def row_value(row):
            return _interpolate(row[v_near] * scale, row[v_far] * scale, distance, width)
        horizontal = self.horizontal_angles
        if len(horizontal) == 1:
            return row_value(self.candela[0]) / scale
        shift = 0
        if horizontal[-1] in (90, 180):
            # Keep integer offsets exact until the whole turns are removed.
            period = 2 * int(horizontal[-1])
            phi = abs(phi_deg) % period
            phi = min(phi, period - phi)
        else:
            # Keep the sign during reduction. Below -180 the addition is exact.
            phi = phi_deg % (-360 if phi_deg < 0 else 360)
            if phi < -180:
                phi += 360
            if horizontal[-1] == 270:
                # On the 180-degree origin, reflecting across 90/270 is
                # negation of the unmeasured half's signed azimuth.
                shift = 180
                if phi < -90:
                    phi += 180
                elif phi <= 90:
                    phi = -phi
                elif phi <= 270:
                    phi -= 180
                else:
                    phi = 360 - phi
        h_near, h_far, offset, span = _bracket(horizontal, phi, shift=shift)
        return _interpolate(row_value(self.candela[h_near]), row_value(self.candela[h_far]),
                            offset, span) / scale

    def luminous_flux(self):
        """Integrate the interpolated distribution over the sphere, in lumens."""
        vertical = self.vertical_angles
        # Scale by an exact power of two so even a subnormal final flux
        # retains full precision during integration. MAX_VALUE leaves
        # ample headroom for the scaled sums and angular widths.
        scale = 2.0**128
        integrated = []
        for row in self.candela:
            parts = []
            for a, b, va, vb in zip(vertical, vertical[1:], row, row[1:]):
                va, vb = va * scale, vb * scale
                half = math.radians(b - a) / 2
                if a + (b - a) / 2 > 90:
                    pole_distance = math.radians(180 - b) + half
                    sin_mid, cos_mid = math.sin(pole_distance), -math.cos(pole_distance)
                else:
                    mid = math.radians(a) + half
                    sin_mid, cos_mid = math.sin(mid), math.cos(mid)
                slope_term = (vb - va) * cos_mid
                if half < 0.001:
                    # Keep intensity in the product when half squared underflows.
                    series = 1 / 3 - half**2 / 30 + half**4 / 840
                    slope_term = slope_term * half * half * series
                else:
                    slope_term *= (math.sin(half) - half * math.cos(half)) / half
                parts.append((va + vb) * sin_mid * math.sin(half) + slope_term)
            integrated.append(math.fsum(parts))
        if len(integrated) == 1:
            return integrated[0] * (2 * math.pi / scale)
        h = self.horizontal_angles
        factor = {90: 4, 180: 2, 270: 2, 360: 1}[h[-1]]
        total = math.fsum((b - a) * (x + y)
                          for a, b, x, y in zip(h, h[1:], integrated, integrated[1:]))
        return total * (factor * math.pi / 360 / scale)


def parse_ies(text):
    """Parse a bounded LM-63-1995/2002 string with TILT=NONE and Type C.

    The multiplier and nonzero candela samples before and after scaling
    must be normal floats to preserve relative precision.
    """
    if not isinstance(text, str) or len(text) > MAX_TEXT:
        raise ValueError('IES text is missing or exceeds the size limit')
    lines = text.splitlines()
    if not lines or lines[0].strip() not in ('IESNA:LM-63-1995', 'IESNA:LM-63-2002'):
        raise ValueError('unsupported LM-63 version')
    tilt = next ( (i for i, line in enumerate(lines[1:], 1) if line.strip().upper().startswith('TILT=')), None)
    if tilt is None or lines[tilt].strip().upper() != 'TILT=NONE':
        raise ValueError('only TILT=NONE is supported')
    tokens = ' '.join(lines[tilt + 1:]).replace(',', ' ').split()
    try:
        values = []
        for token in tokens:
            value = float(token)
            if value == 0 and not Decimal(token).is_zero():
                raise ValueError('numeric field underflow')
            values.append(value)
    except (ValueError, InvalidOperation) as exc:
        raise ValueError('invalid numeric field') from exc
    if len(values) < 13 or any(not math.isfinite(v) or abs(v) > MAX_VALUE for v in values):
        raise ValueError('invalid or missing numeric fields')
    def integer(index):
        try:
            value = Decimal(tokens[index])
        except InvalidOperation as exc:
            raise ValueError('invalid integer field') from exc
        if value != value.to_integral_value():
            raise ValueError('integer field required')
        return int(values[index])
    lamps, lumens, multiplier = integer(0), values[1], values[2]
    nv, nh = integer(3), integer(4)
    photometric, units = integer(5), integer(6)
    if not (1 <= lamps <= MAX_ANGLES and (lumens == -1 or lumens >= 0) and multiplier >= sys.float_info.min
            and 2 <= nv <= MAX_ANGLES and 1 <= nh <= MAX_ANGLES and nv * nh <= MAX_SAMPLES
            and photometric == 1 and units in (1, 2)):
        raise ValueError('invalid counts or unsupported photometry')
    # Signed dimensions encode luminous opening shapes in both versions.
    # Geometry is not needed for the photometric calculations.
    if any(v < 0 for v in values[10:13]):
        raise ValueError('invalid ballast or power fields')
    if len(values) != 13 + nv + nh + nv * nh:
        raise ValueError('declared counts do not match numeric data')
    horizontal_start = 13 + nv
    start = horizontal_start + nh
    vertical = tuple(values[13:horizontal_start])
    horizontal = tuple(values[horizontal_start:start])
    if (vertical[0] not in (0, 90) or vertical[-1] not in (90, 180)
            or any(a >= b or math.radians(b - a) / 2 == 0
                   for a, b in zip(vertical, vertical[1:]))):
        raise ValueError('unsupported or nonmonotonic vertical angles')
    if horizontal[-1] == 270:
        # Check the authored endpoints before float rounding.
        endpoints_valid = (horizontal[0] == 90
                           and Decimal(tokens[horizontal_start]) == 90
                           and Decimal(tokens[start - 1]) == 270)
    else:
        endpoints_valid = horizontal[0] == 0 and (nh == 1 or horizontal[-1] in (90, 180, 360))
    if not endpoints_valid or any(a >= b for a, b in zip(horizontal, horizontal[1:])):
        raise ValueError('unsupported or nonmonotonic horizontal angles')
    if horizontal[-1] == 360:
        # A common positive multiplier preserves equality. Float rounding
        # can hide a discontinuity, so compare the original decimal values.
        try:
            if any(Decimal(a) != Decimal(b)
                   for a, b in zip(tokens[start:start + nv], tokens[-nv:])):
                raise ValueError('full distribution must be continuous at 360 degrees')
        except InvalidOperation as exc:
            raise ValueError('invalid seam sample') from exc
    raw = values[start:]
    def scale(value):
        scaled = value * multiplier
        if value != 0 and (value < sys.float_info.min or not sys.float_info.min <= scaled <= MAX_VALUE):
            raise ValueError('invalid candela sample')
        return scaled
    rows = tuple(tuple(scale(v) for v in raw[i:i + nv]) for i in range(0, len(raw), nv))
    return Photometry(lines[0].strip(), vertical, horizontal, rows, lamps, lumens)
