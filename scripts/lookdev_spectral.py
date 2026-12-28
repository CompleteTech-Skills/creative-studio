"""Offline ColorChecker calibration using linear XYZ and CIEDE2000.

No spectral integration or illuminant estimation is performed here.
"""
import numpy as np

# Column-vector linear Rec.709/sRGB to D65 XYZ, with Y white = 1.
REC709_TO_XYZ = np.array(((0.4124564, 0.3575761, 0.1804375),
                          (0.2126729, 0.7151522, 0.0721750),
                          (0.0193339, 0.1191920, 0.9503041)))


def xyz_to_lab(xyz, reference_white):
    """Convert XYZ to CIELAB using a white in the same XYZ scale, without clipping."""
    ratio = np.asarray(xyz, dtype=float) / np.asarray(reference_white, dtype=float)
    delta = 6 / 29
    f = np.where(ratio > delta ** 3, np.cbrt(ratio), ratio / (3 * delta ** 2) + 4 / 29)
    return np.stack((116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])), axis=-1)


def ciede2000(lab1, lab2):
    """CIEDE2000 difference for broadcastable CIELAB triples, with kL=kC=kH=1.

    Formula and reference pairs: Sharma, Wu and Dalal, Color Research &
    Application 30 (2005), The CIEDE2000 Color-Difference Formula.
    """
    a, b = np.broadcast_arrays(np.asarray(lab1, dtype=float), np.asarray(lab2, dtype=float))
    l1, a1, b1 = np.moveaxis(a, -1, 0)
    l2, a2, b2 = np.moveaxis(b, -1, 0)
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    cbar = (c1 + c2) / 2
    g = 0.5 * (1 - np.sqrt(cbar**7 / (cbar**7 + 25**7)))
    ap1, ap2 = (1 + g) * a1, (1 + g) * a2
    cp1, cp2 = np.hypot(ap1, b1), np.hypot(ap2, b2)
    h1 = np.mod(np.degrees(np.arctan2(b1, ap1)), 360)
    h2 = np.mod(np.degrees(np.arctan2(b2, ap2)), 360)
    h1, h2 = np.where(cp1 == 0, 0, h1), np.where(cp2 == 0, 0, h2)
    dl, dc = l2 - l1, cp2 - cp1
    dh = h2 - h1
    dh = np.where(cp1 * cp2 == 0, 0, np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh)))
    d_h = 2 * np.sqrt(cp1 * cp2) * np.sin(np.radians(dh / 2))
    lbar, cpbar = (l1 + l2) / 2, (cp1 + cp2) / 2
    hsum = h1 + h2
    hbar = np.where(cp1 * cp2 == 0, hsum,
                    np.where(np.abs(h1 - h2) <= 180, hsum / 2,
                             np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2)))
    t = (1 - 0.17 * np.cos(np.radians(hbar - 30)) + 0.24 * np.cos(np.radians(2 * hbar))
         + 0.32 * np.cos(np.radians(3 * hbar + 6)) - 0.20 * np.cos(np.radians(4 * hbar - 63)))
    sl = 1 + 0.015 * (lbar - 50)**2 / np.sqrt(20 + (lbar - 50)**2)
    sc, sh = 1 + 0.045 * cpbar, 1 + 0.015 * cpbar * t
    rt = (-2 * np.sqrt(cpbar**7 / (cpbar**7 + 25**7))
          * np.sin(np.radians(60 * np.exp(-((hbar - 275) / 25)**2))))
    x, y, z = dl / sl, dc / sc, d_h / sh
    return np.sqrt(np.maximum(0, x*x + y*y + z*z + rt*y*z))


def calibrate_colorchecker(measured_24_rgb, reference_24_xyz, *, reference_white,
                           baseline_matrix=REC709_TO_XYZ):
    """Fit a white-balanced RGB-to-XYZ matrix and report per-patch Delta E 00.

    Inputs are 24 corresponding rows, in standard chart order: the last six
    are neutral patches. XYZ and the explicit positive reference white must use
    the same normalization (for example Y white = 1 or 100). RGB is linear;
    the default baseline assumes linear Rec.709 under D65 and XYZ Y white = 1.
    Supply a matching RGB-to-XYZ baseline matrix for other spaces or scales.

    Neutral RGB channel means determine diagonal gains that equalize the mean
    neutral response. All 24 gain-adjusted patches then have equal weight in an
    unconstrained XYZ least-squares fit; neutral patches are not forced to a
    white point. Gains are folded into the returned matrix: for row arrays use
    ``xyz = rgb @ matrix.T``. This minimizes squared XYZ error, not Delta E;
    the latter is evaluated under the supplied white without chromatic adaptation.
    Returns a dict containing matrix, before_errors and after_errors (24 each).
    Rank-deficient measurements, nonfinite inputs and unusable neutral means
    raise ValueError. Negative fitted XYZ is converted to Lab without clipping.
    """
    def array(value, shape, name):
        try:
            out = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{name} must be a finite numeric array') from exc
        if out.shape != shape or not np.isfinite(out).all():
            raise ValueError(f'{name} must be finite with shape {shape}')
        return out

    rgb = array(measured_24_rgb, (24, 3), 'measured RGB')
    xyz = array(reference_24_xyz, (24, 3), 'reference XYZ')
    white = array(reference_white, (3,), 'reference white')
    baseline = array(baseline_matrix, (3, 3), 'baseline matrix')
    if np.any(white <= 0):
        raise ValueError('reference white must be positive')
    neutral = rgb[18:].mean(axis=0)
    if np.any(neutral <= 0):
        raise ValueError('neutral channel means must be positive')
    gains = neutral.mean() / neutral
    balanced = rgb * gains
    coefficients, _, rank, _ = np.linalg.lstsq(balanced, xyz, rcond=None)
    if rank != 3:
        raise ValueError('measured RGB must have rank 3')
    matrix = (gains[:, None] * coefficients).T
    reference_lab = xyz_to_lab(xyz, white)
    before = ciede2000(xyz_to_lab(rgb @ baseline.T, white), reference_lab)
    after = ciede2000(xyz_to_lab(rgb @ matrix.T, white), reference_lab)
    return {'matrix': matrix, 'before_errors': before, 'after_errors': after}
