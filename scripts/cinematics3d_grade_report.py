"""In-memory before/after diagnostics for scene-linear cinematic grades.

The report never converts to a display space or clamps floating point RGB.
Its display-range counters describe values a display might clip; they do not
mean the source or graded float values have been discarded.

Example: compare the enabled grade with its bypassed version while keeping
the same effect document and source pixels::

    effect = default_effect('color-grade', 'look')
    effect['operation']['parameters']['gain'] = 1.5
    enabled_report = report_grade(pixels, effect)
    effect['enabled'] = False
    bypassed_report = report_grade(pixels, effect)
    # enabled_report['difference'] and bypassed_report['difference'] show both.
"""
from __future__ import annotations


def _coverage_weights(value, shape, np, label):
    """Copy and validate a coverage or neutral-patch weight plane."""
    from rig_errors import require

    weights = np.asarray(value)
    require(weights.shape == shape and weights.dtype.kind in 'fiu' and weights.dtype.kind != 'c',
            'GRADE_REPORT_COVERAGE', label + ' must be a numeric H x W array.')
    weights = np.array(weights, dtype=np.float64, copy=True)
    require(bool(np.isfinite(weights).all()) and bool(((weights >= 0) & (weights <= 1)).all()),
            'GRADE_REPORT_COVERAGE', label + ' values must be finite and in [0, 1].')
    return weights


def _diagnostics(pixels, weights, edges, np):
    rgb = pixels[..., :3]
    luminance = rgb[..., 0] * .2126 + rgb[..., 1] * .7152 + rgb[..., 2] * .0722
    histogram, _ = np.histogram(luminance, bins=edges, weights=weights)
    return {
        'histogram': histogram.astype(np.float64).tolist(),
        'visible_coverage': float(weights.sum(dtype=np.float64)),
        'luminance_underflow': float(weights[luminance < edges[0]].sum(dtype=np.float64)),
        'luminance_overflow': float(weights[luminance > edges[-1]].sum(dtype=np.float64)),
        'channel_excursions': {
            'below_zero': [float(weights[rgb[..., channel] < 0].sum(dtype=np.float64)) for channel in range(3)],
            'above_one': [float(weights[rgb[..., channel] > 1].sum(dtype=np.float64)) for channel in range(3)],
        },
    }


def report_grade(before, effect, *, coverage=None, neutral_mask=None, bins=32):
    """Return weighted diagnostics and a signed RGB difference for one grade.

    ``before`` is straight-alpha scene-linear sRGB RGBA. By default alpha is
    the visible coverage weight. An optional H x W coverage plane multiplies
    alpha, and an optional H x W neutral mask/weight further selects the patch.
    Negative and HDR samples remain in the pixel arrays and difference; the
    bounded histogram records luminance outside its explicit [0, 1] edges in
    separate counters. Transparent pixels contribute no diagnostic weight,
    though ``apply_grade`` still grades their hidden RGB as specified by its
    contract. Partial coverage contributes proportionally.
    """
    import numpy as np

    from cinematics3d_grade import apply_grade
    from rig_errors import require

    # apply_grade owns the canonical image/effect validation and returns an
    # independent float64 image without mutating either input.
    after_pixels = apply_grade(before, effect)
    before_pixels = np.array(before, dtype=np.float64, copy=True)
    alpha = before_pixels[..., 3]
    weights = np.array(alpha, dtype=np.float64, copy=True)
    shape = before_pixels.shape[:2]
    if coverage is not None:
        weights *= _coverage_weights(coverage, shape, np, 'Coverage')

    neutral_weights = np.array(weights, copy=True)
    if neutral_mask is not None:
        neutral_weights *= _coverage_weights(neutral_mask, shape, np, 'Neutral mask')
    else:
        # A neutral patch has near-equal scene-linear RGB channels. Keep this
        # selection explicit and deterministic; callers can pass a mask when
        # they have chart metadata or need a different tolerance.
        spread = before_pixels[..., :3].max(axis=2) - before_pixels[..., :3].min(axis=2)
        neutral_weights *= (spread <= .01)

    require(isinstance(bins, int) and not isinstance(bins, bool) and 1 <= bins <= 4096,
            'GRADE_REPORT_BINS', 'Histogram bins must be an integer from 1 to 4096.')
    edges = np.linspace(0.0, 1.0, bins + 1, dtype=np.float64)
    before_report = _diagnostics(before_pixels, weights, edges, np)
    after_report = _diagnostics(after_pixels, weights, edges, np)
    neutral_total = float(neutral_weights.sum(dtype=np.float64))
    if neutral_total:
        drift = np.sum((after_pixels[..., :3] - before_pixels[..., :3]) * neutral_weights[..., None], axis=(0, 1)) / neutral_total
        neutral_drift = drift.astype(np.float64).tolist()
    else:
        neutral_drift = None

    return {
        'bin_edges': edges.tolist(),
        'before': before_report,
        'after': after_report,
        'before_pixels': before_pixels[..., :3],
        'after_pixels': after_pixels[..., :3],
        'difference': after_pixels[..., :3] - before_pixels[..., :3],
        'neutral_patch_drift': neutral_drift,
        'semantics': [
            'RGB values remain scene-linear floating point values, including negatives and highlights.',
            'Display-range counters indicate potential clipping during display; they do not indicate loss of float values.',
            'Alpha-zero pixels remain in the returned images but have zero diagnostic weight.',
            'Partial coverage weights histogram counts, excursions, and neutral drift proportionally.',
            'Neutral drift uses near-equal RGB patches (channel spread at most 0.01) unless a neutral mask is supplied.',
        ],
    }
