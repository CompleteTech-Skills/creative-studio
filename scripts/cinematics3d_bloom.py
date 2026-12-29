"""Offline scene-linear RGBA bloom and glow for Cinematics3D effect documents.

A normalized separable box kernel has uniform weights over [-r, r] on each
axis, with zero outside the frame (no wrap or edge renormalization). Bloom
uses a fixed 4-pixel radius; glow uses ceil(radius_pixels), including radius 0.
The bright pass uses the largest straight RGB channel and extracts only the
portion above threshold, preserving its hue. Glow has unit strength.

Light is weighted by source coverage, blurred in premultiplied space, then
added through destination coverage. Alpha is unchanged: transparent pixels
cannot receive a visible halo, and callers needing halos outside coverage must
provide a suitable compositing surface. Both alpha representations are
supported, including hidden RGB in straight input. No display transform occurs.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from cinematics3d_contracts import validate_document

MAX_PIXELS = 2_000_000
MAX_PADDED_SAMPLES = 8_000_000
BLOOM_RADIUS = 4


def _box_axis(values, radius, axis):
    if radius == 0:
        return values
    padding = [(0, 0)] * 3
    padding[axis] = (radius, radius)
    padded = np.pad(values, padding, mode='constant')
    # Each window spans at most two kernel-sized blocks. Sum its two pieces
    # inward from the block boundaries, without subtracting distant prefixes.
    kernel = 2 * radius + 1
    moved = np.moveaxis(padded, axis, 0)
    length = moved.shape[0]
    extra = (-length) % kernel
    blocks = np.pad(moved, ((0, extra), (0, 0), (0, 0))).reshape(
        -1, kernel, *moved.shape[1:])
    # Leave headroom for rounding even when every sample is at the limit.
    # A power of two keeps the scaling exact for normal values.
    scale = 1 << kernel.bit_length()
    bound = np.finfo(np.float64).max / scale
    rescale = values.max() > bound or values.min() < -bound
    if rescale:
        blocks /= scale
    prefix = np.cumsum(blocks, axis=1).reshape(-1, *moved.shape[1:])
    suffix = np.cumsum(blocks[:, ::-1], axis=1)[:, ::-1].reshape(-1, *moved.shape[1:])
    starts = np.arange(values.shape[axis])
    ends = starts + kernel - 1
    sums = prefix[ends]
    split = starts % kernel != 0
    sums[split] += suffix[starts[split]]
    sums /= kernel
    if rescale:
        # Roundoff cannot legitimately take an average beyond the input range.
        np.clip(sums, -bound, bound, out=sums)
        sums *= scale
    return np.moveaxis(sums, 0, axis)


def _rolling_sum(length, radius, sample):
    """Sum windows requested in nondecreasing order, skipping unused gaps."""
    start = stop = total = 0

    def at(center):
        nonlocal start, stop, total
        left = max(0, center - radius)
        right = min(length, center + radius + 1)
        if left >= stop:
            start = stop = left
            total = 0
        while start < left:
            total -= sample(start)
            start += 1
        while stop < right:
            total += sample(stop)
            stop += 1
        return total

    return at


def _rounded_ratio(numerator, denominator):
    # A bound can overflow even if the exact result is finite.
    try:
        return float(numerator / denominator)
    except OverflowError:
        return -math.inf if numerator < 0 else math.inf


def _signed_box(values, peak, coverage, threshold, premultiplied, radius,
                target, strength):
    # A horizontal subtotal can lose a small term that survives cancellation
    # only in the vertical pass. Keep both rolling sums in fixed-point units
    # with guard bits below the smallest float64 subnormal.
    if values.shape[1] > values.shape[0]:
        return _signed_box(values.T, peak.T, coverage.T, threshold, premultiplied,
                           radius, target.T, strength).T

    unit_denominator = 1 << (1074 + 64)
    t_num, t_den = float(threshold).as_integer_ratio()
    s_num, s_den = float(strength).as_integer_ratio()

    def unit_ratio(y, x):
        value = values[y, x]
        if not value or not peak[y, x]:
            return 0, 1
        # In covered units the bright pass is covered source minus
        # value * threshold * coverage / peak for either alpha mode.
        # Combine those terms as integers so even a sub-ulp correction
        # survives cancellation against a different pixel.
        a_num, a_den = float(coverage[y, x]).as_integer_ratio()
        weight_num = a_den if premultiplied else a_num
        weight_den = a_den
        if t_num:
            p_num, p_den = float(peak[y, x]).as_integer_ratio()
            weight_num = weight_num * t_den * p_num - t_num * a_num * p_den
            if weight_num <= 0:
                return 0, 1
            weight_den *= t_den * p_num
        numerator, denominator = float(value).as_integer_ratio()
        scaled = numerator << (unit_denominator.bit_length() - denominator.bit_length())
        return scaled * weight_num, weight_den

    height, width = values.shape
    result = np.empty_like(values)
    divisor = (2 * radius + 1)**2 * unit_denominator
    columns = [0] * width
    errors = [0] * width

    def update_columns(y, sign):
        for x in range(width):
            # Floor even negative samples. Each nonzero remainder adds
            # strictly less than one unit to the lower bound.
            lower, remainder = divmod(*unit_ratio(y, x))
            columns[x] += sign * lower
            if remainder:
                errors[x] += sign

    # Only ambiguous windows need fractions. Roll these sums too, so a
    # run of midpoint ties never requires rescanning each entire window.
    exact_columns = [
        _rolling_sum(height, radius, lambda y, col=x: Fraction(*unit_ratio(y, col)))
        for x in range(width)
    ]

    for row in range(-radius, height):
        if row + radius < height:
            update_columns(row + radius, 1)
        if row < 0:
            continue
        if row > radius:
            update_columns(row - radius - 1, -1)
        exact_total = _rolling_sum(width, radius, lambda col: exact_columns[col](row))
        total = sum(columns[:radius])
        error = sum(errors[:radius])
        for x in range(width):
            if x + radius < width:
                total += columns[x + radius]
                error += errors[x + radius]
            if x > radius:
                total -= columns[x - radius - 1]
                error -= errors[x - radius - 1]
            d_num, d_den = float(target[row, x]).as_integer_ratio()
            if premultiplied:
                a_num, a_den = float(coverage[row, x]).as_integer_ratio()
            else:
                a_num, a_den = (1, 1) if coverage[row, x] > 0 else (0, 1)
            base = d_num * divisor * s_den * a_den
            gain = s_num * a_num * d_den
            denominator = d_den * divisor * s_den * a_den
            lower = base + total * gain
            # Gain is nonnegative. If both bounds round alike, every
            # possible remainder yields that same float64 result.
            rounded = _rounded_ratio(lower, denominator)
            if error and gain:
                upper = lower + error * gain
                if lower < 0 < upper or rounded != _rounded_ratio(upper, denominator):
                    rounded = _rounded_ratio(base + exact_total(x) * gain, denominator)
            if not math.isfinite(rounded):
                raise ValueError('Frame values exceed numeric range')
            result[row, x] = rounded
    return result


def _blur(rgb, coverage, threshold, premultiplied, radius, strength):
    # Compare in covered units so small alpha cannot overflow straight RGB.
    with np.errstate(under='ignore'):
        cutoff = threshold * coverage if premultiplied else threshold
    peak = np.maximum(np.max(rgb, axis=2, keepdims=True), 0)
    excess = peak - cutoff
    exact = rgb.min(axis=(0, 1)) < 0
    if premultiplied and threshold not in (0, 1):
        # When the excess is no larger than the cutoff, subtraction can
        # amplify rounding in threshold * coverage. Use the integer product
        # over this whole range, including a rounded tie. Full coverage is exact.
        near = (coverage < 1) & (peak > 0) & (excess >= 0) & (excess <= cutoff)
        if near.any():
            exact |= np.any((rgb != 0) & near, axis=(0, 1))

    fraction = np.maximum(excess, 0)
    np.divide(fraction, peak, out=fraction, where=peak > 0)
    with np.errstate(under='ignore'):
        light = rgb * fraction
        if not premultiplied:
            light *= coverage

    # A weak channel can round to zero even when the peak is normal. Check
    # the original contributors as well as their covered light, allowing for
    # both box divisions and the temporary HDR scaling in _box_axis.
    kernel = 2 * radius + 1
    scale = 1 << kernel.bit_length()
    tiny = np.finfo(np.float64).tiny
    floor = tiny * kernel**2 * scale
    # Amplification multiplies coverage first. Subnormal coverage can
    # distort this gain even when the final contribution is normal.
    if premultiplied and strength > 1 and np.any((coverage > 0) & (coverage < tiny)):
        floor = math.inf
    exact |= np.any((rgb > 0) & (excess > 0) & (light < floor), axis=(0, 1))

    for channel in range(3):
        plane = light[..., channel:channel + 1]
        if exact[channel]:
            plane[:] = 0
        elif radius:
            plane[:] = _box_axis(_box_axis(plane, radius, 1), radius, 0)
    return light, peak[..., 0], exact


def apply_effect(frame, effect, *, alpha):
    """Return a new float64 frame after one validated bloom or glow effect.

    Input must be a finite H x W x 4 floating NumPy array, with alpha in [0,1].
    All samples must be exactly representable in float64, even on bypass.
    Pixel and padded sample limits are checked before any filter allocation.
    """
    validate_document(effect)
    if effect['kind'] != 'cinematics3d-effect' or effect['operation']['type'] not in ('bloom', 'glow'):
        raise ValueError('Expected a bloom or glow effect document')
    if alpha not in ('straight', 'premultiplied'):
        raise ValueError('Expected straight or premultiplied alpha')
    if (not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 4
            or not np.issubdtype(frame.dtype, np.floating)):
        raise ValueError('Expected a floating H x W x 4 frame')
    height, width = frame.shape[:2]
    if not height or not width or height * width > MAX_PIXELS:
        raise ValueError('Frame exceeds pixel budget or is empty')
    params = effect['operation']['parameters']
    if not np.isfinite(frame).all() or np.any(frame[..., 3] < 0) or np.any(frame[..., 3] > 1):
        raise ValueError('Frame must be finite with alpha in [0, 1]')
    limit = np.finfo(np.float64).max
    if np.any(frame > limit) or np.any(frame < -limit):
        raise ValueError('Frame values exceed numeric range')
    # Narrowing can erase coverage before it weights an HDR source, or
    # round a bright channel down to the threshold. Compare at input precision.
    with np.errstate(under='ignore'):
        result = frame.astype(np.float64, copy=True)
    if not np.can_cast(frame.dtype, np.float64, casting='safe') and not np.array_equal(frame, result):
        raise ValueError('Frame values must be exactly representable in float64')
    strength = params.get('strength', 1)
    if not effect['enabled'] or strength == 0:
        return result
    radius = BLOOM_RADIUS if effect['operation']['type'] == 'bloom' else math.ceil(params['radius_pixels'])
    kernel = 2 * radius + 1
    rounded_width = ((width + 2 * radius + kernel - 1) // kernel) * kernel
    rounded_height = ((height + 2 * radius + kernel - 1) // kernel) * kernel
    if max(height * rounded_width, width * rounded_height) > MAX_PADDED_SAMPLES:
        raise ValueError('Filter exceeds work budget')
    coverage = result[..., 3:4]
    rgb = np.where(coverage > 0, result[..., :3], 0)
    premultiplied = alpha == 'premultiplied'
    light, peak, exact = _blur(rgb, coverage, params['threshold'], premultiplied,
                               radius, strength)
    destination = coverage if premultiplied else (coverage > 0)
    # Remember positive contributions before either multiplier can erase them.
    contributes = (light > 0) & (destination > 0)
    # Two tiny factors can underflow together even for a bright halo.
    # For amplification, combine with coverage first to avoid overflow.
    with np.errstate(under='ignore'):
        if strength < 1:
            light *= strength
            gain = destination
        else:
            gain = strength * destination
    target = result[..., :3]
    # Bloom gain is at most 10. Leave room for both terms until a signed
    # destination can cancel an otherwise unrepresentable halo.
    scale = 16
    rescale = (gain > 1) & (np.abs(light) > limit / scale)
    light[rescale] /= scale
    target[rescale] /= scale
    with np.errstate(under='ignore'):
        light *= gain
    # Near either range boundary, recompute from the untouched input.
    # Allow for a kernel of additions per axis plus bright-pass and gain
    # arithmetic. Check the halo before adding it, even if it rounded to zero.
    margin = (2 * kernel + 16) * np.finfo(np.float64).eps
    exact |= np.any(contributes & (light <= np.finfo(np.float64).tiny * (1 + margin)),
                    axis=(0, 1))
    with np.errstate(over='ignore'):
        target += light
        target[rescale] *= scale
    maxima = np.max(target, axis=(0, 1))
    exact |= ~np.isfinite(maxima) | (maxima >= limit * (1 - margin))
    for channel in np.flatnonzero(exact):
        target[..., channel] = _signed_box(
            rgb[..., channel], peak, coverage[..., 0], params['threshold'],
            premultiplied, radius, frame[..., channel], strength)
    if not np.isfinite(result).all():
        raise ValueError('Frame values exceed numeric range')
    return result
