"""Offline comparison policy for caller-supplied Render3D RGBA samples.

This module compares numeric pixel arrays only. It does not render scenes or
establish that a synthetic comparison represents a real device render.
"""
from __future__ import annotations

import re

import numpy as np


DEVICE_BACKENDS = frozenset(('cpu', 'cuda', 'optix', 'metal'))
RMSE_MAX = 0.005
SSIM_MIN = 0.995
SILHOUETTE_IOU_MIN = 0.99
ALPHA_MASK_THRESHOLD = 0.5
PIXEL_CHANGE_EPSILON = 0.0


def _provenance(value, label):
    if not isinstance(value, dict):
        raise ValueError(f'{label} provenance must be a mapping')
    backend = value.get('device_backend')
    driver = value.get('driver_version')
    blender = value.get('blender_version')
    if not isinstance(backend, str) or backend not in DEVICE_BACKENDS:
        raise ValueError(f'{label} device_backend is unsupported')
    if not isinstance(driver, str) or not driver.strip():
        raise ValueError(f'{label} driver_version is required')
    if not isinstance(blender, str) or not blender.strip():
        raise ValueError(f'{label} blender_version is required')
    return backend, driver.strip(), blender.strip()


def _pixels(value, label):
    try:
        pixels = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'{label} pixels must be numeric RGBA data') from None
    if pixels.ndim != 3 or pixels.shape[2] != 4 or not pixels.shape[0] or not pixels.shape[1]:
        raise ValueError(f'{label} image dimensions must be nonempty H x W x 4 RGBA')
    if not np.isfinite(pixels).all():
        raise ValueError(f'{label} pixels must be finite')
    if np.any(pixels < 0.0) or np.any(pixels > 1.0):
        raise ValueError(f'{label} pixel values must be in range [0, 1]')
    return pixels


def _ssim(left, right):
    """Global SSIM over all RGBA samples, with unit data range constants."""
    x, y = left.reshape(-1), right.reshape(-1)
    mean_x, mean_y = float(x.mean()), float(y.mean())
    dx, dy = x - mean_x, y - mean_y
    # Population moments make the result defined for a one-pixel image too.
    var_x, var_y = float(np.mean(dx * dx)), float(np.mean(dy * dy))
    covariance = float(np.mean(dx * dy))
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    denom = (mean_x * mean_x + mean_y * mean_y + c1) * (var_x + var_y + c2)
    return float(((2 * mean_x * mean_y + c1) * (2 * covariance + c2)) / denom)


def _hash(value, label):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-fA-F]{64}', value):
        raise ValueError(f'{label} SHA-256 image hash is required')
    return value.lower()


def compare_images(reference_rgba, candidate_rgba, reference_provenance,
                   candidate_provenance, reference_sha256=None, candidate_sha256=None):
    """Compare two normalized RGBA images and apply the device admission policy.

    Silhouettes include pixels whose alpha is strictly greater than 0.5;
    two empty silhouettes have IoU 1.0, while an empty/nonempty pair has IoU
    0.0. Changed pixels have any RGBA channel differing by more than zero.
    SHA-256 values are caller-supplied assertions and are not authenticated or
    derived from the arrays here. Same-device pairs require identical hashes.
    Perceptual admission is restricted to CPU versus a supported GPU running
    the same Blender version.
    """
    ref = _pixels(reference_rgba, 'reference')
    cand = _pixels(candidate_rgba, 'candidate')
    if ref.shape != cand.shape:
        raise ValueError('image dimensions and shape must match')
    rp = _provenance(reference_provenance, 'reference')
    cp = _provenance(candidate_provenance, 'candidate')

    if reference_sha256 is not None and candidate_sha256 is not None:
        first_hash = _hash(reference_sha256, 'reference')
        second_hash = _hash(candidate_sha256, 'candidate')
        if first_hash == second_hash and not np.array_equal(ref, cand):
            raise ValueError('matching caller-supplied image hashes cannot describe different RGBA arrays')

    delta = np.abs(ref - cand)
    changed = np.any(delta > PIXEL_CHANGE_EPSILON, axis=2)
    rmse = float(np.sqrt(np.mean(delta * delta)))
    maximum = float(np.max(delta))
    changed_fraction = float(np.mean(changed))
    ref_mask = ref[..., 3] > ALPHA_MASK_THRESHOLD
    cand_mask = cand[..., 3] > ALPHA_MASK_THRESHOLD
    union = int(np.count_nonzero(ref_mask | cand_mask))
    intersection = int(np.count_nonzero(ref_mask & cand_mask))
    silhouette_iou = 1.0 if union == 0 else intersection / union
    metrics = dict(rmse_rgba=rmse, max_abs=maximum,
                   changed_pixel_fraction=changed_fraction,
                   silhouette_iou=float(silhouette_iou), global_ssim=_ssim(ref, cand))

    if rp == cp:
        first_hash = _hash(reference_sha256, 'reference')
        second_hash = _hash(candidate_sha256, 'candidate')
        if first_hash != second_hash:
            raise ValueError('same-device exact-hash admission requires matching image hashes')
        return dict(metrics=metrics, admission='exact-hash', admitted=True,
                    reason='matching image hashes for identical device provenance')

    backends = {rp[0], cp[0]}
    if len(backends) != 2 or 'cpu' not in backends or not backends <= DEVICE_BACKENDS:
        raise ValueError('perceptual admission requires CPU versus one supported GPU backend')
    if rp[2] != cp[2]:
        raise ValueError('CPU/GPU comparison requires matching Blender versions')
    admitted = (rmse <= RMSE_MAX and metrics['global_ssim'] >= SSIM_MIN
                and silhouette_iou >= SILHOUETTE_IOU_MIN)
    reason = ('within CPU/GPU perceptual thresholds' if admitted else
              'one or more CPU/GPU perceptual thresholds were exceeded')
    return dict(metrics=metrics, admission='bounded-perceptual', admitted=bool(admitted), reason=reason)
