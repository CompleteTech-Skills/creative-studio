"""Compare two rendered PNGs under an explicit, device-aware admission policy.

`exact-hash` admits only identical file bytes. `bounded-perceptual` admits small
floating-point differences, and only between a CPU render and a GPU render from
the same Blender version. Nothing here renders, detects a device or proves that
the declared provenance is true; an admitted pair is not visual approval.
"""
from __future__ import annotations

import hashlib
import io
import re
import struct
import zlib

from render3d_contracts import MAX_FILE_BYTES, Render3DError, open_regular, require

DEVICE_BACKENDS = ('cpu', 'cuda', 'optix', 'metal')
POLICIES = ('exact-hash', 'bounded-perceptual')
MAX_RMSE_RGBA = 0.005
MIN_GLOBAL_SSIM = 0.995
MIN_SILHOUETTE_IOU = 0.99
MAX_PIXELS = 7680 * 4320
# A digit is required so that a placeholder such as 'unknown' never matches itself.
_VERSION = re.compile(r'(?=[^0-9]*[0-9])[A-Za-z0-9][A-Za-z0-9 ._+-]{0,127}')
_LUMA = (0.2126, 0.7152, 0.0722)


def provenance(device_backend, blender_version, driver_version=None):
    """Return validated device tags; GPU renders must name their driver."""
    text = lambda value: isinstance(value, str) and _VERSION.fullmatch(value) is not None
    require(device_backend in DEVICE_BACKENDS, 'unsupported-device',
            'Device backend must be one of: ' + ', '.join(DEVICE_BACKENDS) + '.')
    require(text(blender_version), 'invalid-input', 'Record the Blender version as plain text with its number.')
    if device_backend == 'cpu':
        require(driver_version is None, 'invalid-input', 'CPU renders have no GPU driver version.')
    else:
        require(text(driver_version), 'invalid-input', 'GPU renders must record their driver version number.')
    return dict(device_backend=device_backend, driver_version=driver_version,
                blender_version=blender_version)


def _tags(value):
    require(isinstance(value, dict) and set(value) == {'device_backend', 'driver_version', 'blender_version'},
            'invalid-input', 'Provenance needs exactly device_backend, driver_version and blender_version.')
    return provenance(**value)


def allows_bounded(first, second):
    """Only CPU-vs-GPU pairs from one Blender version may differ in bytes."""
    first, second = _tags(first), _tags(second)
    return (first['blender_version'] == second['blender_version']
            and (first['device_backend'] == 'cpu') != (second['device_backend'] == 'cpu'))


def _read(path):
    try:
        with open_regular(path, MAX_FILE_BYTES) as stream:
            payload = stream.read(MAX_FILE_BYTES + 1)
    except OSError as exc:
        raise Render3DError('missing-asset', 'Could not read the rendered PNG.', path=path) from exc
    require(len(payload) <= MAX_FILE_BYTES, 'invalid-input', 'File exceeds bounded size.', path=path)
    require(payload[:8] == b'\x89PNG\r\n\x1a\n' and payload[12:16] == b'IHDR' and len(payload) > 33,
            'corrupt-output', 'Expected a PNG file.', path=path)
    return payload


def _rgba(payload, path):
    """Decode 8-bit samples; Pillow would silently truncate 16-bit PNGs."""
    import numpy as np
    from PIL import Image
    width, height, depth = struct.unpack('>IIB', payload[16:25])
    require(depth == 8, 'unsupported-feature', 'Perceptual comparison supports 8-bit PNG only.', path=path)
    require(0 < width * height <= MAX_PIXELS, 'invalid-input', 'Image exceeds the pixel limit.', path=path)
    try:
        with Image.open(io.BytesIO(payload), formats=('PNG',)) as image:
            return np.asarray(image.convert('RGBA'))
    except (OSError, SyntaxError, ValueError, zlib.error) as exc:
        raise Render3DError('corrupt-output', 'Could not decode the rendered PNG.', path=path) from exc


def image_metrics(baseline, candidate):
    """Measure two equal-size uint8 RGBA arrays on a 0-1 scale.

    Color is weighted by alpha first, so invisible color under transparent
    pixels does not count. SSIM uses one window covering the whole luma image.
    """
    import numpy as np
    for image in (baseline, candidate):
        require(isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.ndim == 3
                and image.shape[2] == 4 and image.size, 'invalid-input', 'Expected 8-bit RGBA pixels.')
    require(baseline.shape == candidate.shape, 'invalid-input', 'Images must have the same resolution.')
    alphas = [image[..., 3] / 255.0 for image in (baseline, candidate)]
    lumas = [np.zeros(baseline.shape[:2]) for _ in alphas]
    changed = np.zeros(baseline.shape[:2], bool)
    squared = largest = 0.0
    for channel in range(4):
        if channel == 3:
            first, second = alphas
        else:
            first, second = (image[..., channel] / 255.0 * alpha
                             for image, alpha in zip((baseline, candidate), alphas))
            lumas[0] += _LUMA[channel] * first
            lumas[1] += _LUMA[channel] * second
        difference = np.abs(first - second)
        changed |= difference > 0
        squared += float(np.square(difference).sum())
        largest = max(largest, float(difference.max()))
    first, second = lumas
    mean_a, mean_b = float(first.mean()), float(second.mean())
    covariance = float(((first - mean_a) * (second - mean_b)).mean())
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mean_a * mean_b + c1) * (2 * covariance + c2)
            / ((mean_a**2 + mean_b**2 + c1) * (float(first.var()) + float(second.var()) + c2)))
    masks = [alpha >= 0.5 for alpha in alphas]
    shared = int(np.count_nonzero(masks[0] & masks[1]))
    union = int(np.count_nonzero(masks[0] | masks[1]))
    return dict(rmse_rgba=(squared / baseline.size)**0.5, max_abs=largest,
                changed_pixel_fraction=float(changed.mean()), global_ssim=ssim,
                silhouette_iou=shared / union if union else 1.0,
                # False means the alpha channel outlines nothing, so the IoU of 1 is not evidence.
                silhouette_visible=0 < union and shared < changed.size)


def compare_renders(baseline, candidate, *, baseline_provenance, candidate_provenance, policy):
    """Judge a candidate PNG file against a baseline PNG file.

    The caller names the policy. Asking for `bounded-perceptual` on a pair that
    is not CPU-vs-GPU raises instead of quietly weakening an exact-hash check.
    """
    tags = [_tags(baseline_provenance), _tags(candidate_provenance)]
    require(policy in POLICIES, 'invalid-input', 'Policy must be one of: ' + ', '.join(POLICIES) + '.')
    require(policy == 'exact-hash' or allows_bounded(*tags), 'invalid-input',
            'bounded-perceptual needs one CPU and one GPU render from the same Blender version.',
            remediation='Use exact-hash for this pair.')
    payloads = [_read(path) for path in (baseline, candidate)]
    digests = [hashlib.sha256(payload).hexdigest() for payload in payloads]
    metrics = None
    if policy == 'exact-hash':
        failures = [] if digests[0] == digests[1] else ['sha256']
    else:
        metrics = image_metrics(*(_rgba(payload, path) for payload, path in zip(payloads, (baseline, candidate))))
        failures = [name for name, passed in (
            ('rmse_rgba', metrics['rmse_rgba'] <= MAX_RMSE_RGBA),
            ('global_ssim', metrics['global_ssim'] >= MIN_GLOBAL_SSIM),
            ('silhouette_iou', metrics['silhouette_iou'] >= MIN_SILHOUETTE_IOU)) if not passed]
    return dict(policy=policy, admitted=not failures, failures=failures, metrics=metrics,
                baseline=dict(sha256=digests[0], provenance=tags[0]),
                candidate=dict(sha256=digests[1], provenance=tags[1]))
