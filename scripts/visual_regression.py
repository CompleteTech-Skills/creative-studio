"""Offline screenshot comparison using Pillow and NumPy.

Images are decoded as straight (unpremultiplied) 8-bit RGBA; RGB images get
an opaque alpha channel. All four channels, including hidden RGB under alpha
zero, have equal weight. MAE, RMSE and maximum delta are in channel levels
(0..255). A pixel is over the threshold when *any* channel's absolute delta
is strictly greater than the threshold. The percentage is in 0..100.

SSIM is the mean of per-channel local SSIM over all pixels, using a uniform
7x7 window clipped to the image at edges, population moments, dynamic range
255 and constants (0.01*255)^2 and (0.03*255)^2. The positive constants make
flat windows well-defined, including one-pixel images: identical constants
have SSIM 1, while different constants have a lower luminance score.

The optional PNG heatmap uses maximum channel delta per pixel: black means
zero error, increasing red and then green indicate increasing error. It is
independent of the threshold and includes alpha-only differences.
"""

import math
import numbers

import numpy as np
from PIL import Image


def _window_mean(values):
    """Uniform clipped 7x7 mean, computed with a summed-area table."""
    height, width = values.shape[:2]
    integral = np.pad(values, ((1, 0), (1, 0), (0, 0))).cumsum(0).cumsum(1)
    y = np.arange(height)
    x = np.arange(width)
    y0, y1 = np.maximum(y - 3, 0), np.minimum(y + 4, height)
    x0, x1 = np.maximum(x - 3, 0), np.minimum(x + 4, width)
    total = (integral[y1[:, None], x1] - integral[y0[:, None], x1]
             - integral[y1[:, None], x0] + integral[y0[:, None], x0])
    return total / ((y1 - y0)[:, None, None] * (x1 - x0)[None, :, None])


def _ssim(a, b):
    if np.array_equal(a, b):
        return 1.0
    mean_a, mean_b = _window_mean(a), _window_mean(b)
    var_a = np.maximum(_window_mean(a * a) - mean_a * mean_a, 0)
    var_b = np.maximum(_window_mean(b * b) - mean_b * mean_b, 0)
    covariance = _window_mean(a * b) - mean_a * mean_b
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    score = ((2 * mean_a * mean_b + c1) * (2 * covariance + c2)
             / ((mean_a * mean_a + mean_b * mean_b + c1)
                * (var_a + var_b + c2)))
    return float(np.clip(score.mean(), -1, 1))


def compare_images(reference_path, actual_path, *, threshold=0, heatmap_path=None):
    """Compare two equally sized local images and optionally save a PNG heatmap.

    threshold must be a finite real number in the inclusive range 0..255.
    The returned mapping contains mae, rmse, ssim, max_channel_delta and
    percent_pixels_over_threshold. Pillow errors propagate for unreadable files.
    """
    if (isinstance(threshold, bool) or not isinstance(threshold, numbers.Real)
            or not math.isfinite(threshold) or not 0 <= threshold <= 255):
        raise ValueError('threshold must be a finite number from 0 to 255')
    with Image.open(reference_path) as image:
        a = np.asarray(image.convert('RGBA'), dtype=np.float64)
    with Image.open(actual_path) as image:
        b = np.asarray(image.convert('RGBA'), dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError('images must have equal dimensions')
    delta = np.abs(a - b)
    pixel_delta = delta.max(axis=2)
    result = {
        'mae': float(delta.mean()),
        'rmse': float(np.sqrt(np.mean(delta * delta))),
        'ssim': _ssim(a, b),
        'max_channel_delta': int(delta.max()),
        'percent_pixels_over_threshold': float(np.mean(pixel_delta > threshold) * 100),
    }
    if heatmap_path is not None:
        red = pixel_delta.astype(np.uint8)
        green = (pixel_delta * pixel_delta / 255).astype(np.uint8)
        heatmap = np.stack((red, green, np.zeros_like(red)), axis=2)
        Image.fromarray(heatmap).save(heatmap_path, format='PNG')
    return result
