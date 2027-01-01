"""Shot-level exposure metering for straight scene-linear RGBA frames.

Metering uses Rec.709/sRGB linear luminance and alpha as pixel coverage. Pixels
with zero coverage do not contribute, and partial coverage weights the mean.
Black frames request the configured maximum brightening; frames with no covered
pixels reuse the last request (or zero before the first usable sample). No
renderer, view transform, tone mapping, or display encoding is applied here.
"""
from __future__ import annotations

import math

import numpy as np

from cinematics3d_exposure import MAX_PIXELS
from rig_errors import require

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def measure_luminance(pixels):
    """Return alpha-weighted mean scene-linear luminance, or ``None`` if empty.

    The input is a bounded H x W x 4 float32/float64 NumPy array in straight
    RGBA form. Negative channel values are allowed but contribute zero after
    luminance is calculated; fully transparent RGB is ignored.
    """
    require(isinstance(pixels, np.ndarray) and not np.ma.isMaskedArray(pixels),
            'AUTOEXPOSURE_PIXELS', 'Expected an unmasked NumPy array.')
    pixels = np.asarray(pixels)
    require(pixels.ndim == 3 and pixels.shape[2] == 4
            and pixels.dtype in (np.dtype('float32'), np.dtype('float64')),
            'AUTOEXPOSURE_PIXELS', 'Expected an H x W x 4 float32 or float64 array.')
    height, width, _ = pixels.shape
    require(height > 0 and width > 0 and height * width <= MAX_PIXELS,
            'AUTOEXPOSURE_LIMIT', 'Image must contain between 1 and 1,000,000 pixels.')
    frame = np.asarray(pixels, dtype=np.float64)
    require(bool(np.isfinite(frame).all()), 'AUTOEXPOSURE_PIXELS', 'Pixels must be finite.')
    alpha = frame[..., 3]
    require(bool(((alpha >= 0) & (alpha <= 1)).all()),
            'AUTOEXPOSURE_ALPHA', 'Alpha must be in [0, 1].')
    coverage = float(alpha.sum(dtype=np.float64))
    if coverage == 0.0:
        return None
    luminance = np.maximum(np.einsum('...c,c->...', frame[..., :3], _LUMA), 0.0)
    measured = float(np.sum(luminance * alpha, dtype=np.float64) / coverage)
    require(math.isfinite(measured), 'AUTOEXPOSURE_NONFINITE', 'Measured luminance is not finite.')
    return measured


class AutoExposure:
    """Deterministic stop meter with elapsed-time exponential smoothing.

    ``response_seconds`` is the time constant: after that elapsed time, 1/e of
    the difference to a new requested value remains. ``sample`` accepts strictly
    increasing finite seconds except that ``cut=True`` explicitly starts a new
    shot clock and resets smoothing. An authored ``keyed_stops`` value bypasses
    metering correction on that sample and is returned exactly once.
    """

    def __init__(self, *, target_luminance, response_seconds, min_stops=-8.0, max_stops=8.0):
        for value, name in ((target_luminance, 'target_luminance'),
                            (response_seconds, 'response_seconds'),
                            (min_stops, 'min_stops'), (max_stops, 'max_stops')):
            require(isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value), 'AUTOEXPOSURE_CONFIG', f'{name} must be finite.')
        require(target_luminance > 0, 'AUTOEXPOSURE_CONFIG', 'Target luminance must be positive.')
        require(response_seconds > 0, 'AUTOEXPOSURE_CONFIG', 'Response time must be positive.')
        require(min_stops <= max_stops, 'AUTOEXPOSURE_CONFIG', 'Stop bounds must be ordered.')
        require(-24 <= min_stops <= 24 and -24 <= max_stops <= 24,
                'AUTOEXPOSURE_CONFIG', 'Stop bounds must fit the cinematic exposure effect.')
        self.target_luminance = float(target_luminance)
        self.response_seconds = float(response_seconds)
        self.min_stops = float(min_stops)
        self.max_stops = float(max_stops)
        self._time = None
        self._applied = None
        self._requested = None

    def sample(self, time, pixels, *, cut=False, keyed_stops=None):
        """Measure a frame and return its luminance and requested/applied stops."""
        require(isinstance(time, (int, float)) and not isinstance(time, bool)
                and math.isfinite(time), 'AUTOEXPOSURE_TIME', 'Sample time must be finite seconds.')
        time = float(time)
        require(type(cut) is bool, 'AUTOEXPOSURE_TIME', 'Cut must be a boolean.')
        if not cut and self._time is not None:
            require(time > self._time, 'AUTOEXPOSURE_TIME', 'Sample times must increase unless resetting at a cut.')
        if keyed_stops is not None:
            require(isinstance(keyed_stops, (int, float)) and not isinstance(keyed_stops, bool)
                    and math.isfinite(keyed_stops) and self.min_stops <= keyed_stops <= self.max_stops,
                    'AUTOEXPOSURE_KEY', 'Authored exposure key must be finite and within stop bounds.')

        measured = measure_luminance(pixels)
        if keyed_stops is not None:
            requested = applied = float(keyed_stops)
        else:
            if measured is None:
                requested = self._requested if self._requested is not None else 0.0
            elif measured == 0.0:
                requested = self.max_stops
            else:
                requested = min(self.max_stops, max(self.min_stops,
                                 math.log2(self.target_luminance) - math.log2(measured)))
            if cut or self._applied is None:
                applied = requested
            else:
                elapsed = time - self._time
                amount = -math.expm1(-elapsed / self.response_seconds)
                applied = self._applied + (requested - self._applied) * amount
        self._time = time
        self._requested = requested
        self._applied = applied
        return {'measured_luminance': measured, 'requested_stops': requested,
                'applied_stops': applied, 'keyed': keyed_stops is not None}
