"""Apply admitted Camera3D transition intent to supplied scene-linear RGBA frames.

This bounded CPU pixel operation does not schedule shots, render, convert color
spaces, or encode images.
"""
from fractions import Fraction

from camera3d_contracts import validate
from rig_errors import require

MAX_PIXELS = 1_000_000


def _exact(value, name):
    require(type(value) is int or isinstance(value, Fraction),
            'CAMERA3D_TRANSITION_POSITION', name + ' must be an exact integer or Fraction.')
    return Fraction(value)


def apply_transition(outgoing, incoming, transition, position, *, start_frame,
                     duration_frames, input_encoding='scene-linear-srgb',
                     output_encoding='scene-linear-srgb', alpha='straight',
                     output_alpha='straight'):
    """Return one frame at an exact position in a validated transition.

    Non-cut transitions occupy ``[start_frame, start_frame + duration_frames)``.
    Alpha associations are explicit. No color conversion is performed.
    """
    import numpy as np

    transition = validate(transition, 'transition')
    require(input_encoding == output_encoding == 'scene-linear-srgb',
            'CAMERA3D_TRANSITION_COLOR', 'Only declared scene-linear-sRGB input and output are supported.')
    require(alpha in ('straight', 'premultiplied') and output_alpha in ('straight', 'premultiplied'),
            'CAMERA3D_TRANSITION_ALPHA', 'Explicit straight or premultiplied alpha is required.')
    require(isinstance(outgoing, np.ndarray) and isinstance(incoming, np.ndarray)
            and outgoing.dtype.type in (np.float32, np.float64) and incoming.dtype == outgoing.dtype
            and outgoing.ndim == 3 and outgoing.shape == incoming.shape and outgoing.shape[2] == 4,
            'CAMERA3D_TRANSITION_PIXELS', 'Expected matching float32 or float64 HxWx4 RGBA arrays.')
    height, width, _ = outgoing.shape
    require(height > 0 and width > 0 and height * width <= MAX_PIXELS,
            'CAMERA3D_TRANSITION_LIMIT', 'Image dimensions exceed the nonempty pixel budget.')
    require(bool(np.isfinite(outgoing).all()) and bool(np.isfinite(incoming).all()),
            'CAMERA3D_TRANSITION_PIXELS', 'RGBA samples must be finite.')
    require(bool(((outgoing[..., 3] >= 0) & (outgoing[..., 3] <= 1)).all())
            and bool(((incoming[..., 3] >= 0) & (incoming[..., 3] <= 1)).all()),
            'CAMERA3D_TRANSITION_PIXELS', 'Alpha samples must be in [0, 1].')
    start, position = _exact(start_frame, 'start_frame'), _exact(position, 'position')
    duration = _exact(duration_frames, 'duration_frames')
    kind = transition['type']
    require(duration >= 0 and duration == transition['duration_frames'],
            'CAMERA3D_TRANSITION_INTERVAL', 'Duration must match the transition document and be nonnegative.')
    if kind == 'cut':
        require(duration == 0, 'CAMERA3D_TRANSITION_INTERVAL', 'Cuts have zero duration.')
        source = incoming if position >= start else outgoing
        result = _associate(source, alpha, output_alpha, np).astype(outgoing.dtype, copy=False)
        require(bool(np.isfinite(result).all()), 'CAMERA3D_TRANSITION_PIXELS',
                'Transition result is not finite at the input precision.')
        return result
    require(duration > 0 and start <= position < start + duration,
            'CAMERA3D_TRANSITION_POSITION', 'Position lies outside the positive half-open transition interval.')
    t = float((position - start) / duration)

    def curve(value):
        return value * value * (3.0 - 2.0 * value) if transition['curve'] == 'smoothstep' else value

    progress = curve(t)

    a = _premult(outgoing.astype(np.float64, copy=False), alpha)
    b = _premult(incoming.astype(np.float64, copy=False), alpha)
    aa, ba = outgoing[..., 3:4].astype(np.float64), incoming[..., 3:4].astype(np.float64)
    if kind == 'dissolve':
        premul, out_alpha_value = a * (1 - progress) + b * progress, aa * (1 - progress) + ba * progress
    elif kind == 'fade':
        color = np.asarray(transition['color_rgba'], dtype=np.float64)
        cp, ca = color[:3] * color[3], color[3]
        if t <= .5:
            q = curve(2 * t)
            premul, out_alpha_value = a * (1 - q) + cp * q, aa * (1 - q) + ca * q
        else:
            q = curve(2 * t - 1)
            premul, out_alpha_value = cp * (1 - q) + b * q, ca * (1 - q) + ba * q
    else:
        yy, xx = np.mgrid[0:height, 0:width]
        d = transition['direction']
        coordinate = ((xx + .5) / width if d == 'left' else (width - xx - .5) / width
                      if d == 'right' else (yy + .5) / height if d == 'up'
                      else (height - yy - .5) / height)
        mask = (coordinate < progress)[..., None]
        premul = np.where(mask, b, a)
        out_alpha_value = np.where(mask, ba, aa)
    straight_rgb = np.divide(premul, out_alpha_value, out=np.zeros_like(premul), where=out_alpha_value != 0)
    rgba = np.concatenate((straight_rgb, out_alpha_value), axis=2)
    result = _associate(rgba, 'straight', output_alpha, np)
    result = result.astype(outgoing.dtype, copy=False)
    require(bool(np.isfinite(result).all()), 'CAMERA3D_TRANSITION_PIXELS',
            'Transition result is not finite at the input precision.')
    return result


def _premult(rgba, association):
    if association == 'straight':
        return rgba[..., :3] * rgba[..., 3:4]
    return rgba[..., :3] * (rgba[..., 3:4] != 0)


def _associate(rgba, input_alpha, output_alpha, np):
    source = rgba.astype(np.float64, copy=False)
    premul = _premult(source, input_alpha)
    if output_alpha == 'premultiplied':
        rgb = premul
    else:
        rgb = np.divide(premul, source[..., 3:4], out=np.zeros_like(premul),
                        where=source[..., 3:4] != 0)
    return np.concatenate((rgb, source[..., 3:4]), axis=2).astype(rgba.dtype, copy=True)
