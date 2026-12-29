"""Offline settings for future tactile shader builders.

``normalize_settings(preset, settings)`` returns a fresh JSON-compatible dict.
Base color is linear-sRGB RGBA. Color channels, roughness and named surface
strengths are dimensionless factors, clamped to [0, 1]; finite numbers only.
Procedural scale is a frequency in inverse object-coordinate units and must be
within [0.001, 1000], inclusive: invalid scales are rejected, not clamped.
No Blender nodes are constructed here.
"""
import math


_DEFAULTS = {
    'polymer_clay': {
        'base_color': (0.8, 0.8, 0.8, 1.0), 'roughness': 0.53,
        'scale': 80.0, 'micro_bump': 0.15, 'subsurface': 0.08, 'sheen': 0.1,
    },
    'plush_velvet': {
        'base_color': (0.8, 0.8, 0.8, 1.0), 'roughness': 0.8,
        'scale': 120.0, 'edge_brightening': 0.3, 'sheen': 0.5,
        'woven_normal': 0.15,
    },
    'wooden_toy': {
        'base_color': (0.8, 0.8, 0.8, 1.0), 'roughness': 0.65,
        'scale': 8.0, 'grain': 0.35, 'clearcoat': 0.2, 'edge_wear': 0.1,
    },
}


def _number(value, field):
    if type(value) not in (int, float):
        raise ValueError(f'{field} must be a finite number')
    try:
        value = float(value)
    except OverflowError:
        raise ValueError(f'{field} must be a finite number') from None
    if not math.isfinite(value):
        raise ValueError(f'{field} must be a finite number')
    return value


def _factor(value, field):
    return max(0.0, min(1.0, _number(value, field)))


def normalize_settings(preset, settings=None):
    """Validate settings for one named preset and return independent values."""
    if not isinstance(preset, str) or preset not in _DEFAULTS:
        raise ValueError('unknown stylized preset')
    if settings is None:
        settings = {}
    if not isinstance(settings, dict):
        raise ValueError('settings must be a dict')
    defaults = _DEFAULTS[preset]
    if settings.keys() - defaults.keys():
        raise ValueError('unknown setting')
    result = {}
    for name, default in defaults.items():
        value = settings.get(name, default)
        if name == 'base_color':
            if not isinstance(value, (list, tuple)) or len(value) != 4:
                raise ValueError('base_color must be linear-sRGB RGBA')
            result[name] = [_factor(channel, name) for channel in value]
        elif name == 'scale':
            value = _number(value, name)
            if not 0.001 <= value <= 1000.0:
                raise ValueError('scale must be in [0.001, 1000]')
            result[name] = value
        else:
            result[name] = _factor(value, name)
    return result
