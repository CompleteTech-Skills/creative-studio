"""Estimated soft-surface and optical presets, independent of geometry and rendering.

Colors are linear sRGB. Optical attenuation colors describe transmittance after
one attenuation distance in meters; thickness must be supplied by the model.
These illustrative values are not measurements or production calibration.
"""
from copy import deepcopy


def _preset(identifier, name, color, roughness, ior, sheen=None, transmission=None):
    value = dict(schema_version=1, kind='pbr-material-preset', id=identifier,
                 version='1.0.0', name=name, category='soft_optics',
                 base_color_space='linear-srgb', base_color_linear=color,
                 metallic=0, roughness=roughness, ior=ior, specular_ior_level=.5,
                 subsurface=None, transmission=transmission, clearcoat=None,
                 sheen=sheen, anisotropy=None, density_kg_m3=None,
                 texture_recipe=None, agx_luminance_range=[.015, 1 if transmission else .88],
                 references=[])
    notes = {
        'base_color_linear': 'Estimated linear color; white is the neutral surface transmission tint.' if transmission
                             else 'Estimated linear surface color.',
        'roughness': 'Estimated surface roughness.',
        'ior': 'Estimated dielectric index, not a measurement of a specific sample.',
        'sheen': 'Estimated native sheen weight, color and roughness.',
        'transmission': 'Estimated surface transmission weight and volume attenuation color and distance in meters.',
    }
    value['evidence'] = {field: dict(basis='estimated', references=[], note=note)
                         for field, note in notes.items() if value[field] is not None}
    for field in ('metallic', 'specular_ior_level'):
        value['evidence'][field] = dict(basis='convention', references=[], note='Dielectric shading convention.')
    return value


def presets():
    """Return six fresh records; callers may modify any nested value independently."""
    records = [
        _preset('canvas_cotton', 'Cotton canvas', [.55, .50, .42], .85, 1.53,
                sheen=dict(weight=.35, color=[.65, .60, .52], roughness=.8)),
        _preset('denim_indigo', 'Indigo denim', [.035, .065, .14], .88, 1.53,
                sheen=dict(weight=.4, color=[.18, .24, .36], roughness=.75)),
        _preset('full_grain_leather', 'Full grain leather', [.19, .075, .035], .58, 1.5,
                sheen=dict(weight=.12, color=[.3, .17, .1], roughness=.65)),
        _preset('borosilicate_clear_glass', 'Clear borosilicate glass', [1, 1, 1], .02, 1.47,
                transmission=dict(weight=1, attenuation_distance_meters=1, attenuation_color=[1, 1, 1])),
        _preset('tinted_amber_glass', 'Amber glass', [1, 1, 1], .04, 1.5,
                transmission=dict(weight=1, attenuation_distance_meters=.05, attenuation_color=[.8, .38, .08])),
        _preset('sapphire_lens', 'Sapphire lens', [1, 1, 1], .02, 1.77,
                transmission=dict(weight=1, attenuation_distance_meters=.1, attenuation_color=[.32, .55, .9])),
    ]
    return deepcopy(records)
