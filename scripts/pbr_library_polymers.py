"""Illustrative polymer presets; values are estimates, not calibrated measurements.

Recipes describe intended patterns only; no textures are generated here. Density,
optics and appearance vary with formulation, processing and surface finish.
"""
from copy import deepcopy


def _preset(identifier, name, color, roughness, ior, density, luminance_range,
            *, subsurface=None, clearcoat=None, recipe=None):
    result = dict(schema_version=1, kind='pbr-material-preset', id=identifier, version='1.0.0',
                  name=name, category='polymers', base_color_space='linear-srgb',
                  base_color_linear=color, metallic=0.0, roughness=roughness, ior=ior,
                  specular_ior_level=.5, subsurface=subsurface, transmission=None,
                  clearcoat=clearcoat, sheen=None, anisotropy=None, density_kg_m3=density,
                  texture_recipe=recipe, agx_luminance_range=luminance_range, references=[])
    notes = {
        'base_color_linear': 'Estimated linear color for an illustrative finish.',
        'roughness': 'Estimated appearance; not measured on a sample.',
        'ior': 'Estimated typical dielectric index; formulation and wavelength can change it.',
        'density_kg_m3': 'Estimated bulk density in kg/m3; formulation and porosity can change it.',
        'subsurface': 'Estimated scattering weight, color and radii for a translucent appearance.',
        'clearcoat': 'Estimated coating weight and roughness for the selected finish.',
    }
    result['evidence'] = {field: dict(basis='estimated', references=[], note=note)
                          for field, note in notes.items() if result[field] is not None}
    result['evidence']['metallic'] = dict(basis='convention', references=[], note='Dielectric shading model.')
    result['evidence']['specular_ior_level'] = dict(basis='convention', references=[],
                                                   note='Default IOR-driven specular strength.')
    return result


def polymer_presets():
    """Return fresh independent preset records, without validating or rendering them."""
    return deepcopy([
        _preset('matte_abs_charcoal', 'Matte ABS charcoal', [.035, .038, .04], .72, 1.53, 1050, [.025, .06],
                recipe=dict(pattern='stipple', seed=11, tile_size_meters=.01,
                            parameters=dict(dots_per_tile=80, depth_meters=.00002))),
        _preset('satin_pla_ivory', 'Satin PLA ivory', [.72, .67, .55], .38, 1.46, 1240, [.55, .75]),
        _preset('glossy_acrylic', 'Glossy acrylic', [.55, .58, .6], .1, 1.49, 1180, [.5, .65],
                clearcoat=dict(weight=.35, roughness=.08)),
        _preset('carbon_fiber_twill', 'Carbon fiber twill composite', [.035, .037, .04], .3, 1.55, 1550,
                [.025, .08], clearcoat=dict(weight=.8, roughness=.12),
                recipe=dict(pattern='twill', seed=13, tile_size_meters=.004,
                            parameters=dict(threads_per_tile=8, over_under=2))),
        _preset('neoprene_rubber', 'Neoprene rubber', [.025, .027, .03], .85, 1.54, 1230, [.02, .05],
                recipe=dict(pattern='stipple', seed=17, tile_size_meters=.01,
                            parameters=dict(dots_per_tile=60, depth_meters=.00004))),
        _preset('translucent_silicone', 'Translucent silicone', [.65, .58, .52], .48, 1.46, 1100, [.5, .7],
                subsurface=dict(weight=.45, radius_meters=[.002, .001, .0006],
                                color=[.7, .55, .46], method='random-walk')),
    ])
