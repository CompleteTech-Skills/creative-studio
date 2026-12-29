"""Architectural authoring presets; texture recipes are descriptive, not generated maps.

Colors are linear sRGB. Physical values are artistic estimates, not measurements
or render calibration. Tile sizes describe one real-world repeat in meters.
"""
from copy import deepcopy


def _record(identifier, name, color, roughness, ior, recipe, luminance_range, clearcoat=None):
    evidence = {
        'base_color_linear': dict(basis='estimated', references=[], note='Authored linear-sRGB color estimate.'),
        'metallic': dict(basis='convention', references=[], note='Nonmetal shading convention.'),
        'roughness': dict(basis='estimated', references=[], note='Authored surface roughness estimate.'),
        'ior': dict(basis='estimated', references=[], note='Authored dielectric index estimate.'),
        'specular_ior_level': dict(basis='convention', references=[], note='Default IOR-driven specular level.'),
    }
    if clearcoat is not None:
        evidence['clearcoat'] = dict(basis='estimated', references=[],
                                     note='Authored glaze weight and roughness estimates.')
    return dict(schema_version=1, kind='pbr-material-preset', id=identifier, version='1.0.0', name=name,
                category='arch', base_color_space='linear-srgb', base_color_linear=color,
                metallic=0, roughness=roughness, ior=ior, specular_ior_level=.5,
                subsurface=None, transmission=None, clearcoat=clearcoat, sheen=None, anisotropy=None,
                density_kg_m3=None, texture_recipe=recipe, agx_luminance_range=luminance_range,
                evidence=evidence, references=[])


_RECORDS = [
    _record('oak_hardwood_satin', 'Oak hardwood satin', [.42, .25, .12], .38, 1.5,
            dict(pattern='wood', seed=101, tile_size_meters=2.0,
                 parameters=dict(grain_scale=18, grain_contrast=.3)), [.12, .4]),
    _record('walnut_oiled', 'Walnut oiled', [.19, .09, .045], .32, 1.5,
            dict(pattern='wood', seed=202, tile_size_meters=2.0,
                 parameters=dict(grain_scale=14, grain_contrast=.25)), [.035, .2]),
    _record('concrete_raw', 'Raw concrete', [.36, .35, .33], .82, 1.5,
            dict(pattern='concrete', seed=303, tile_size_meters=1.5,
                 parameters=dict(aggregate_scale=45, mottling=.2)), [.2, .5]),
    _record('travertine_stone', 'Travertine stone', [.57, .49, .37], .67, 1.5,
            dict(pattern='stone', seed=404, tile_size_meters=1.0,
                 parameters=dict(layer_scale=12, pore_density=.2)), [.3, .7]),
    _record('carrara_marble', 'Carrara marble', [.72, .73, .72], .27, 1.5,
            dict(pattern='marble', seed=505, tile_size_meters=1.5,
                 parameters=dict(vein_scale=5, vein_strength=.35)), [.4, .84]),
    _record('glazed_ceramic_white', 'White glazed ceramic', [.8, .79, .77], .25, 1.5,
            dict(pattern='ceramic', seed=606, tile_size_meters=.3,
                 parameters=dict(mottling=.03)), [.7, .85], dict(weight=.8, roughness=.08)),
]


def presets():
    """Return independent copies of the six native preset records."""
    return deepcopy(_RECORDS)
