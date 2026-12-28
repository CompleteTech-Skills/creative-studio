"""Independent metal-surface authoring presets; values are estimates, not measurements.

Recipes describe possible physical-scale variation only. No texture is synthesized.
The anodized surface is an effective opaque approximation, not thin-film optics;
the patina is a fully oxidized dielectric region, not a copper/oxide mixture.
"""


def _record(identifier, name, color, metallic, roughness, ior, anisotropy, recipe, limits, color_note):
    def estimate(note):
        return {'basis': 'estimated', 'references': [], 'note': note}

    evidence = {
        'base_color_linear': estimate(color_note),
        'metallic': {'basis': 'convention', 'references': [],
                     'note': 'Opaque dielectric oxide.' if metallic == 0 else 'Opaque conductor approximation.'},
        'roughness': estimate('Artist-selected surface roughness; not measured.'),
        'specular_ior_level': {'basis': 'convention', 'references': [],
                               'note': 'Default shading-model specular level.'},
    }
    if ior is not None:
        evidence['ior'] = estimate('Approximate dielectric index for the oxide; not measured.')
    if anisotropy is not None:
        evidence['anisotropy'] = estimate('Artist-selected strength and tangent-relative rotation; not measured.')
    return {
        'schema_version': 1, 'kind': 'pbr-material-preset', 'id': identifier,
        'version': '1.0.0', 'name': name, 'category': 'metals',
        'base_color_space': 'linear-srgb', 'base_color_linear': color,
        'metallic': metallic, 'roughness': roughness, 'ior': ior,
        'specular_ior_level': .5, 'subsurface': None, 'transmission': None,
        'clearcoat': None, 'sheen': None, 'anisotropy': anisotropy,
        'density_kg_m3': None, 'texture_recipe': recipe,
        'agx_luminance_range': limits, 'evidence': evidence, 'references': [],
    }


def metal_presets():
    """Return fresh independent records; all numeric appearance values are estimates."""
    return [
        _record('brushed_aluminum_6061', 'Brushed aluminum 6061', [.91, .92, .93], 1, .32, None,
                {'strength': .65, 'rotation_radians': 0.0},
                {'pattern': 'micro_brush', 'seed': 101, 'tile_size_meters': .05,
                 'parameters': {'spacing_meters': .00012, 'depth_meters': .000002, 'roughness_variation': .06}},
                [.86, .97], 'Estimated neutral conductor reflectance for aluminum, not a measured alloy value.'),
        _record('anodized_titanium_slate', 'Anodized titanium slate', [.29, .36, .43], 1, .38, None,
                {'strength': .25, 'rotation_radians': 0.0},
                {'pattern': 'micro_brush', 'seed': 102, 'tile_size_meters': .05,
                 'parameters': {'spacing_meters': .0002, 'depth_meters': .000001, 'roughness_variation': .05}},
                [.29, .42], 'Estimated effective slate appearance of anodized titanium; not measured F0 or a thin-film model.'),
        _record('cast_iron_matte', 'Cast iron matte', [.18, .17, .16], 1, .78, None, None,
                {'pattern': 'cast_grain', 'seed': 103, 'tile_size_meters': .08,
                 'parameters': {'grain_size_meters': .001, 'depth_meters': .00008, 'roughness_variation': .1}},
                [.12, .23], 'Estimated dark cast surface reflectance; not measured and excludes oxide layers.'),
        _record('machined_brass', 'Machined brass', [.86, .59, .25], 1, .29, None,
                {'strength': .55, 'rotation_radians': 0.0},
                {'pattern': 'micro_brush', 'seed': 104, 'tile_size_meters': .04,
                 'parameters': {'spacing_meters': .00015, 'depth_meters': .000003, 'roughness_variation': .07}},
                [.55, .72], 'Estimated warm brass reflectance; composition and surface are not measured.'),
        _record('aged_copper_patina', 'Aged copper patina', [.12, .36, .25], 0, .82, 1.5, None,
                {'pattern': 'patina', 'seed': 105, 'tile_size_meters': .15,
                 'parameters': {'patch_size_meters': .012, 'depth_meters': .00003, 'roughness_variation': .1}},
                [.23, .38], 'Estimated diffuse color of an oxidized patina region, not bare copper reflectance.'),
        _record('chrome_mirror', 'Chrome mirror', [.67, .66, .65], 1, .055, None, None,
                {'pattern': 'polish_marks', 'seed': 106, 'tile_size_meters': .05,
                 'parameters': {'spacing_meters': .00008, 'depth_meters': .0000002, 'roughness_variation': .015}},
                [.62, .71], 'Estimated neutral chrome reflectance; not measured or a perfect mirror.'),
    ]
