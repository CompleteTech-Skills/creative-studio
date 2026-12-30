"""Offline settings and Blender 4.5 builders for stylized shader presets.

``normalize_settings(preset, settings)`` returns a fresh JSON-compatible dict.
Colors are linear-sRGB channels and bounded surface factors are clamped to
[0, 1]. Procedural scales are frequencies in inverse object-coordinate units
and must be within [0.001, 1000], inclusive. Crystal IOR is in [1.5, 2.4], and
crosshatch stroke angles are in [0, 180] degrees. These dimensional values are
rejected outside their ranges rather than clamped; all numbers must be finite.
The builders import no Blender modules until called in a Blender process.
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
    'frosted_glass': {'absorption_color': (0.82, 0.94, 1.0), 'micro_frost_roughness': 0.22},
    'crystal': {'ior': 1.8, 'edge_tint': (0.72, 0.88, 1.0)},
    'metallic_foil': {'crinkle': 0.28, 'anisotropy': 0.65},
    'halftone_dots': {'pattern_scale': 24.0, 'paper_grain': 0.18, 'edge_darkening': 0.12},
    'crosshatch_ink': {'pattern_scale': 18.0, 'stroke_angle': 45.0, 'paper_grain': 0.16, 'edge_darkening': 0.1},
    'watercolor_wash': {'pattern_scale': 7.0, 'paper_grain': 0.32, 'edge_darkening': 0.24},
}

_FACTOR_FIELDS = {'micro_frost_roughness', 'crinkle', 'anisotropy', 'paper_grain', 'edge_darkening'}
_SCALE_FIELDS = {'scale', 'pattern_scale'}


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
        elif name in ('absorption_color', 'edge_tint'):
            channels = 3
            if not isinstance(value, (list, tuple)) or len(value) != channels:
                raise ValueError(f'{name} must have {channels} color channels')
            result[name] = [_factor(channel, name) for channel in value]
        elif name in _SCALE_FIELDS:
            value = _number(value, name)
            if not 0.001 <= value <= 1000.0:
                raise ValueError(f'{name} must be in [0.001, 1000]')
            result[name] = value
        elif name == 'ior':
            value = _number(value, name)
            if not 1.5 <= value <= 2.4:
                raise ValueError('ior must be in [1.5, 2.4]')
            result[name] = value
        elif name == 'stroke_angle':
            value = _number(value, name)
            if not 0.0 <= value <= 180.0:
                raise ValueError('stroke_angle must be in [0, 180] degrees')
            result[name] = value
        elif name in _FACTOR_FIELDS:
            result[name] = _factor(value, name)
        else:
            result[name] = _factor(value, name)
    return result


def _node(nodes, kind, name):
    node = nodes.new(kind)
    node.label = name
    node.name = name
    return node


def _coordinate(nodes, links, texture):
    coordinate = _node(nodes, 'ShaderNodeTexCoord', 'Object coordinates')
    links.new(coordinate.outputs['Object'], texture.inputs['Vector'])
    return coordinate


def _material(material, preset, settings):
    """Replace a material's node graph after settings have passed validation."""
    values = normalize_settings(preset, settings)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    nodes, links = tree.nodes, tree.links
    output = _node(nodes, 'ShaderNodeOutputMaterial', 'Tactile material output')
    shader = _node(nodes, 'ShaderNodeBsdfPrincipled', preset.replace('_', ' ').title())
    shader.inputs['Base Color'].default_value = tuple(values['base_color'])
    shader.inputs['Alpha'].default_value = values['base_color'][3]
    shader.inputs['Roughness'].default_value = values['roughness']
    links.new(shader.outputs['BSDF'], output.inputs['Surface'])
    return values, nodes, links, shader


def build_polymer_clay(material, settings=None):
    """Build a deterministic micro-bumped polymer clay material on ``material``."""
    values, nodes, links, shader = _material(material, 'polymer_clay', settings)
    shader.inputs['Subsurface Weight'].default_value = values['subsurface']
    shader.inputs['Sheen Weight'].default_value = values['sheen']
    noise = _node(nodes, 'ShaderNodeTexNoise', 'Fine clay surface variation')
    noise.inputs['Scale'].default_value = values['scale']
    noise.inputs['Detail'].default_value = 2.0
    _coordinate(nodes, links, noise)
    bump = _node(nodes, 'ShaderNodeBump', 'Subtle clay microprint')
    bump.inputs['Strength'].default_value = values['micro_bump']
    bump.inputs['Distance'].default_value = 0.012
    links.new(noise.outputs['Fac'], bump.inputs['Height'])
    links.new(bump.outputs['Normal'], shader.inputs['Normal'])
    return material


def build_plush_velvet(material, settings=None):
    """Build a facing-brightened, sheened velvet with a woven micro-normal."""
    values, nodes, links, shader = _material(material, 'plush_velvet', settings)
    shader.inputs['Sheen Weight'].default_value = values['sheen']
    shader.inputs['Sheen Roughness'].default_value = 0.72
    layer = _node(nodes, 'ShaderNodeLayerWeight', 'Velvet grazing angle')
    layer.inputs['Blend'].default_value = 0.35
    ramp = _node(nodes, 'ShaderNodeValToRGB', 'Soft velvet edge lift')
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (values['edge_brightening'],) * 3 + (1.0,)
    links.new(layer.outputs['Facing'], ramp.inputs['Fac'])
    tint = _node(nodes, 'ShaderNodeMixRGB', 'Velvet edge color')
    tint.blend_type = 'ADD'
    tint.inputs['Fac'].default_value = 1.0
    tint.inputs['Color1'].default_value = tuple(values['base_color'])
    links.new(ramp.outputs['Color'], tint.inputs['Color2'])
    links.new(tint.outputs['Color'], shader.inputs['Base Color'])
    wave = _node(nodes, 'ShaderNodeTexWave', 'Fine woven fibers')
    wave.wave_type = 'BANDS'
    wave.bands_direction = 'DIAGONAL'
    wave.inputs['Scale'].default_value = values['scale']
    wave.inputs['Distortion'].default_value = 2.0
    _coordinate(nodes, links, wave)
    bump = _node(nodes, 'ShaderNodeBump', 'Woven micro-normal')
    bump.inputs['Strength'].default_value = values['woven_normal']
    bump.inputs['Distance'].default_value = 0.006
    links.new(wave.outputs['Color'], bump.inputs['Height'])
    links.new(bump.outputs['Normal'], shader.inputs['Normal'])
    return material


def build_wooden_toy(material, settings=None):
    """Build ring-grained wood with lacquer and soft facing-based edge wear."""
    values, nodes, links, shader = _material(material, 'wooden_toy', settings)
    shader.inputs['Coat Weight'].default_value = values['clearcoat']
    shader.inputs['Coat Roughness'].default_value = 0.22
    grain = _node(nodes, 'ShaderNodeTexWave', 'Three-dimensional wood rings')
    grain.wave_type = 'RINGS'
    grain.rings_direction = 'Z'
    grain.inputs['Scale'].default_value = values['scale']
    grain.inputs['Distortion'].default_value = 3.0
    grain.inputs['Detail'].default_value = 2.0
    _coordinate(nodes, links, grain)
    noise = _node(nodes, 'ShaderNodeTexNoise', 'Irregular grain warp')
    noise.inputs['Scale'].default_value = values['scale'] * 0.35
    noise.inputs['Detail'].default_value = 2.0
    _coordinate(nodes, links, noise)
    links.new(noise.outputs['Fac'], grain.inputs['Distortion'])
    bump = _node(nodes, 'ShaderNodeBump', 'Shallow carved grain')
    bump.inputs['Strength'].default_value = values['grain']
    bump.inputs['Distance'].default_value = 0.018
    links.new(grain.outputs['Color'], bump.inputs['Height'])
    links.new(bump.outputs['Normal'], shader.inputs['Normal'])
    layer = _node(nodes, 'ShaderNodeLayerWeight', 'Rounded toy edges')
    layer.inputs['Blend'].default_value = 0.2
    ramp = _node(nodes, 'ShaderNodeValToRGB', 'Soft edge wear mask')
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (values['edge_wear'],) * 3 + (1.0,)
    links.new(layer.outputs['Facing'], ramp.inputs['Fac'])
    tint = _node(nodes, 'ShaderNodeMixRGB', 'Worn wood edge tint')
    tint.blend_type = 'ADD'
    tint.inputs['Fac'].default_value = 1.0
    tint.inputs['Color1'].default_value = tuple(values['base_color'])
    links.new(ramp.outputs['Color'], tint.inputs['Color2'])
    links.new(tint.outputs['Color'], shader.inputs['Base Color'])
    return material
