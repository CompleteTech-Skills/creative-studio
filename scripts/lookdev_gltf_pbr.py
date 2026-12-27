"""Translate resolved, constant LookDev surfaces into glTF material factors.

The caller resolves inheritance and owns extension registration and geometry. A
transmissive surface without volume is thin-walled; a supplied volume describes
an explicitly thick, transmissive object in meters. No textures are resolved.
"""
from copy import deepcopy
import math
import sys

from lookdev_contracts import _policy_checks, _surface_checks, definitions
from rig_errors import RigError, finite_json, require


SUPPORTED_FEATURES = frozenset({'metallic-roughness', 'ior', 'clearcoat',
                                'transmission', 'volume', 'alpha-mask',
                                'alpha-blend', 'double-sided'})


def translate_material(effective, *, mesh_to_world=None):
    """Return (material fragment, sorted extension names) for a resolved material.

    Accept the shape returned by Registry.effective_material. Validation is
    repeated at this boundary because callers may modify the returned copy.
    Unsupported features are rejected rather than silently approximated. For
    volume, mesh_to_world must be the complete effective 3x3 linear transform
    from mesh coordinates to meters, including all ancestors and unit conversion.
    Only positive uniform axis-aligned scale is accepted; bake rotations, shear,
    reflections and nonuniform scale into the mesh before calling. The caller
    must use this material only with geometry having that same transform.
    """
    require(isinstance(effective, dict) and 'surface' in effective and
            'texture_slots' in effective and 'graph' in effective and 'render_policy' in effective and
            not ({'kind', 'base_material', 'overrides'} & effective.keys()),
            'LOOKDEV_GLTF_INPUT', 'Supply a resolved effective material.')
    finite_json(effective)
    require(effective['texture_slots'] == {} and effective['graph'] is None,
            'LOOKDEV_GLTF_UNSUPPORTED', 'Texture slots and graphs are unsupported.')
    s = effective['surface']
    from jsonschema import Draft202012Validator
    defs = definitions()
    policy_error = next(Draft202012Validator(defs['material3d']['properties']['render_policy'])
                        .iter_errors(effective['render_policy']), None)
    if policy_error:
        raise RigError('LOOKDEV_GLTF_INPUT', 'Invalid render policy: ' + policy_error.message)
    _policy_checks(effective['render_policy'])
    missing = set(effective['render_policy']['required_features']) - SUPPORTED_FEATURES
    require(not missing, 'LOOKDEV_GLTF_UNSUPPORTED',
            'Unsupported required features: ' + ', '.join(sorted(missing)))
    error = next(Draft202012Validator({'$defs': defs, '$ref': '#/$defs/Surface'}).iter_errors(s), None)
    if error:
        raise RigError('LOOKDEV_GLTF_INPUT', 'Invalid surface: ' + error.message)
    _surface_checks(s)

    def has_texture(value):
        if isinstance(value, dict):
            return 'texture' in value or any(has_texture(v) for v in value.values())
        return isinstance(value, list) and any(has_texture(v) for v in value)

    require(not has_texture(s), 'LOOKDEV_GLTF_UNSUPPORTED', 'Embedded textures are unsupported.')
    require(not any(key in s for key in ('normal', 'height', 'occlusion')) and
            not s.get('displacement', {}).get('enabled'),
            'LOOKDEV_GLTF_UNSUPPORTED', 'Surface maps and displacement are unsupported.')
    require(s.get('specular', {'strength': 1, 'color': [1, 1, 1]}) ==
            {'strength': 1, 'color': [1, 1, 1]} and
            not s.get('emission', {}).get('strength_watts_per_square_meter', 0) and
            not s.get('subsurface', {}).get('weight', 0) and
            not s.get('sheen', {}).get('weight', 0) and
            not s.get('anisotropy', {}).get('strength', 0) and
            not s.get('iridescence', {}).get('weight', 0),
            'LOOKDEV_GLTF_UNSUPPORTED', 'An active surface lobe has no supported faithful mapping.')
    volume = s.get('volume')
    if volume is not None:
        require(s.get('transmission', 0) > 0 and volume['thickness_meters'] > 0,
                'LOOKDEV_GLTF_UNSUPPORTED', 'Volume needs transmission and explicit positive thickness in meters.')
        require(not s['double_sided'], 'LOOKDEV_GLTF_UNSUPPORTED',
                'Double-sided shading is unsupported for positive-thickness volume.')
        require(isinstance(mesh_to_world, (list, tuple)) and len(mesh_to_world) == 3 and
                all(isinstance(row, (list, tuple)) and len(row) == 3 for row in mesh_to_world) and
                all(type(v) in (int, float) and -sys.float_info.max <= v <= sys.float_info.max
                    for row in mesh_to_world for v in row),
                'LOOKDEV_GLTF_INPUT', 'Volume requires a finite 3x3 mesh-to-world transform.')
        scale = mesh_to_world[0][0]
        require(scale > 0 and all(mesh_to_world[i][j] == (scale if i == j else 0)
                                  for i in range(3) for j in range(3)),
                'LOOKDEV_GLTF_UNSUPPORTED', 'Volume requires positive uniform axis-aligned scale.')
        thickness = volume['thickness_meters'] / scale
        require(math.isfinite(thickness) and thickness > 0, 'LOOKDEV_GLTF_UNSUPPORTED',
                'Converted thickness must be finite and positive.')

    result = {'pbrMetallicRoughness': {
        'baseColorFactor': [*s['base_color'][:3], s['base_color'][3] * s['opacity']],
        'metallicFactor': s['metallic'], 'roughnessFactor': s['roughness']},
        'alphaMode': s['alpha_mode'], 'doubleSided': s['double_sided']}
    if s['alpha_mode'] == 'MASK':
        result['alphaCutoff'] = s['alpha_cutoff']
    extensions = {}
    if s['ior'] != 1.5:
        extensions['KHR_materials_ior'] = {'ior': s['ior']}
    coat = s.get('clearcoat', {})
    if coat.get('weight', 0):
        extensions['KHR_materials_clearcoat'] = {'clearcoatFactor': coat['weight'],
                                                 'clearcoatRoughnessFactor': coat['roughness']}
    if s.get('transmission', 0):
        extensions['KHR_materials_transmission'] = {'transmissionFactor': s['transmission']}
    if volume is not None:
        extensions['KHR_materials_volume'] = {
            'thicknessFactor': thickness,
            'attenuationDistance': volume['attenuation_distance_meters'],
            'attenuationColor': deepcopy(volume['attenuation_color'])}
    if extensions:
        result['extensions'] = extensions
    return result, sorted(extensions)
