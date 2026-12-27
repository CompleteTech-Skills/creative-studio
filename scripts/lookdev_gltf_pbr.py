"""Translate resolved, constant LookDev surfaces into glTF material factors.

The caller resolves inheritance and owns extension registration and geometry. A
transmissive surface without volume is thin-walled; a supplied volume describes
an explicitly thick, transmissive object in meters. No textures are resolved.
"""
from copy import deepcopy

from lookdev_contracts import _surface_checks, definitions
from rig_errors import RigError, finite_json, require


def translate_material(effective):
    """Return (material fragment, sorted extension names) for a resolved material.

    Accept the shape returned by Registry.effective_material. Validation is
    repeated at this boundary because callers may modify the returned copy.
    Unsupported features are rejected rather than silently approximated.
    """
    require(isinstance(effective, dict) and 'surface' in effective and
            'texture_slots' in effective and 'graph' in effective and
            not ({'kind', 'base_material', 'overrides'} & effective.keys()),
            'LOOKDEV_GLTF_INPUT', 'Supply a resolved effective material.')
    finite_json(effective)
    require(effective['texture_slots'] == {} and effective['graph'] is None,
            'LOOKDEV_GLTF_UNSUPPORTED', 'Texture slots and graphs are unsupported.')
    s = effective['surface']
    from jsonschema import Draft202012Validator
    defs = definitions()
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
            'thicknessFactor': volume['thickness_meters'],
            'attenuationDistance': volume['attenuation_distance_meters'],
            'attenuationColor': deepcopy(volume['attenuation_color'])}
    if extensions:
        result['extensions'] = extensions
    return result, sorted(extensions)
