"""Author untextured material3d surfaces from opaque PBR presets."""
from lookdev_contracts import default_surface, validate_resource
from pbr_library_contracts import validate_preset
from rig_errors import require


def material3d_from_preset(preset, *, provenance, render_policy):
    """Convert surface values only; recipes, density and evidence stay with the preset."""
    validate_preset(preset)
    require(preset['category'] in ('metals', 'polymers', 'arch'), 'PBR_CATEGORY',
            'Untextured conversion supports only metals, polymers and arch.',
            stage='pbr-library', asset='category')
    require(preset['transmission'] is None, 'PBR_UNSUPPORTED',
            'Opaque surfaces cannot represent transmission.', stage='pbr-library', asset='transmission')
    require(not preset.get('extensions'), 'PBR_UNSUPPORTED',
            'Untextured conversion does not support preset extensions.', stage='pbr-library', asset='extensions')

    surface = default_surface()
    surface.update(base_color=[*preset['base_color_linear'], 1.0],
                   metallic=preset['metallic'], roughness=preset['roughness'])
    surface['specular']['strength'] = 2 * preset['specular_ior_level']
    if preset['ior'] is not None:
        surface['ior'] = preset['ior']
    # Merge into fresh defaults to retain the anisotropy tangent direction.
    for lobe in ('clearcoat', 'subsurface', 'sheen', 'anisotropy'):
        if preset[lobe] is not None:
            surface.setdefault(lobe, {}).update(preset[lobe])

    # validate_resource returns a deep copy, including caller-owned nested values.
    return validate_resource(dict(
        schema_version=1, kind='material3d', id=preset['id'], version=preset['version'], name=preset['name'],
        workflow='metallic-roughness', surface=surface, texture_slots={}, variants={},
        dependencies=[], capabilities=[], provenance=provenance, render_policy=render_policy,
        validation_status='unvalidated'))
