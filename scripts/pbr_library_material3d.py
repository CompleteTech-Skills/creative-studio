"""Bind PBR presets to validated, untextured material3d surfaces."""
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


def material3d_from_glass_preset(preset, *, thickness_meters, provenance, render_policy):
    """Bind a supported transmissive soft-optics preset to a dimensioned part.

    Presets describe optical attenuation but not part geometry. The caller must
    supply positive physical thickness in meters; unsupported preset lobes are
    rejected so that conversion never silently loses shading information.
    """
    validate_preset(preset)
    require(preset['category'] == 'soft_optics', 'PBR_CATEGORY',
            'Glass conversion supports only soft_optics presets.',
            stage='pbr-library', asset='category')
    require(preset['transmission'] is not None, 'PBR_UNSUPPORTED',
            'Glass conversion requires a transmissive preset.',
            stage='pbr-library', asset='transmission')
    require(not preset.get('extensions'), 'PBR_UNSUPPORTED',
            'Glass conversion does not support preset extensions.',
            stage='pbr-library', asset='extensions')
    require(preset['metallic'] == 0, 'PBR_UNSUPPORTED',
            'Glass conversion requires a dielectric preset.', stage='pbr-library', asset='metallic')
    for lobe in ('subsurface', 'clearcoat', 'sheen', 'anisotropy'):
        require(preset[lobe] is None, 'PBR_UNSUPPORTED',
                'Glass conversion does not support additional ' + lobe + ' lobes.',
                stage='pbr-library', asset=lobe)
    require(isinstance(thickness_meters, (int, float)) and not isinstance(thickness_meters, bool)
            and thickness_meters > 0, 'PBR_THICKNESS',
            'Glass thickness must be a positive value in meters.',
            stage='pbr-library', asset='thickness_meters')

    transmission = preset['transmission']
    surface = default_surface()
    # Soft-optics glass records use white as the neutral surface tint; the
    # preset's attenuation color supplies the actual volumetric tint.
    surface.update(base_color=[1.0, 1.0, 1.0, 1.0], metallic=0.0,
                   roughness=preset['roughness'], ior=preset['ior'],
                   transmission=transmission['weight'],
                   volume=dict(thickness_meters=thickness_meters,
                               attenuation_distance_meters=transmission['attenuation_distance_meters'],
                               attenuation_color=transmission['attenuation_color']))
    surface['specular']['strength'] = 2 * preset['specular_ior_level']

    return validate_resource(dict(
        schema_version=1, kind='material3d', id=preset['id'], version=preset['version'], name=preset['name'],
        workflow='metallic-roughness', surface=surface, texture_slots={}, variants={},
        dependencies=[], capabilities=[], provenance=provenance, render_policy=render_policy,
        validation_status='unvalidated'))
