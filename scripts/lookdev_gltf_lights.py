"""Export a resolved LookDev lighting rig to a small glTF light scene.

This translates only point, spot and directional lights to
``KHR_lights_punctual``. It does not render or claim visual equivalence.
"""
from copy import deepcopy
import math

from rig_errors import require


SUPPORTED_TYPES = frozenset({'point', 'spot', 'directional'})
SUPPORTED_REQUIRED_FEATURES = frozenset({'point', 'spot', 'directional',
                                         'punctual-lights'})
MAX_SPOT_ANGLE = math.pi / 2


def _linear_color(color):
    """Convert an explicitly encoded source light color to glTF linear RGB."""
    values = color['value']
    if color['encoding'] == 'linear-srgb':
        return deepcopy(values)
    # IEC 61966-2-1 decoding; glTF KHR_lights_punctual colors are linear.
    return [channel / 12.92 if channel <= 0.04045 else
            ((channel + 0.055) / 1.055) ** 2.4 for channel in values]


def export_lighting_rig(registry, rig_ref):
    """Return ``{'gltf': document, 'sidecar': report}`` for a pinned rig.

    The registry must contain the exact pinned ``lighting-rig3d`` reference
    and all its dependencies. Repeated references to a resource share one
    glTF light definition while retaining a node for every rig entry.
    """
    require(hasattr(registry, 'get') and hasattr(registry, 'reference'),
            'LOOKDEV_GLTF_INPUT', 'Supply a lookdev_contracts.Registry.')
    require(isinstance(rig_ref, dict) and rig_ref.get('kind') == 'lighting-rig3d',
            'LOOKDEV_GLTF_INPUT', 'Supply an exact lighting-rig3d reference pin.')
    rig = registry.get(rig_ref)
    require(rig.get('kind') == 'lighting-rig3d', 'LOOKDEV_GLTF_INPUT',
            'The pinned resource is not a lighting rig.')

    rig_required = set(rig.get('render_policy', {}).get('required_features', ()))
    unsupported_required = rig_required - SUPPORTED_REQUIRED_FEATURES
    require(not unsupported_required, 'LOOKDEV_GLTF_UNSUPPORTED',
            'Rig requires unsupported light features: ' + ', '.join(sorted(unsupported_required)))

    gltf_lights, nodes, unsupported, pins, losses = [], [], [], [], []
    light_indices = {}
    for reference in rig['lights']:
        light = registry.get(reference)
        pin = deepcopy(reference)
        pins.append(pin)
        light_type = light['type']
        required = set(light.get('render_policy', {}).get('required_features', ()))
        missing = required - SUPPORTED_REQUIRED_FEATURES
        require(not missing, 'LOOKDEV_GLTF_UNSUPPORTED',
                'Light %s requires unsupported features: %s' %
                (light['id'], ', '.join(sorted(missing))))
        if light_type not in SUPPORTED_TYPES:
            unsupported.append({'source_pin': pin, 'type': light_type,
                                'reason': 'KHR_lights_punctual supports point, spot and directional lights only.'})
            continue

        if light_type == 'spot':
            inner, outer = light['spot_inner_radians'], light['spot_outer_radians']
            require(0 <= inner <= outer <= MAX_SPOT_ANGLE,
                    'LOOKDEV_GLTF_SPOT_CONE',
                    'Spot cone angles must satisfy 0 <= inner <= outer <= pi/2 for glTF; '
                    'reduce the outer angle or author a narrower light.')

        key = (reference['id'], reference['version'], reference['path'], reference['sha256'])
        if key not in light_indices:
            translated = {'type': light_type,
                          'intensity': light['intensity']['value'],
                          'color': _linear_color(light['color'])}
            if light.get('name'):
                translated['name'] = light['name']
            if light_type == 'spot':
                translated['spot'] = {'innerConeAngle': light['spot_inner_radians'],
                                      'outerConeAngle': light['spot_outer_radians']}
            light_indices[key] = len(gltf_lights)
            gltf_lights.append(translated)

        node = {'name': light.get('name', light['id']),
                'translation': deepcopy(light['transform']['translation_meters']),
                'rotation': deepcopy(light['transform']['rotation_xyzw']),
                'extensions': {'KHR_lights_punctual': {'light': light_indices[key]}}}
        nodes.append(node)
        item_losses = []
        if light.get('casts_shadow'):
            item_losses.append('shadow settings (KHR_lights_punctual does not encode shadow casting)')
        if 'radius_meters' in light:
            item_losses.append('emitter radius')
        if item_losses:
            losses.append({'source_pin': pin, 'items': item_losses})

    unsupported_types = sorted({item['type'] for item in unsupported})
    reason = (' Only unsupported light types were found: ' + ', '.join(unsupported_types) + '.'
              if unsupported_types else ' The rig contains no light entries.')
    require(bool(gltf_lights), 'LOOKDEV_GLTF_NO_LIGHTS',
            'The pinned lighting rig has no exportable punctual lights.' + reason +
            ' Add a point, spot or directional light and retry.')
    gltf = {'asset': {'version': '2.0', 'generator': 'Creative Studio LookDev light exporter'},
            'extensionsUsed': ['KHR_lights_punctual'],
            'extensions': {'KHR_lights_punctual': {'lights': gltf_lights}},
            'nodes': nodes, 'scenes': [{'nodes': list(range(len(nodes)))}], 'scene': 0}
    sidecar = {'source_rig': deepcopy(rig_ref), 'source_pins': pins,
               'unsupported_lights': unsupported, 'losses': losses}
    return {'gltf': gltf, 'sidecar': sidecar}
