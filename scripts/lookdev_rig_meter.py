"""Offline direct illuminance estimates for pinned lookdev lighting rigs.

Coordinates are world-space metres. Lights emit along local -Z, oriented by
normalized XYZW quaternions. This analytical meter does not evaluate shadows,
area emitters or environments.
"""
from __future__ import annotations
import math
try:
    from .lookdev_contracts import Registry
    from .lookdev_exposure_meter import incident_lux_meter
    from .rig_errors import RigError, require
except ImportError:
    from lookdev_contracts import Registry
    from lookdev_exposure_meter import incident_lux_meter
    from rig_errors import RigError, require


def _vec(value, name):
    require(isinstance(value, (tuple, list)) and len(value) == 3 and
            all(type(v) in (int, float) and math.isfinite(v) for v in value),
            'RIG_METER_VECTOR', name + ' must contain three finite numbers.')
    return tuple(float(v) for v in value)


def _unit(value, name):
    vector = _vec(value, name)
    length = math.hypot(*vector)
    require(length > 0 and math.isfinite(length), 'RIG_METER_VECTOR', name + ' must be nonzero.')
    return tuple(v / length for v in vector)


def _rotate(q, vector):
    """Rotate vector by unit XYZW quaternion."""
    x, y, z, w = q
    vx, vy, vz = vector
    tx, ty, tz = 2*(y*vz-z*vy), 2*(z*vx-x*vz), 2*(x*vy-y*vx)
    return (vx+w*tx+y*tz-z*ty, vy+w*ty+z*tx-x*tz, vz+w*tz+x*ty-y*tx)


def _dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


def meter_rig(registry, rig_reference, point_world, normal_world):
    """Meter every light in an exact lighting-rig3d reference.

    Spot intensity stays constant inside its inner cone, fades linearly in
    angle to zero at the outer cone, and is zero beyond. Directional intensity
    is lux and is independent of distance. Unsupported types/units raise
    rather than returning an apparently complete partial total.
    """
    require(isinstance(registry, Registry), 'RIG_METER_REGISTRY', 'registry must be a lookdev Registry.')
    require(isinstance(rig_reference, dict), 'RIG_METER_REFERENCE', 'Expected an exact rig reference.')
    rig = registry.get(rig_reference)
    require(rig.get('kind') == 'lighting-rig3d', 'RIG_METER_TYPE', 'Expected a lighting-rig3d resource.')
    point, normal = _vec(point_world, 'point_world'), _unit(normal_world, 'normal_world')
    details = []
    for reference in rig['lights']:
        light = registry.get(reference)
        kind, unit = light['type'], light['intensity']['unit']
        intensity = light['intensity']['value']
        if kind in ('area', 'environment'):
            raise RigError('RIG_METER_UNSUPPORTED', 'Cannot meter ' + kind + ' light units offline.')
        if kind == 'directional':
            require(unit == 'lux', 'RIG_METER_UNIT', 'Directional lights require lux.')
            toward_light = _unit(_rotate(light['transform']['rotation_xyzw'], (0, 0, 1)), 'direction')
            amount = intensity * max(0.0, _dot(normal, toward_light))
        elif kind == 'point':
            require(unit == 'candela', 'RIG_METER_UNIT', 'Point lights require candela.')
            amount = incident_lux_meter([{'position_world': light['transform']['translation_meters'],
                                          'candela': intensity}], point, normal)
        elif kind == 'spot':
            require(unit == 'candela', 'RIG_METER_UNIT', 'Spot lights require candela.')
            position = _vec(light['transform']['translation_meters'], 'translation_meters')
            outward = _unit(_rotate(light['transform']['rotation_xyzw'], (0, 0, -1)), 'spot direction')
            toward_point = _unit(tuple(p-s for p, s in zip(point, position)), 'spot ray')
            angle = math.acos(max(-1.0, min(1.0, _dot(outward, toward_point))))
            inner, outer = light['spot_inner_radians'], light['spot_outer_radians']
            attenuation = 1.0 if angle <= inner else (0.0 if angle >= outer else (outer-angle)/(outer-inner))
            amount = incident_lux_meter([{'position_world': position, 'candela': intensity}], point, normal) * attenuation
        else:
            raise RigError('RIG_METER_UNSUPPORTED', 'Unsupported light type: ' + str(kind))
        require(math.isfinite(amount), 'RIG_METER_RANGE', 'Light contribution is out of range.')
        details.append({'id': light['id'], 'type': kind, 'lux': amount})
    try:
        total = math.fsum(item['lux'] for item in details)
    except OverflowError as exc:
        raise RigError('RIG_METER_RANGE', 'Total illuminance is out of range.') from exc
    require(math.isfinite(total), 'RIG_METER_RANGE', 'Total illuminance is out of range.')
    return {'unit': 'lux', 'complete': True, 'contributions': details, 'total_lux': total,
            'limitations': ['shadows and occlusion are not evaluated',
                            'area and environment illumination are unsupported']}
