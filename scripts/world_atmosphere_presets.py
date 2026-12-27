"""Deterministic directional components of time-of-day lighting presets.

Angles locate the source in right-handed +Y-up world coordinates: elevation is
above the horizon, and azimuth runs from +Z toward +X. The directional light's
local -Z points from that source toward the origin. Intensities are illustrative
normal-incidence illuminances in lux, not a location or weather simulation.
No sky or environment illumination is produced.
"""
from __future__ import annotations

import hashlib
import math

from camera3d_math import look_at
from lookdev_contracts import Registry, canonical_bytes, content_hash
from lookdev_gaffer_presets import kelvin_to_linear_srgb
from rig_errors import require

VERSION = '1.0.0'
# Authored illustrative values; moonlit_night describes the moon, not the sun.
PRESETS = {
    'dawn': dict(elevation_degrees=5, azimuth_degrees=90, temperature_kelvin=3000, intensity_lux=4000),
    'morning': dict(elevation_degrees=30, azimuth_degrees=110, temperature_kelvin=5000, intensity_lux=50000),
    'noon': dict(elevation_degrees=70, azimuth_degrees=180, temperature_kelvin=6500, intensity_lux=100000),
    'golden_hour': dict(elevation_degrees=10, azimuth_degrees=250, temperature_kelvin=3200, intensity_lux=12000),
    'dusk': dict(elevation_degrees=3, azimuth_degrees=270, temperature_kelvin=2800, intensity_lux=1500),
    'overcast': dict(elevation_degrees=50, azimuth_degrees=180, temperature_kelvin=6500, intensity_lux=3000),
    'moonlit_night': dict(elevation_degrees=35, azimuth_degrees=210, temperature_kelvin=4100, intensity_lux=0.25),
}


def _common(kind, identifier, name, description):
    return dict(schema_version=1, kind=kind, id=identifier, version=VERSION, name=name,
                description=description, tags=['world-atmosphere', name], dependencies=[], capabilities=[],
                validation_status='structurally-valid',
                provenance=dict(origin='authored', tool='world_atmosphere_presets ' + VERSION,
                                created_at='2026-12-24T00:00:00Z', source_hashes=[],
                                attribution='Project-authored lighting preset',
                                license=dict(identifier='Apache-2.0', source='repository LICENSE.txt')),
                render_policy=dict(strict=True, allow_approximations=False, fallback='reject',
                                   required_features=['light-directional', 'shadows']))


def atmosphere_rig(name):
    """Return a rig reference and exact file bytes, ready for LookDev Registry."""
    require(isinstance(name, str) and name in PRESETS, 'ATMOSPHERE_PRESET',
            'Unknown atmosphere preset; choose one of: ' + ', '.join(PRESETS))
    preset = PRESETS[name].copy()
    elevation = math.radians(preset['elevation_degrees'])
    azimuth = math.radians(preset['azimuth_degrees'])
    source = [math.cos(elevation)*math.sin(azimuth), math.sin(elevation),
              math.cos(elevation)*math.cos(azimuth)]
    rotation = [float('%.12g' % value) + 0.0 for value in look_at(source, (0, 0, 0))]
    rig_id = 'atmosphere-%s-%s' % (name.replace('_', '-'),
                                  content_hash(dict(version=VERSION, name=name, preset=preset))[:16])
    description = ('Elevation %g degrees, azimuth %g degrees, %g K baked into linear sRGB; %g lux.' %
                   (preset['elevation_degrees'], preset['azimuth_degrees'],
                    preset['temperature_kelvin'], preset['intensity_lux']))
    light = dict(**_common('light3d', rig_id + '-directional', name, description),
                 type='directional', transform=dict(translation_meters=[0, 0, 0], rotation_xyzw=rotation),
                 color=dict(value=kelvin_to_linear_srgb(preset['temperature_kelvin']), encoding='linear-srgb'),
                 intensity=dict(value=preset['intensity_lux'], unit='lux'), casts_shadow=True)
    path = light['id'] + '.json'
    payload = canonical_bytes(light)
    reference = dict(id=light['id'], version=VERSION, path=path, kind='light3d',
                     sha256=hashlib.sha256(payload).hexdigest())
    rig = dict(**_common('lighting-rig3d', rig_id, name, description), lights=[reference])
    rig['dependencies'] = [reference]
    files = {path: payload, rig_id + '.json': canonical_bytes(rig)}
    registry = Registry(list(files.items()))
    return dict(schema_version=1, executed=False, preset=preset,
                rig=registry.reference(rig_id, VERSION), files=files)
