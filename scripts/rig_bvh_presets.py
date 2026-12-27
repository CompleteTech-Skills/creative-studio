"""Resolve known mocap joint names to native humanoid anatomical roles.

The result maps original names to roles, not bone indices. Ambiguous roles are
withheld, and missing_roles includes both absent and ambiguous template roles.
This module does not parse motion or calibrate a retarget profile.
"""
from __future__ import annotations

import json
from pathlib import Path
import re


def normalize_name(name: str) -> str:
    """Fold case and remove the known Mixamo namespace, retaining side text."""
    name = name.strip().casefold()
    return re.sub(r'^mixamorig(?:\d+)?[:_]?','', name)


def _template_roles() -> set[str]:
    templates = Path(__file__).resolve().parents[1] / 'rig-templates'
    roles = set()
    for name in ('custom', 'humanoid'):
        with (templates / (name + '.json')).open(encoding='utf-8') as stream:
            roles.update(bone['role'] for bone in json.load(stream)['bones'])
    return roles


def _vendor_table(central, limbs, fingers=False, short_sides=False):
    table = dict(central)
    for side in ('left', 'right'):
        for bone, role in limbs.items():
            table[side + bone] = role + '.' + side
            if short_sides:
                table[side[0] + bone] = role + '.' + side
        if fingers:
            for vendor, role in (('thumb', 'thumb'), ('index', 'index'),
                                 ('middle', 'middle'), ('ring', 'ring'), ('pinky', 'pinky')):
                for number in range(1, 4):
                    table[side + 'hand' + vendor + str(number)] = f'{role}.{number}.{side}'
    return table


_MIXAMO_LIMBS = {'shoulder': 'clavicle', 'arm': 'upper-arm', 'forearm': 'forearm',
                 'hand': 'hand', 'upleg': 'thigh', 'leg': 'shin',
                 'foot': 'foot', 'toebase': 'toe'}
_ROKOKO_LIMBS = {'shoulder': 'clavicle', 'upperarm': 'upper-arm', 'lowerarm': 'forearm',
                 'hand': 'hand', 'upperleg': 'thigh', 'lowerleg': 'shin',
                 'foot': 'foot', 'toe': 'toe'}
_CMU_LIMBS = {'clavicle': 'clavicle', 'humerus': 'upper-arm', 'radius': 'forearm',
              'hand': 'hand', 'femur': 'thigh', 'tibia': 'shin',
              'foot': 'foot', 'toes': 'toe'}

PRESETS = {
    'mixamo': _vendor_table({'hips': 'pelvis', 'spine': 'spine', 'spine1': 'chest',
                             'neck': 'neck', 'head': 'head'}, _MIXAMO_LIMBS, True),
    'cmu_mocap': _vendor_table({'hips': 'pelvis', 'lowerback': 'spine', 'upperback': 'chest',
                                'lowerneck': 'neck', 'head': 'head'}, _CMU_LIMBS, short_sides=True),
    'rokoko': _vendor_table({'hips': 'pelvis', 'spine': 'spine', 'chest': 'chest',
                             'neck': 'neck', 'head': 'head'}, _ROKOKO_LIMBS),
    'rig_humanoid': {role.casefold(): role for role in _template_roles()},
}


def resolve_bones(names, preset: str) -> dict:
    """Return mapping, ambiguous_roles, missing_roles and unmapped for names.

    Repeated entries and different aliases for the same role are ambiguous even
    when their original strings are equal. No input-order tie-breaking occurs.
    """
    if preset not in PRESETS:
        raise ValueError('Unknown bone preset: ' + str(preset))
    roles = _template_roles()
    table = PRESETS[preset]
    invalid = set(table.values()) - roles
    if invalid:
        raise ValueError('Preset refers to unavailable template roles: ' + ', '.join(sorted(invalid)))
    candidates = {}
    unmapped = []
    for name in names:
        role = table.get(normalize_name(name))
        if role is None:
            unmapped.append(name)
        else:
            candidates.setdefault(role, []).append(name)
    ambiguous = {role: entries for role, entries in candidates.items() if len(entries) > 1}
    mapping = {entries[0]: role for role, entries in candidates.items() if len(entries) == 1}
    return {'mapping': mapping, 'ambiguous_roles': ambiguous,
            'missing_roles': sorted(roles - set(mapping.values())), 'unmapped': unmapped}
