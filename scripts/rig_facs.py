"""Read-only ARKit 52 facial channel coverage inspection."""
from __future__ import annotations

import re


# ARKit's canonical ordering is part of the report contract.
CHANNELS = (
    'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight',
    'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight', 'eyeBlinkLeft', 'eyeBlinkRight',
    'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight',
    'eyeLookOutLeft', 'eyeLookOutRight', 'eyeLookUpLeft', 'eyeLookUpRight',
    'eyeSquintLeft', 'eyeSquintRight', 'eyeWideLeft', 'eyeWideRight', 'jawForward',
    'jawLeft', 'jawOpen', 'jawRight', 'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight',
    'mouthFrownLeft', 'mouthFrownRight', 'mouthFunnel', 'mouthLeft', 'mouthLowerDownLeft',
    'mouthLowerDownRight', 'mouthPressLeft', 'mouthPressRight', 'mouthPucker',
    'mouthRight', 'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper',
    'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight',
    'mouthUpperUpLeft', 'mouthUpperUpRight', 'noseSneerLeft', 'noseSneerRight', 'tongueOut',
)

BILATERAL_PAIRS = (
    ('browDownLeft', 'browDownRight'), ('browOuterUpLeft', 'browOuterUpRight'),
    ('cheekSquintLeft', 'cheekSquintRight'), ('eyeBlinkLeft', 'eyeBlinkRight'),
    ('eyeLookDownLeft', 'eyeLookDownRight'), ('eyeLookInLeft', 'eyeLookInRight'),
    ('eyeLookOutLeft', 'eyeLookOutRight'), ('eyeLookUpLeft', 'eyeLookUpRight'),
    ('eyeSquintLeft', 'eyeSquintRight'), ('eyeWideLeft', 'eyeWideRight'),
    ('mouthDimpleLeft', 'mouthDimpleRight'), ('mouthFrownLeft', 'mouthFrownRight'),
    ('mouthLowerDownLeft', 'mouthLowerDownRight'), ('mouthPressLeft', 'mouthPressRight'),
    ('mouthSmileLeft', 'mouthSmileRight'), ('mouthStretchLeft', 'mouthStretchRight'),
    ('mouthUpperUpLeft', 'mouthUpperUpRight'), ('noseSneerLeft', 'noseSneerRight'),
)
CHANNEL_RANGES = {name: (0.0, 1.0) for name in CHANNELS}


def _norm(value: str) -> str:
    return re.sub(r'[^a-z0-9]', '', str(value).lower())


_CANONICAL_BY_NORMALIZED = {_norm(name): name for name in CHANNELS}

# Semantic names used by rig_facial.EXPRESSION_ALIASES do not all normalize
# to an ARKit channel. Keep their coverage meaning explicit here.
_SEMANTIC_CHANNELS = {
    'blink': ('eyeBlinkLeft', 'eyeBlinkRight'),
    'winkleft': ('eyeBlinkLeft',),
    'winkright': ('eyeBlinkRight',),
    'browraise': ('browInnerUp',),
    'browlower': ('browDownLeft', 'browDownRight'),
    'squint': ('eyeSquintLeft', 'eyeSquintRight'),
    'jawopen': ('jawOpen',),
    'jawclose': ('mouthClose',),
    'mouthcornerleft': ('mouthSmileLeft',),
    'mouthcornerright': ('mouthSmileRight',),
    'smile': ('mouthSmileLeft', 'mouthSmileRight'),
    'sadness': ('mouthFrownLeft', 'mouthFrownRight'),
}


def normalize_channel(name: str) -> str | None:
    """Return a canonical channel for punctuation/case/side aliases, else None."""
    normalized = _norm(name)
    # Common compact side spellings: eye_blink_l, blink.L, and blinkLeft.
    aliases = {
        'eyeblinkl': 'eyeBlinkLeft', 'eyeblinkr': 'eyeBlinkRight',
        'blinkl': 'eyeBlinkLeft', 'blinkr': 'eyeBlinkRight',
        'blinkleft': 'eyeBlinkLeft', 'blinkright': 'eyeBlinkRight',
        'eyeblinkleft': 'eyeBlinkLeft', 'eyeblinkright': 'eyeBlinkRight',
    }
    return _CANONICAL_BY_NORMALIZED.get(normalized, aliases.get(normalized))


def _semantic_channels(semantic: str) -> tuple[str, ...]:
    return _SEMANTIC_CHANNELS.get(_norm(semantic), (normalize_channel(semantic),))


def _jaw_available(rig):
    skeleton = rig.manifest.get('skeleton') or {}
    return any(bone.get('role') == 'jaw' or bone.get('id', '').lower() == 'jaw'
               for bone in skeleton.get('bones', []))


def inspect_facial_coverage(rig):
    """Inventory FACS coverage without changing the rig or authored controls."""
    from rig_facial import expression_catalog, VISEMES

    catalog = expression_catalog(rig)
    meshes = sorted(rig.geometry.meshes, key=lambda mesh: str(mesh.id))
    targets = []
    for mesh in meshes:
        for morph in sorted(mesh.morphs):
            targets.append((str(mesh.id), str(morph), f'{mesh.id}::{morph}'))

    # Gather candidates from concrete morph names, catalogued semantic controls,
    # and authored expression labels/targets. Preserve mesh qualification.
    candidates = {channel: set() for channel in CHANNELS}
    target_by_norm = {}
    for mesh_id, morph, qualified in targets:
        target_by_norm.setdefault(_norm(morph), set()).add(qualified)
        channel = normalize_channel(morph)
        if channel:
            candidates[channel].add(qualified)

    for semantic, item in catalog.get('availability', {}).items():
        channels = _semantic_channels(semantic)
        if item.get('status') == 'available':
            raw = item.get('control')
            for mesh_id, morph, qualified in targets:
                if morph == raw:
                    for channel in channels:
                        if channel:
                            candidates[channel].add(qualified)

    expressions = rig.manifest.get('facial', {}).get('expressions', {})
    for label, expression in sorted(expressions.items()):
        channels = _semantic_channels(label)
        channels = tuple(channel for channel in channels if channel)
        if not channels:
            continue
        morphs = expression.get('morphs', {})
        for target in morphs:
            if '::' in target:
                mesh_id, morph = target.split('::', 1)
                matches = {
                    qualified for mid, name, qualified in targets
                    if mid == mesh_id and name == morph
                }
            else:
                morph = target
                matches = target_by_norm.get(_norm(target), set())
            channel = normalize_channel(morph)
            for qualified in matches:
                if channel in channels:
                    candidates[channel].add(qualified)
                elif len(channels) == 1 and len(morphs) == 1:
                    candidates[channels[0]].add(qualified)

    mapped, missing, ambiguous = [], [], []
    used = set()
    for channel in CHANNELS:
        choices = sorted(candidates[channel])
        if len(choices) == 1:
            mapped.append({'channel': channel, 'target': choices[0], 'range': [0.0, 1.0]})
            used.add(choices[0])
        elif len(choices) > 1:
            ambiguous.append({'channel': channel, 'targets': choices, 'range': [0.0, 1.0]})
            used.update(choices)
        else:
            missing.append(channel)

    visemes = []
    for label in VISEMES:
        found = []
        for mesh_id, morph, qualified in targets:
            if _norm(morph) in {_norm(label), _norm('viseme_' + label), _norm('vrc.v_' + label)}:
                found.append(qualified)
        visemes.append({'label': label, 'targets': sorted(found), 'status': 'available' if found else 'missing'})
    used_targets = {target for item in visemes for target in item['targets']} | used
    return {
        'channels': list(CHANNELS),
        'ranges': {name: [0.0, 1.0] for name in CHANNELS},
        'bilateral_pairs': [list(pair) for pair in BILATERAL_PAIRS],
        'mapped': mapped,
        'missing': missing,
        'ambiguous': ambiguous,
        'unused_targets': sorted(qualified for _, _, qualified in targets if qualified not in used_targets),
        'visemes': visemes,
        'jaw_bone_available': _jaw_available(rig),
        'read_only': True,
    }
