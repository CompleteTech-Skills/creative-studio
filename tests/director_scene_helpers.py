"""Edits to staged Director test rigs."""
from rig_errors import atomic_json, read_json, sha256


def change_rig_provenance(root, **changes):
    """Keep both local records and the identity hash consistent."""
    identity = root / 'identity.json'
    atomic_json(identity, dict(read_json(identity), **changes))
    manifest = read_json(root / 'rig.json')
    # Artwork approval belongs only to the character identity.
    manifest['source'].update({k: v for k, v in changes.items() if k != 'approved_artwork'})
    manifest['character']['identity_sha256'] = sha256(identity)
    atomic_json(root / 'rig.json', manifest)


def pin_fingers_to_pelvis(root):
    from rig_jobs import save_rig
    from rig_models import load_rig
    from rig_skinning import edit_weights

    rig = load_rig(root)
    for name, skin in rig.weights.items():
        if name.startswith('finger-') and name.endswith('-right'):
            rig.weights[name] = edit_weights(skin, {v: {'pelvis': 1.} for v in range(len(skin.weights))})
    save_rig(rig)
    return load_rig(root)
