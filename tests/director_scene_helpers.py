"""Edits to staged Director test rigs."""
from rig_errors import atomic_json, read_json, sha256


def change_rig_provenance(root, **changes):
    """Keep both local records and the identity hash consistent."""
    identity = root / 'identity.json'
    atomic_json(identity, dict(read_json(identity), **changes))
    manifest = read_json(root / 'rig.json')
    manifest['source'].update(changes)
    manifest['character']['identity_sha256'] = sha256(identity)
    atomic_json(root / 'rig.json', manifest)
