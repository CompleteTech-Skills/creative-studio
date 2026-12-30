"""Edits to staged Director test rigs."""
from rig_errors import atomic_json, read_json, sha256


def change_rig_provenance(root, **changes):
    """Keep the native rig internally consistent so Director checks its provenance."""
    identity = root / 'identity.json'
    atomic_json(identity, dict(read_json(identity), **changes))
    manifest = read_json(root / 'rig.json')
    if changes.get('fixture') is False:
        from rig_models import load_geometry, save_geometry

        geometry = load_geometry(root, manifest['geometry'], manifest['limits'])
        for mesh in geometry.meshes:
            mesh.fixture = False
        manifest['geometry']['data'] = save_geometry(root, geometry, manifest['limits'])['data']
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
