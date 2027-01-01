# Direct GLB geometry inspection owner

This opt-in continuity owner makes read-only geometry inspection available for
a self-contained GLB before a saved rig exists. It delegates parsing and
measurement to `continuity_inspection.inspect_asset`; it does not add a parser,
discover assets, create a rig, render, or approve artwork. The owner accepts one
pinned GLB source and refuses external buffers or images. Embed the complete
asset in the GLB before registering it. The shared admission pointer schema
currently limits `kind` to identifiers without `/`, so the exact GLB bytes use
`hatch-3d-rig` as the admission pointer kind. The receipt records its media
type as `model/gltf-binary`.

## Host registration

The trusted host chooses the project root, existing evidence directory, asset
rights, owner allowlist, and reservation ceilings. Capture the source pointer
after the GLB is in place. Constructing the owner performs a real, source-bound
probe and records bounded evidence. Admission repeats the inspection inside
the reservation, then verifies the original source pointer again. Keep the
project root and its ancestors stable for the duration of admission.

```python
from continuity_capabilities import Admission, Policy
from continuity_glb_owner import GLBOwner

root = project_root
owner = GLBOwner(root, 'assets/character.glb', 'evidence')
source = owner.bound

policy = Policy(
    asset_rights=True,
    allowed_owners=frozenset({'hatch-rig'}),
    max_memory_bytes=256 * 1024 * 1024,
    max_disk_bytes=4 * 1024 * 1024,
    max_cpu_seconds=30,
)
admission = Admission(root, policy=policy, owners=[owner])

request = {
    'schema_version': '1.0.0',
    'kind': 'continuity-capability-request',
    'request_id': 'character-preflight',
    'project_revision': project_revision_pointer,
    'checks': [{
        'id': 'inspect-character-glb',
        'capability': 'geometry-inspection',
        'schema_version': '1.0.0',
        'inputs': [source],
        'input_types': ['model-gltf-binary'],
        'output_types': ['native-inspection'],
        'resources': {
            'memory_bytes': 256 * 1024 * 1024,
            'disk_bytes': 4 * 1024 * 1024,
            'cpu_seconds': 30,
            'gpu_bytes': 0,
            'concurrency': 1,
        },
        'required_fields': ['geometry'],
        'allow_fallback': True,
        'gpu_required': False,
        'needs_visual_approval': False,
    }],
}
result = admission.run(request)
```

`source` must be the exact pointer exposed by `owner.bound` for the original
GLB; do not replace it with a copied or normalized model pointer.
The project revision pointer must also resolve under `root`. The request does
not authorize access to external files or change the host's rights or resource
policy.

## Evidence and limits

The probe and each admitted execution use the GLB inspection limits exposed by
`continuity_inspection` and further restrict memory to the reservation. The
inspection path requires one source file with embedded data; external URI
dependencies are refused. The native inspector's caps include source and
dependency bytes, vertex and triangle counts, bones, influences, morphs, clips,
keyframes, and memory. The owner holds no saved-rig lock because no rig is
created or loaded.

Evidence binds the source pointer, measured inspection receipt, implementation
and contract versions, and bounded execution evidence. Geometry, supported
materials, skins, and morph observations are verified only to the extent
reported by the inspection receipt. Material coverage can be partial when
material extensions or semantics are unsupported; partial coverage must stay
partial and cannot establish full material identity. Source hierarchy,
unsupported animation channels, and other fields outside the receipt remain
unverified. The result does not establish semantic equivalence, playback,
visual quality, or visual approval.

For the complete receipt fields, units, and material-coverage rules, see
[`continuity-inspection.md`](continuity-inspection.md). Admission's common
integrity, expiry, evidence, and resource rules are described in
[`continuity-capability-admission.md`](continuity-capability-admission.md).
