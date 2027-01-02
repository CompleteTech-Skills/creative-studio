# Village courtyard prefab revision example

`scripts/demonstrate_scene3d_village.py` builds the existing procedural
`village` template as actual editable mesh nodes, then exercises nested,
versioned prefab instances across a saved project revision. The outer courtyard
assembly contains the village and a shared versioned prop assembly. Two outer
instances have separate scoped node identities; one receives a local override.
The example snapshots the project, reopens it from a relocated directory, and
upgrades only the selected instance to the next prop assembly version. Its
receipt records pinned references, expanded transforms, and content hashes
before and after the edit.

Run the demonstration with Python's Scene3D test dependencies installed:

```bash
python -m pip install -r requirements-rig-test.txt
python scripts/demonstrate_scene3d_village.py --destination NEW_DESTINATION
PYTHONPATH=scripts:tests python -m unittest discover -s tests -p 'test_rig_scene3d_village.py' -v
```

`NEW_DESTINATION` must not already exist. The example keeps generated project
revisions and mesh payloads inside that directory; the contract tests use
temporary directories and remove them automatically. It does not call Blender,
another renderer, or a service. It demonstrates geometry generation, graph and
prefab editing, snapshot relocation/reopen, and conflict handling through the
existing offline APIs. It does not satisfy the four-scene or full Scene3D
acceptance workflow, and it does not establish visual review or production
approval.
