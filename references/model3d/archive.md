# Pack a validated Model3D asset

`model3d_archive.py` packs one existing local asset and its declared
transitive payload closure into a reproducible ZIP. It does not restore an
archive, run a provider job, or create a general project archive.

From the repository root, with an existing asset at `assets/robotic.json` and
the Model3D dependencies installed, run:

```sh
python scripts/model3d_archive.py \
  --root . \
  --manifest assets/robotic.json \
  --destination assets/robotic-1.0.0.zip
```

The manifest must be inside the selected root. The destination must be a new
file. The command validates the complete asset and dependency closure with
`model3d_validation`, stages only the verified inventory under its portable
relative names, and packs those files with `reproducible_archive`. It checks
the ZIP's actual members, sizes and SHA-256 digests against the expected
inventory before publishing the archive exclusively. Unrelated sibling files
are not included. Repeating the operation with the same inputs and fixed
`SOURCE_DATE_EPOCH` produces identical ZIP bytes.

On success, the command prints a `model3d-archive` record. It identifies the
exact source asset revision, archive digest and complete transitive inventory.
Existing provenance and review evidence are retained as references; packing
does not grant approval. The record describes a created archive and does not
claim that restoration has been tested. Validation also does not establish
visual review, production approval, provider execution or native restoration.

The Python entry point is available as `pack_asset()` from
`scripts/model3d_archive.py` when `scripts` is on the module search path. The
CLI and function use the same validation and publication path. Validation,
inventory or resource-budget failures leave the destination unpublished, and
an occupied destination is not replaced.
