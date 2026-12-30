# Offline asset-library payload recovery rehearsal

Run the disposable recovery exercise with:

```sh
PYTHONPATH=scripts:tests python scripts/demonstrate_asset_recovery.py --destination output/asset-recovery-demo
```

The destination must not already exist. The command generates the Aster and Moss
rigged robot fixtures, laboratory and access key through
`director_assets.build_assets`, then uses `AssetLibrary.backup()` to publish a
relocated library. It reopens that backup independently and compares exact
asset references, sealed manifests, and the SHA-256 and byte count of every
registered payload. It decodes each rigged GLB and checks its joints, geometry,
vertex joint attributes, and skin weights.

The exercise uses fresh disposable directories. It preserves a source snapshot
for comparison, and uses a separate disposable library for the failure and
recovery steps. In that copy it removes the required rigged-GLB payload from
the SQLite index projection while retaining canonical immutable bytes, confirms
verified resolution fails for that asset, and confirms unrelated assets remain
readable. It then proves incorrect bytes are rejected
and passes the retained original bytes to `recover_blob()` with the exact
expected digest and size. The restored copy must match the original manifest
and payload measurements. An occupied destination is tested for refusal and
preservation; the existing directory is never overwritten.

The output directory contains a machine-readable `report.json` with the
exercise outcomes, affected asset references, repository-relative artifact
paths, payload measurements and GLB inspection results. A successful report
records the backup/reopen comparison, isolated missing-payload failure,
unrelated-asset readability, wrong-byte refusal, exact-byte recovery, source
preservation, and occupied-destination refusal. Temporary directory names and
absolute machine paths are not evidence and are not included in the report.

All generated content is deterministic procedural engineering fixture data.
The asset manifests retain fixture provenance and `unreviewed` status; the
exercise does not grant artistic or production approval. It demonstrates
portable library backup and missing index-payload recovery with the library's
existing APIs. It does not demonstrate package import, scene construction or
rendering, and final acceptance remains open for those steps and human review.

The focused exercise is also covered by the Director asset tests:

```sh
PYTHONPATH=scripts:tests python -m unittest test_rig_director_assets -v
```

For the storage contracts and their existing recovery coverage, see
[durable asset storage and recovery](asset-library-storage.md). For the source
fixtures and their existing rig and geometry evidence, see
[procedural Director assets](director-assets.md).
