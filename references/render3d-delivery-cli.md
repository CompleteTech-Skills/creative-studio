# Render3D delivery commands

`scripts/render3d.py` exposes independent verification and portable delivery
operations. They inspect existing files; they do not start a renderer, submit a
job, or create queue operations.

## Verify a result

```bash
python scripts/render3d.py verify-result --request request.json --result result.json --delivery delivery --snapshot snapshot --expected-backend backend.json
```

The request and result are JSON documents. `--delivery` is the directory
containing the delivered frames and passes. `--snapshot` names the frozen source
directory used to bind the result to its source. The expected backend document
is the supervisor-observed backend identity; it is supplied explicitly so a
worker's own success record cannot establish its execution identity. This
command calls the independent `verify_result` operation, including its decoded
image and source checks. It does not execute the recorded renderer.

## Archive and restore

```bash
python scripts/render3d.py archive --delivery delivery --destination delivery.zip --request request.json --snapshot snapshot
python scripts/render3d.py restore --archive delivery.zip --destination restored-delivery
```

The archive destination is a new ZIP path. The request and snapshot are
optional when the delivery already contains the complete request and source
snapshot. Restoration requires a new directory destination. The archive and
restore operations delegate to `archive_render` and `restore_render`, retaining
their inventory, image verification, source validation, and exclusive
publication rules. Existing destinations are not replaced.

## Output and validation boundary

Commands print structured JSON on success and failure. Successful operations
report `status: "passed"`. A successful contract validation reports
`evidence: "contract-only"`: it checks the document's shape and semantics, but
does not open or decode image payloads. Result verification reports the outcome
of the independent payload and source checks. Archive and restore reports
include the operation's receipt and verification details. Errors use the
Render3D error report structure and exit with status 2, so scripts can consume
the JSON without parsing exception text.

The existing `validate`, `snapshot-rig`, `snapshot-scene`, `verify-snapshot`,
and `frame` commands remain available. See [Render3D verification](render3d-verification.md)
and [portable delivery rules](render3d-archives.md) for the verification and
publication contracts.
