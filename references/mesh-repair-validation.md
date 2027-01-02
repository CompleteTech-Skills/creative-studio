# Mesh repair report validation

`scripts/mesh_repair.py validate --file REPORT` validates a
`mesh-repair-report` v1 document and, when `spec` is present and not `null`,
checks that the report's recorded claims are consistent with the referenced
`mesh-repair-spec`.

## What full validation checks

Without `--structural-only` (and when calling `validate_report(..., verify_bytes=True)`):

1. **Report structure and bounds.** The report must match
   `mesh-repair-report.schema.json` (no unknown fields, duplicate JSON keys,
   non-finite numbers, or oversized JSON metadata).
2. **Referenced mesh identity.** `mesh` must use a canonical portable relative
   path, and the referenced regular file (without symlinks) must match the
   declared byte count and SHA-256.
3. **Single-read bounded spec verification.** When `spec` is not `null`, the
   referenced regular file is opened once, bounded by `MAX_JSON_BYTES`, and its
   exact verified bytes (matching both `spec.bytes` and `spec.sha256`) are
   captured and decoded directly. It is not re-opened for parsing.
4. **Valid repair spec.** The decoded document must be a JSON object with
   `kind: "mesh-repair-spec"` and pass `validate_spec(..., verify_bytes=False)`
   (schema, metadata size, operation sequence rules, voxel grid budget product,
   and portable path syntax). Failures point under `/spec`.
5. **Operation order and completion claims.**
   - Unless `status` is `"failed"`, a report referencing a spec must include
     `operations` with the exact same operation types, in the same order, as
     the spec's `operations`, and every recorded operation must have
     `status: "completed"`.
   - When `status` is `"failed"`, recorded operations (if present) must still
     match the spec's operation types in order up to the recorded prefix and
     may not record extra operations.
6. **Output vertex and triangle limits.**
   - Unless `status` is `"failed"`, `post.vertices` and `post.triangles` must be
     reported integers within `spec.budgets.max_vertices` and
     `spec.budgets.max_triangles` respectively. Exact equality with a limit
     passes; exceeding a limit fails with exit status 2 at `/post/vertices` or
     `/post/triangles`.
   - Unavailable evidence (`null` or omitted) is **not** treated as a measured
     zero (`0`). On a non-failed report referencing a spec, missing or `null`
     `post.vertices` or `post.triangles` fails with
     `MESH_REPAIR_EVIDENCE_MISSING`.

With `--structural-only` (or `verify_bytes=False`), only reference path shapes
are checked; referenced mesh and spec files are not opened, and report-to-spec
consistency checks do not run.

## Errors and exit status

Disagreements return exit status `2` with a JSON error payload on `stderr`
containing `code`, `message`, and a JSON Pointer-style `asset` location (for
example `/spec`, `/spec/operations/1/type`, `/operations/0/type`,
`/operations/1/status`, `/post/vertices`, or `/post/triangles`).

## What this check does not establish

This check establishes only internal consistency between a report and the
exact verified bytes of the repair spec it names. It does **not**:

- independently decode or measure the source or output mesh geometry;
- verify that reported vertex, triangle, topology, or volume-delta numbers
  match actual mesh bytes;
- prove that any listed repair operation was actually executed;
- execute repairs or register the schemas in the central Model3D registry.

For the broader contract overview, see
[Model3D contracts](model3d-contracts.md).
