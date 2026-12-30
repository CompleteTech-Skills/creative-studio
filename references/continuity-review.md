# Continuity review status adapter

`scripts/continuity_review.py` is a read-only adapter over the existing
`production_workflow.review_status` receipt history. It reports whether each
requested continuity review dimension is still backed by the latest applicable
native production review. It does not append receipts, create an approval
store, or change registry promotion.

## Evidence supplied for a status query

Call `evaluate(root, target, scope, subject, dimensions)`. `target` identifies
the exact native production review target. `scope` and `subject` are validated
continuity fragments that bind the review to its continuity context. `dimensions`
is a mapping from requested dimension names to objects containing
`dependencies` and `inspected` lists. Each list uses versioned continuity
references in the form `{id, version, path, sha256, kind}`. Paths are portable
and project-relative.

The adapter checks continuity structures with the existing contracts and uses
the production review store as the decision authority. It derives reviewer
kind, verdict, receipt identity, and history order from the native record. A
caller-supplied reviewer label cannot turn an assistant or synthetic receipt
into a human review. The scope must identify the native project and target;
each requested dimension binds the subject and its versioned dependencies to
current native dependency bytes or evidence in that dimension's receipt.
Evidence methods remain separate from reviewer kind: an automated check is
reported as metric evidence, while assistant, synthetic, and human decisions
come from the native reviewer record.

## Status and staleness

For every requested dimension, the result includes a status and separately
lists `missing_evidence`, `changed_evidence`, `superseded_evidence`, and
`stale_dependencies`. It reopens supplied evidence using the existing bounded
reader and checks the actual bytes against expected hashes; a hash string by
itself is not evidence. The latest matching native decision takes precedence,
including a newer failed decision after an earlier pass. Superseded evidence
entries retain the prior receipt hash, verdict, path, byte hash, and method.
Reads use the continuity contracts' per-file reader and aggregate dependency
byte bound. Historical receipts remain unchanged.

Staleness applies only to dimensions that consume the changed, missing, or
superseded evidence. A changed visual asset can therefore make a visual review
stale while leaving an independent check current. The adapter only evaluates
the evidence and scope supplied with the query; it does not infer a pass from
file names, metadata, metrics, or caller assertions.

## Limits

This status query does not perform visual inspection, decide whether an asset
is artistically acceptable, authenticate a reviewer outside the native review
record, or grant production approval. A current human review means the native
record identifies a human reviewer and its evidence and dependencies remain
current; it is not a cryptographic identity service. Synthetic fixture
receipts remain synthetic. Missing or unverifiable evidence stays unresolved
until the relevant native evidence and review are supplied.
