# Asset Library dependency reports

`dependency_report(library, reference, *, limit=...)` provides a read-only view
of the exact references recorded in an `AssetLibrary`. It uses the bounded,
stable inventory and inspects versions without resolving a newer version. The
requested reference identifies the exact root of the forward closure. The
report returns `declared_edges`, `reachable`, `consumers`, `missing_paths`,
`cycles`, `conflicts`, `complete`, `incomplete_reasons`, `missing_manifests`
and `payload_missing`.

## Reading a report

The graph is keyed by exact asset ID, version and manifest digest. Two versions
of one asset are separate nodes; a consumer pinned to one version is not
silently moved to another. `declared_edges` preserves each manifest's target
reference and declared purpose, origin, relationship and required status.
`reachable` contains computed forward reachability from the requested root;
computed reachability does not replace or annotate the declared edges.

`consumers` reports direct and transitive reverse consumers found in the
inventory. A shared dependency can show multiple paths through a diamond while
retaining each original edge. `missing_paths` gives paths from the requested
root to unavailable exact inputs, with either missing logical file names or a
`manifest-unavailable` reason. `payload_missing` groups missing files by exact
version, and `missing_manifests` lists unavailable exact targets. `cycles` and `conflicts` report malformed
cycles and conflicting pins deterministically; the report does not rewrite
manifests or choose a winning pin. Nodes, edges, paths and findings use stable
exact-reference ordering, so repeated reports over the same snapshot have the
same ordering.

## Limits and authority

This is a snapshot of the versions returned by `list_references` and inspected
while the report is built. Concurrent registration can make a later report
differ. The bounded scan may be incomplete when the reference or graph limit is
reached, or when an exact target cannot be inspected. `complete` and
`incomplete_reasons` make that visible; incomplete results cannot prove that no
consumer, cycle or missing input exists.

The report is an inventory aid, not an admission check. Existing `resolve()`
and payload verification remain authoritative for actual use. A report never
substitutes a newer revision, repairs a missing payload, or establishes
compatibility, review, licensing, production readiness or approval. No
persistent dependency index is added; the graph is computed from existing
immutable manifests on demand.
