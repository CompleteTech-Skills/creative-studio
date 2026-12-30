# Asset Library foundation (issue #138)

New libraries now use [durable canonical records and a rebuildable SQLite index](asset-library-storage.md).
The original SQLite-only foundation described below remains readable and can be
explicitly migrated without changing source bytes or immutable references.

This additive foundation follows the merged [baseline audit](asset-library-audit.md).
It supplies the canonical new library contract and real-file registration/resolution
facade. It does not complete #129 or #128, implement 3D import/technical validation
(#139/#140), or establish the later multi-scene rendering acceptance.

## Ownership and representation

`asset_library_contracts.py` defines the eleven version-1 conceptual schemas in
`profiles/asset-library-*.schema.json`: identity, version, file, dependency,
metadata, compatibility, preview, provenance, publication, annotations and exact
reference. `generate_asset_library_schemas.py --check` checks those definitions;
the schema drift test also runs through existing test discovery. Existing
schemas and native manifests are unchanged. Runtime validation uses the same
JSON Schema definitions, followed by semantic evidence/inventory/reference checks.
`asset_library_types.py` exposes `TypedDict` request/response records for all eleven
conceptual contracts, including optional evidence fields and explicit status enums.
Public registration, resolution, annotation and scene-reference methods use these
records in their annotations. A parity regression checks fields, required/optional
keys, literal values and nested provenance records against the canonical schemas.
It also checks the public return annotations, including the scene reference shape.
Registration accepts logical-path dictionaries with string paths, path-like objects
or a mix of both. Runtime admission still uses the schema and semantic validators,
and annotations grant no payload, geometry, licensing or review approval.

Timestamps are checked with a built-in RFC3339 spelling/calendar validator,
including standalone identity/provenance contracts, without optional format packages.
Canonical library encoding rejects unencodable escaped-surrogate text and other
unserializable dictionaries with a structured `LIBRARY_JSON` diagnostic, including
registration APIs; these failures leave stored versions and source bytes unchanged.
Unknown fields/versions, duplicate JSON keys, nonfinite numbers, excessive
nesting/manifest sizes, unsafe paths and invalid hashes fail with a `RigError`
containing a machine-readable `LIBRARY_*` diagnostic and affected field/path.

File contracts can retain format versions and bounded typed technical metadata.
Optional truthful source records retain the original filename, URI, acquisition
timestamp, author and known copyright holder. Providers can retain actual IDs and
bounded scalar/list generation parameters. Typed conversion and human/automated
edit histories retain exact input/output/evidence files and timestamps. Missing
historical fields stay absent; registration never invents them.

The existing `rig_errors` owner supplies bounded JSON decoding, canonical object
hashes and diagnostics. Optional NumPy, Blender and glTF tool imports are absent
from library discovery, registration and retrieval. JSON Schema validation uses
the already declared `jsonschema` dependency. `legacy_roundtrip` delegates profile,
cast, clip and rig document validation to their respective existing owners and
returns the original bytes. Clip document validation is structural: cast-bound
semantic evaluation remains `production_contracts.validate_clip`. Rig document
validation does not imply geometry, weights or deformation verification.

Library IDs use the established lowercase production identifier spelling and
exact `major.minor.patch` versions. Library identity is separate from IDs inside
native records: adapters do not rewrite valid uppercase/extended native rig IDs.
A version cannot change the stable library identity's namespace, owning library
or kind, or rewrite its original creation timestamp. `AssetRef` is `{id, version, sha256}`, with `sha256` the immutable manifest
object digest (excluding its own digest field). `scene_reference(ref, path)`
returns `{id, version, path, sha256, kind}` with a **file** digest and library
category kind; a scene consumer must map that category to its own typed asset
manifest kind. It must not equate those two digest or kind meanings.

## Storage and APIs

`AssetLibrary(new_directory, create=True)` creates one private SQLite database.
`AssetLibrary(existing_directory)` reopens it. No network or external service is
used. The database holds exact-byte SHA-256 blobs, immutable manifests and
separate mutable annotations. One SQLite transaction publishes all three or
rolls them all back; it does not coordinate an additional filesystem blob store.
Identical bytes share a blob while distinct manifests retain their own provenance.
The registry is the library authority, not a competing native rig or production
version authority. There is no separate search index in this slice.

The library and its outputs need a drive and system that can [publish without
replacing existing files or folders](atomic-publication.md). If the drive lacks
this support, choose a folder on another drive. If the system lacks it, changing
drives alone won't help.

Use local folders for the library, jobs folder and search index. SQLite requires
file locks that some network drives do not preserve. Windows device namespace
paths such as `\\?\` are rejected before creating a library. Share paths use
an empty-authority SQLite URI, but opening a real Windows share has not been
verified here. Search and managed index jobs are not part of this slice; their
owners must integrate the shared URI helper and verify existing shared indexes.

The asset search command proposed in #1216 is not available on this baseline.
The `SearchIndex` module (#501) and the managed asset operations and index-job
interface on which that command depends are absent. The existing SQLite storage
index is not the search index described by that proposal. Once those owners are
integrated, their maintainers can implement and test the read-only command against
the actual search and job contracts.

- `read_source_bytes(path, limit=64_MiB)` exposes the bounded no-follow source
  reader for integrations; limits must be positive finite integers no larger than 64 MiB. Mathematically
  whole JSON numbers such as `43.0` are accepted; booleans are rejected.
- `file_record(source, logical_path, role, required)` reads a bounded regular file,
  hashes its bytes and recognizes its header. Recognition does not decode geometry
  or certify format validity. Unsupported headers remain explicit binary payloads.
- `seal(manifest)` computes and validates the immutable manifest digest.
- `register(manifest, {logical_path: source_path})` re-reads every declared file,
  verifies size/hash/header, checks retained source/license/provider/permission
  evidence against exact inventory entries, verifies existing exact dependencies
  and their payload closure, then commits. Existing versions are preserved and
  duplicate publication fails. No provider or license receipt is manufactured.
- `resolve(ref)` verifies the manifest, every inventoried payload and exact
  dependency closure. No implicit `latest` or version range resolution exists.
- `read_file(ref, logical_path)` returns verified original bytes, without a
  filesystem export or an installation side effect.
- `annotations(ref)` and `update_annotations(ref, expected_revision=..., tags=...,
  favorite=..., note=...)` use compare-and-swap revisions. A stale writer fails;
  annotations cannot alter a version digest or source/provenance content.

Failures are `RigError` reports that never show a local path. A missing or
unreadable root reports `LIBRARY_ROOT` and an absent or unopenable database
reports `LIBRARY_DATABASE`, so callers no longer see `FileNotFoundError` or
`FileExistsError` when opening or creating a library. `LIBRARY_SOURCE` gives the
system's reason, and `asset` holds only the source file's own name when the path
can be converted. Logical file paths inside a version stay complete. Database
open and staged index SQLite failures report the SQLite error name when available,
without exposing the original SQLite diagnostic.

JSON Schema integer values retain their mathematical meaning: finite whole
floating spellings such as `43.0` are accepted for byte counts and revision
inputs. Only validated local I/O/CAS bounds are converted to Python integers;
immutable manifest spelling, canonical bytes, digests and original payloads
remain unchanged. The schema-version fields in `AssetVersion` and
`AssetAnnotations` are typed as `int | float` because both `1` and `1.0` represent
the same v1 constant. Runtime validation still requires that exact value.
Preview dimensions also retain their input spelling. Boolean, fractional,
nonfinite, negative and excessive values fail with structured diagnostics.

This initial strict store requires every inventoried file and exact dependency,
including entries marked optional. Later policy can distinguish optional loading
without claiming absent inventoried bytes are present. Limits are 64 MiB/file,
256 MiB/version, 1 MiB/manifest, 256 file/dependency entries, 4096 versions and
1 GiB unique library payload. SQLite rollback, duplicate-writer serialization,
restart and relocation are tested. Full storage lifecycle, crash injection,
project/shared-root precedence, migration, backups, indexing and GC remain
#141/#142; this slice supplies no destructive cleanup operation.

## Safety and evidence boundary

The owned private library directory is the write trust boundary: on POSIX it must
be owned by the current user and mode 0700, with a private regular database file.
Do not move or replace it during operations or grant another principal permission
to modify it. Windows callers must maintain equivalent private directory ACLs.
SQLite owns its transaction journals; external changes to its files are outside
that trust boundary. Existing source files are never modified or deleted.

Source reads reject symbolic links/reparse points and nonregular/empty files.
POSIX uses retained directory descriptors with no-follow traversal, preventing
ancestor swaps from redirecting reads. Windows verifies the normalized final
kernel-handle path before reading: canonical long source paths are required;
unverifiable/redirected paths fail closed. System temporary-directory aliases
should be resolved by the caller before selecting source paths. Local execution
covered Linux; Windows/macOS execution remains a CI gate, not an invented result.

Library metadata remains `unreviewed` in this foundation; native review bytes may
be retained without promoting them into a library review decision.

Publication state is deliberately `payload-verified`, with private/project-local
visibility and unevaluated/restricted distribution. Registration cannot produce
public publication, human approval or geometry-ready status. License evidence is
retained; its existence does not prove redistribution rights. Existing review
status inside imported documents remains its original, independently scoped
record. Preview schemas bind exact inventoried settings, camera and lighting files to
their declared hashes, leaving those native payloads under their existing owners.
Their source version must be an exact retained dependency or parent. This
foundation does not render previews or upgrade them into production approval.

## Reproduce the real-byte demonstration

From the repository with `requirements-delivery.txt` installed:

```bash
python scripts/generate_asset_library_schemas.py --check
python scripts/demonstrate_asset_library.py --destination NEW_PRIVATE_DIRECTORY
PYTHONPATH=scripts python -m unittest discover -s tests -p test_asset_library.py -v
PYTHONPATH=scripts python -m unittest discover -s tests -p test_rig_compatibility.py -v
```

Choose a destination that does not exist. If the command reports that the
destination is already in use, keep its contents and choose a different new
directory; the demonstration never clears or replaces a caller's directory. If
it cannot read the checked-in example manifest or payload, check that the
example files are present and readable, then restore or re-check out those
inputs before retrying. If registration succeeds but reopened-byte verification
fails, keep the library for inspection and rerun with a fresh destination after
checking the example files; the command exits with an error and does not print a
success receipt for unverified bytes.

The checked-in example contains an actual editable triangle OBJ and its explicit
engineering-fixture license text. It stores, reopens and retrieves those exact
bytes and checks the reopened payload hashes against the manifest before
reporting verification. The successful JSON shape and its fixture disclaimers
remain unchanged: geometry validation and production approval are false.
Observed source OBJ SHA-256:
`830e41de3e98d4841fcc666158ba5f55c2e542968e0dbb0c82a360909b992431`.
Observed manifest digest:
`197f615d708528669ae66912fa07709116822ceeb0ad2f5d79725d04bb0db5d0`.

## Acceptance traceability

| #138 requirement | Executed test/evidence |
| --- | --- |
| All conceptual schemas, strict versions/unknown keys and parity | `test_every_conceptual_contract_roundtrips_and_rejects_unknown_fields`, `test_schema_structural_parity_and_drift` |
| Real registration/retrieval, restart/relocation | `test_actual_geometry_registration_restart_relocation_and_exact_bytes`; real OBJ demonstration |
| Exact hashes, missing/corrupt data, inconsistent versions | `test_wrong_hash_missing_content_and_header_lie_leave_no_version`, `test_corrupt_deleted_payload_and_manifest_are_not_ready`, `test_immutable_versions_and_false_latest_are_rejected` |
| Independent mutable metadata and revision conflict | `test_annotation_cas_is_separate_and_concurrent_writers_cannot_lose_edits` |
| Provenance/license/inventory/path/finite/size validation | `test_semantic_negatives_paths_aliases_origin_inventory_evidence`, `test_symlink_source_database_and_replaced_root_fail_closed`, `test_replaced_private_root_is_rejected_before_storage_access`, `test_public_source_reader_rejects_invalid_bounds_and_nonregular_files`, `test_quota_failure_rolls_back_blobs_and_registration` |
| Dependency closure and concurrent publication | `test_exact_dependency_closure_is_verified_after_restart`, `test_duplicate_registration_writers_publish_exactly_one_version` |
| Review regressions: strict trailing-newline rejection, nonadjacent ancestor aliases, path schema parity, native configuration/source evidence and immutable creation time | `test_review_regression_trailing_newline_identifiers_and_digests_reject_registration`, `test_review_regression_nonadjacent_file_directory_alias_rejects_registration`, `test_review_regression_portable_paths_have_schema_runtime_parity`, `test_review_source_fields_and_preview_configs_retain_bound_native_data`, `test_original_creation_time_is_stable_across_versions` |
| Existing native owners and original bytes | `test_native_documents_use_original_owners_and_preserve_ids`, `test_legacy_profile_roundtrip_preserves_exact_bytes_and_2d_contract`; four existing rig compatibility cases |

The retained pre-integration focused result is 21 passes, zero failures/skips; the separate existing
compatibility suite passes four cases. After integrating the shared decoder
prerequisite (#205), the library consumer adds an escaped-surrogate/dictionary
encoding regression; all 22 focused cases passed on Python 3.12.15. After current-main integration,
two further regressions verify integral-float registration/reopen/raw-byte
preservation and rejected invalid numeric bounds; all 24 focused cases pass. The earlier
retained receipts remain attributed to their original source versions. A separate 60-case profiles, production
contracts and schema/legacy example suite passes with zero failures/skips. Exact
logs, runtime versions, source hashes and the demonstration report are retained in
[the validation receipt](../tests/results/asset-library-foundation-20261023/validation.json).
These results do not establish the whole
asset-library mission, Blender interoperability, browser inspection, geometric
validation, public distribution or human visual approval.
