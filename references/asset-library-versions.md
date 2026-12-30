# Exact asset version history, local promotion and collections

Use `AssetVersions` with the canonical `AssetLibrary`. Use `versions.create()` for
checked creation. Direct `AssetLibrary.register()` bypasses lifecycle checks.
Each reference carries the asset ID, exact version and SHA-256 of its manifest.

```python
from asset_library import AssetLibrary
from asset_library_versions import AssetVersions

library = AssetLibrary(private_root)
versions = AssetVersions(library)
history = versions.history(asset_id)
changes = versions.compare(previous_reference, candidate_reference)
plan = versions.promotion_plan(candidate_reference, consumers=consumers)
if plan["compatible"]:
    event = versions.promote(
        candidate_reference, expected_revision=plan["expected_revision"],
        consumers=consumers,
    )
```

`history()` lists registered references in numeric version order. `state()`
returns the current lifecycle revision, promoted reference, deprecated
references and replayed decisions for an ID. Replay checks each distinct exact
reference against its canonical manifest. `compare()` verifies both exact
references and the canonical payload and dependency closure before reporting
changes in file hashes, lengths, roles, required status and declared
compatibility. The stable identity must match.

Comparison uses the manifest contract's numeric `major.minor.patch` form. A major
increment covers changes to coordinate system, unit scale, rig or skeleton
signatures, lost capabilities or removal of a required file from the required
inventory. Added capabilities require a minor increment. Other inventory changes
require at least a patch increment. The report includes the minimum and actual
increment and whether the version labels satisfy the policy. The comparison is
advisory for local selection of registered assets.

A promotion plan identifies the previous exact reference, observed revision,
affected consumers and invalidated binding, preview and render work. Each optional
consumer mapping supplies an `id` and explicit `requirements` using compatibility
keys. Required lists must be subsets of declared capabilities. Scalars must match.
Promotion rechecks those requirements and commits through the registry's
revision-checked event append. Selection leaves review, licensing and
distribution decisions with their existing owners.

`rollback(asset_id, expected_revision=..., consumers=...)` restores the most
recent different, retained, non-deprecated prior selection. It uses the revision
observed while finding that prior selection. `deprecate(reference,
expected_revision=..., reason=...)` excludes the version from later selection
while retaining its exact payload and history. Select a replacement before
deprecating the current version.

Legacy SQLite-only roots support registration, history, comparison and planning.
The canonical owner requires durable storage for lifecycle writes. See
[durable storage and recovery](asset-library-storage.md) for explicit upgrade and
recovery. If an interruption leaves an event committed only in durable history,
recover through the canonical owner and reload the observed revision before
retrying.

Collections are mutable metadata for one exact version. Use
`versions.collections(reference)` to read `{revision, collections}` and
`versions.set_collections(reference, expected_revision=revision, collections=[...])`
to append a replacement. Names are unique canonical identifiers, sorted for
storage, with at most 128 entries. Empty lists clear membership. Writes require
the observed revision; a concurrent winner makes stale writes fail at the
canonical event append. Reopening and index recovery replay the durable stream.
Malformed documents, mismatched exact references and invalid names fail closed.

Collection streams are separate from local selection and the existing
`AssetLibrary.annotations/update_annotations` owner for tags, favorites and notes.
They preserve published manifests and payloads. The optional collection adapter
for offline search can use this owner directly; callers still rebuild derived
indexes after metadata changes.

## Creating versions

Use `versions.create(manifest, sources, previous=reference)` for checked
creation. Omit `previous` only for a new identity. Creation enforces the
version increment described above and retains the exact parent, stable
identity, author and license of the chosen parent. Every explicit fixture
parent requires a fixture child. Comparison covers the file fields and
compatibility declarations listed above. It does not assess geometry,
dependency changes, MIME types, file formats outside the compatibility
declaration or artistic suitability.

Creation checks the interface against lower releases and rejects new gaps
with higher releases in the same major line. For example, a backport to
1.0.1 can add a file absent from 1.1.0 if the file is optional. A backport
can keep an existing gap between its parent and a higher direct registration.

Every numerically lower version contributes restrictions, fixture status,
allowed-use limits, permission evidence and license evidence. Source records
follow matching file digests through renames, including conflicting credits.
Replacement bytes can have new records. A restriction or credit first recorded
in 1.1.0 does not apply retroactively to 1.0.1, even when copying bytes from
1.1.0. Check rights separately before copying. Use a new identity for a
separately authorized change of attribution, license or broader uses.

Creation passes the observed identity history to
`AssetLibrary.register` as `expected_identity_refs`. The registry compares
the snapshot under its writer lock, so a concurrent registration invalidates
the attempt. Reload the history before retrying.

## Named libraries and project bindings

`ScopedResolver` takes an ordered list of explicitly named stores. The first
store containing an identity shadows later stores. A missing default or broken
exact reference fails there. If the version index and durable history disagree
for that identity, run `recover()` before retrying selection.
`select` returns a library name and an exact
reference. `bind` persists the pair in a configured project store using the
observed revision. Deprecation blocks explicit selection and new bindings
in that library. `load` still opens existing pins after deprecation or a
change of default.
Reopen a relocated store under the same name to keep bindings intact.
Each write appends one slot change. `bindings(project_id)` replays earlier
snapshots and subsequent changes, up to 1,024 distinct slots and 4,096
events per project. Replacing a slot costs one event. Project, library and
slot names use canonical identifiers of at most 64 characters.

### Project change feed

`asset_library_notices.project_notices(resolver, project_id, observation=None)`
compares the current exact bindings and lifecycle histories with a caller-held
observation. It is local and read-only: it does not change project bindings or
consume lifecycle events. The first call establishes a baseline for existing
pins. Later calls report binding changes and removals, and lifecycle promotions,
rollbacks and deprecations since each unchanged pin's observed lifecycle
revision. A shared lifecycle event is grouped once with every affected slot;
`deprecated_slots` identifies slots whose exact pin is the deprecated reference.
A changed or newly seen binding starts observing at the lifecycle revision found
on that call.

The returned object has `changes`, `unresolved` and `observation` fields. Keep
and pass the observation back on the next call. It is JSON-compatible and
contains a schema version, project ID, binding revision, and per-slot exact
library/reference plus lifecycle revision. It is limited to 1 MiB and the
existing 1,024-slot bound. Missing pinned libraries, unavailable or corrupt
exact payloads, and a higher-precedence scope that shadows a pin appear in
`unresolved` with the slot, exact reference and reason. Unresolved slots retain
their prior observed state, and the binding revision does not advance while any
slot is unresolved, so retrying does not silently accept the failed check.

## Legacy migration

`LegacyMigration.preview` uses the native validators for legacy pet profiles,
casts, clips and rig documents. It checks the supplied inventory against the
manifest, requires original source provenance and verifies hash-bound native
file references in the native object and inventoried JSON documents. Native
rig and cast fixtures must retain fixture provenance. A clip also requires
fixture provenance if any full-frame image declares `fixture: true` or
`kind: fixture`. The adapter checks
`path` with `sha256` and `receipt_path` with `receipt_sha256` against exact
inventory names. It does not follow unpaired paths or inspect embedded
binary dependencies. Native JSON is limited to 32 MiB.
`apply` repeats those checks before registering the original
bytes and preserving native IDs. Unsupported kinds, missing or changed files
and stale plans fail. The owning cast and native validator remain responsible
for complete clip semantics. Migration verifies stored payloads and grants no
production approval.

## Earlier validation

The original slice preserved #460 at `6212d2d8373e12618bd28eb039e05bbfa0327912`
and added the collections API from #310 at
`80c827e6e4e68adb6cb4c1dff81caf9abb50d9f6`.

Local validation on 18 November 2026 used Linux x86_64 and Python 3.12.14.
The latest tested integration source is
`1fd7b8cf1b47a9b36a1652b4961991c689d61616`, which includes main
`69304deb3e55a35aa3717e1e6fcd949502c8bb99` in the preserved slice. Its
version implementation and tests are unchanged from
`d1c0f060e11dbcb10e885303df3f83bd01bbd429`. Source comparison confirms all 13
original #460 test methods remain verbatim, alongside five collections tests.

Executed commands and observed results:

```bash
PYTHONPATH=scripts:tests python -m unittest discover -s tests -p test_asset_library_versions.py -v
PYTHONPATH=scripts:tests python -m unittest discover -s tests -p 'test_asset_library*.py' -v
python scripts/test_rig_gate.py compatibility
```

On that integration source, the focused version suite passed all 18 tests in
2.744 seconds. The canonical asset-library, storage and version suites passed
all 77 tests in 7.293 seconds, with no skips.

Before the latest main update, the same focused suites passed 18 tests in
1.793 seconds and 77 tests in 5.339 seconds on integration source
`7316e2d616268f8543696f22f0da0ce772f69d20`, which includes main
`8a88bdffae26d672bdb033daa7793e927ce7d7c4`. The full compatibility command
completed on that earlier source with exit status 0: 1,312 tests in 674.766
seconds, `OK (skipped=5)`. The five skips cover the opt-in decomposition browser
test, unavailable Chromium for export/playback/production-preview tests, and
unavailable Krita interoperability. Playwright also emitted pending-task and
`TargetClosedError` cleanup diagnostics after the unittest summary. This run
does not establish browser or Krita success. The full compatibility gate was not
rerun after the latest main update; hosted checks must cover the combined head.

The asset tests use disposable synthetic fixtures and canonical registration
and events. They establish local persistence, replay, concurrency and immutable
payload behavior for this slice. They do not establish cross-platform execution,
native consumer activation, production review or complete #142 acceptance.

Validation: `PYTHONPATH=scripts:tests python -m unittest discover -s tests -p
 test_asset_library_versions.py -v` exercises real immutable payloads, concurrent
promotion, rollback, restrictions, deterministic scope, relocated stores and
migration. Storage publication and recovery remain covered by the storage suite.

## Duplicate as a new asset

`AssetVersions(library).duplicate(reference, identity=new_identity,
version='1.0.0')` publishes an independent identity from an exact registered
version in the same canonical library. On a legacy SQLite library, run
`library.upgrade_storage()` first or duplication fails with `LIBRARY_DURABILITY`.
Supply the complete new `AssetIdentity`,
including a different ID and explicit creation time. Kind, subtype and original
attribution must remain unchanged; licensing, allowed uses, provider/source
receipts and fixture status are retained. This is copying, not generation.

Every inventoried file is copied byte for byte through the registry's ordinary
hash-checked registration path. Content-addressed blobs are deduplicated. Exact
dependency, style and historical parent references retain their verified closure
in that same library; the source exact reference is additionally retained as a
provenance parent. This operation does not export a separate library or rewrite
native IDs inside files. Portable cross-library packages remain the packaging
owner's responsibility.

The duplicate has no inherited selection, tags, favorites, previews or external
integration claim. Technical payload verification does not grant artistic,
licensing or distribution approval. Existing identities and concurrent creation
of the requested identity fail through the ordinary identity-history guard. A source
history change during staging also causes a conflict; reload before retrying.
A cleanup error after publication reports the committed reference in `observed`;
inspect it before retrying.
An interrupted canonical commit uses normal `AssetLibrary.recover()`; inspect the
recovered exact reference before retrying. Retrying an already recovered identity
fails rather than publishing a second version.

Copies must retain the rights, source records and fixture status required for
the first unused patch after the source on the same major and minor line.
For example, a restriction in 1.0.2 applies to a copy of 1.0.0 if 1.0.1 exists.

For author and license, `create` checks the chosen parent. `duplicate` also
requires `metadata.author` and `metadata.license` to match the source in every
consecutive later patch before the first gap. A correction to either field in
1.0.1 blocks copying 1.0.0 even when 1.0.2 is free. Copy the corrected version
instead.

If 1.0.1 is missing, restrictions and corrections in 1.0.2 do not block copying
1.0.0. Later minor or major releases also do not block the copy. Later changes
do not update existing copies.
