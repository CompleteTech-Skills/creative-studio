# Native editor persistence

`EditorRepository` wraps the canonical Scene3D project, graph command service and
immutable snapshot publisher. It does not introduce another mesh, material,
animation or scene representation. The initial import and every saved revision
contain actual verified native dependencies, including geometry and provenance.
It never turns a successful save into visual or production approval.

```python
from editor3d_repository import EditorRepository

repo = EditorRepository.create("source-scene-project", "new-editor-project")
base = repo.snapshot()
result = repo.apply(base["revision"], {
    "schema_version": 1,
    "commands": [{"operation": "transform", "parameters": {
        "identifier": "mesh", "transform": {
            "translation": [3, 0, 0], "rotation": [0, 0, 0, 1],
            "scale": [1, 1, 1]}}}]
}, "move-mesh-1", expected_sha256=base["sha256"], label="Move mesh")
```

The native `scene3d_edit.apply_commands` interface owns operation names, typed
parameters, scene validation, cycles, reference constraints and matrix semantics.
The repository executes a batch against private graph objects and asks
`scene3d_snapshot.snapshot_project` to produce the full new dependency closure.
The repository verifies that closure and its bytes before publishing it.
Every compound batch either publishes one complete revision or leaves HEAD
unchanged. Source project files and historical revisions are never edited.

## Revisions, acknowledgement and recovery

The root contains `repository.json`, atomic `HEAD.json`, `revisions/NNNNNNNN/`
with native files and a hash-bound record, and `journal/` for interrupted attempts.
The revision record binds the complete native file inventory, the active scene,
parent revision, transaction identity, operation label and request digest.
HEAD stores the canonical hash of the entire latest record in `record_sha256`.
Each record stores the preceding record’s hash in `parent_record_sha256`, with
`null` for the initial import. Reopening and export verify these links even
after journal cleanup. Repositories and archives from development builds that
lack these fields cannot be verified and are refused. The API still uses the
canonical inventory hash for `sha256` and exact file reads.

An OS lock serializes writers. Creation, Save As and restore check that the
destination filesystem accepts the sibling lock name `.<folder>.rig.lock`.
For example, a 255-byte filename limit leaves 245 bytes for the folder name.
An existing lock must be a regular file that the writer can open for reading
and appending. The publisher leaves its contents intact.
Each writer checks the opened directory identity
and repository metadata under the lock. Reads check both before and after
loading data. The viewer checks again before returning a preview, including
a cache hit. Reopen the project after replacement.
The expected revision and inventory hash (optional in Python, required over HTTP)
are checked under that lock. A stale write returns HTTP 409 with
`error.code` set to `EDITOR3D_STALE`. The `error.current` object contains the
`repository_id`, `revision` and inventory `sha256` seen at the failed comparison.
The server never automatically rebases or overwrites a stale edit.
Repeating the same transaction identifier with the same request returns the
original acknowledged revision. Reusing an identifier
with changed content or a different base fails. A returned revision means HEAD publication finished;
exceptions before acknowledgement retain the last valid HEAD or an inspectable
journal. A client should reload before reapplying a rejected optimistic edit.

Records and HEAD are flushed before publication; directories are synchronized
on POSIX systems. Exclusive native renames preserve even a newly created racing
destination. Windows uses its native exclusive rename semantics. These controls
protect cooperative editor writers and reject links and malformed metadata;
they are not an OS sandbox against a privileged process replacing ancestor
folders while the repository runs.

`recovery()` reports interrupted attempts. `recover(transaction_id,
expected_revision, expected_sha256=...)` validates the complete prospective HEAD
and native closure before committing a verified private/published revision.
A transaction whose HEAD already committed is reconciled idempotently. Invalid,
corrupt or stale journals are retained and rejected; no repair fabricates missing
native payloads. A genuinely interrupted unverified build can be rolled back with
`discard_incomplete`. New building journals bind the private directory's physical
identity and an attempt-specific marker. If a different directory occupies that
name, or a legacy building journal lacks proof of ownership for an existing
stage, discard preserves both the directory and the journal for inspection.
During setup an explicit null identity allows discard to remove an empty real
directory or one containing only its own empty marker directory. Anything else
requires inspection. Discard only moves stages with recorded ownership. It needs a
writable parent directory on the same filesystem as the repository.
If traversal encounters a quota, an invalid path, a link or an unreadable
descendant, discard retains the owned directory intact beside the repository
and returns its path in `retained_stage`. This field also identifies a stage
left there by an interrupted cleanup. Retained directories stay available for
manual inspection and take up space until removed separately. The exact discarded
journal moves to `failed/` for retained diagnosis. Other writes remain blocked
until recovery or that explicit discard. Use the Python API for recovery after
stopping the viewer. A failure reported late in a save can leave a verified edit
that recovery will finish. Check the saved revision before retrying the edit.
External import/render job recovery
stays with those job owners.

## Undo, redo, drag and autosave

`undo`, `redo` and `restore_revision` publish new durable revisions selecting the
exact prior native state. Restoring a deleted hierarchy restores the whole
validated state and its dependencies. They do not delete managed original assets.
A divergent edit invalidates redo. The interactive undo/redo lists are bounded
separately from retained revision records; pruning an interactive entry does not
rewrite history or imply every old revision is still on the undo stack.

`begin_drag`, `preview_drag`, `cancel_drag` and `commit_drag` provide one logical
undo entry for many previews. Previews run native validation in memory; they do
not write scene files or advance HEAD. Cancellation returns the currently saved
state. If another writer commits during the drag, commit fails with a conflict;
the caller can inspect or cancel the retained local preview.

`request_autosave` and `autosave` debounce an exact saved-revision checkpoint.
Defaults are a one-second quiet period and two-second minimum interval. Autosave
never commits an incomplete drag, invents an edit, or clears the undo stack.
The local editor server schedules this checkpoint after each new durable edit,
undo, or redo. The checkpoint identifies the exact revision and snapshot digest.
Native closure verification runs in a background worker and leaves the writer
lock available for edits. Final publication rechecks the repository and revision
while the server serializes pending writes.
Closing the server during the quiet period leaves the acknowledged edit
available on reopen. Shutdown does not force a checkpoint ahead of its deadline.
`checkpoint` explicitly records a verified current revision with expected-state
checks. Since acknowledged edits are already durable, autosave is a recovery
checkpoint rather than a second mutable source of scene truth.

## Portable copies and exact content access

`save_as(new_directory)`, `archive(new_zip)` and
`EditorRepository.restore_archive(zip, new_directory)` preserve all retained
revisions, source geometry, native references, history and checkpoints.
Choose a destination outside the source repository for Save As and archive
export. Both check directory identities before creating missing parents so
that alternative spellings of the same path cannot bypass this rule.
Save As checks the destination again after creating its parent and pins that
parent through publication. On POSIX the private staging helper leaves an
empty `.editor-copy-*` wrapper beside the copy.

Archive entries have exact byte sizes and hashes, portable names, normalized-name collision
checks, bounded count/expansion and no links. Restoration checks each actual byte
again and validates every native revision before exclusive publication. It
cannot overwrite an existing destination. Neither export nor restoration follows
absolute references or silently synthesizes missing assets.

`snapshot(revision)` reads a verified saved native state. `read_file(path,
snapshot_sha256)` serves only an exact file in that immutable inventory.
`native_snapshot(revision, expected_sha256)` supplies a trusted Python render
adapter with the immutable path and inventory; a renderer must still take its own
verified frozen input at admission. Paths are not an HTTP file-serving API.

Fixed native subsystem adapters may call `transact_native` with an in-process
builder. The builder must create a complete validated native snapshot at a new
private destination; unrelated files are rejected. Builders are selected by
trusted code, never deserialized from an HTTP request or loaded from a project.

## Resource limits and validation

The defaults cap storage at 256 revisions including import, 128 interactive
history entries, 1 GiB total, 64 MiB per file and 10,000 files. Traversal is
also bounded. Creation can lower these limits. Each transaction needs room for
a journal, which discard retains as a failure receipt. Admission reserves
directory entries for the receipt and any missing `journal/` and `failed/`
directories. Undo and redo also write revisions and can fail at capacity.

Each revision copies its full native project. On the supplied example, eight
native files grow by three per scene edit (previous project, new scene and new
shot). Edit 19 would need 65 files and exceeds the native 64-file allowance.
For 78 saves alternating single-digit mesh translations, set both native
project budgets before import. Set `max_files` to 4,096 and `max_bytes` to
4,194,304 (4 MiB). Raising only `max_files` leaves the example at 1 MiB,
which stops this sequence around edit 39. With both increases, edit 78
needs about 3.66 MB in its native snapshot and brings the repository to
9,956 files. Edit 79 would exceed the 10,000-file repository limit.

Archive the original for its history. A new repository resets editor history
but retains the native files. To continue the example at its native file
limit, copy the selected snapshot to a new directory and raise both
budgets on that copy. Pass the active scene explicitly whenever the project
contains multiple scenes. Keep the original revision untouched.

```python
import json
import shutil
from pathlib import Path
from scene3d_contracts import canonical_bytes

repo.archive("before-continuation.zip")
saved = repo.snapshot()
native = repo.native_snapshot(saved["revision"], saved["sha256"])
working = Path("continuation-source")
shutil.copytree(native["root"], working)
manifest = working / "project.json"
project = json.loads(manifest.read_bytes())
project["budgets"].update(max_files=4096, max_bytes=4 * 1024**2)
manifest.write_bytes(canonical_bytes(project))
continued = EditorRepository.create(working, "continued", scene_path=native["scene_path"])
```

If only editor retention is full, import the selected native root directly
with its scene path. If a native hard limit is reached, reimport alone
cannot make space. The editor does not compact native history.

Run:

```bash
PYTHONPATH=scripts python -m unittest discover -s tests -p test_rig_editor3d_repository.py -v
```

Tests execute real native geometry/project edits, fresh repository reopening,
undo/redo, compound failure, stale writers, a competing OS process, drag previews,
checkpoint timing, interruption before and after HEAD publication, corrupt
journals, actual archive restoration, content tampering, path attacks, resource
limits and racing destinations. Browser interaction, render execution and full
editor acceptance remain the separately tested viewport/render integrations.

### Immutable viewport resources

The preview bridge identifies each native asset by its complete reference:
`[id, version, path, sha256]`. Browser lookup uses that same tuple; an asset ID
alone is insufficient when a restored project contains multiple revisions.
Geometry instance budgets count only nodes bound to that exact reference.
The 192 MiB encoded preview limit counts each copy of a GLB or texture in the
response, even when several manifests share one native file. If the full
preview exceeds the limit the viewer still returns the saved revision and
history controls.
`test_distinct_asset_versions_keep_geometry_and_instance_budgets` verifies two
validated native versions retain their different geometry and budget counts;
`test_two_native_asset_versions_render_distinct_meshes` checks their actual
browser geometry. The preview remains a derived view of the saved snapshot.

### Imported component projection

Canonical imported scene nodes share one normalized asset containing all imported
mesh instances. The viewport does not attach that whole asset to each component.
`editor3d_components` calls the native importer's `evaluate_imported_vertices`,
uses its exact component mesh IDs and expresses the returned world positions in
the saved node's local coordinates. The browser consumes only that node's bound
projection and tags meshes with their native IDs. Original hierarchy transforms
therefore apply once, and each native component contains only its own meshes.

The projection verifies the immutable asset, native rig, hierarchy and import
report identities, caches encoded image/material resources per asset, enforces a
cumulative resource payload budget before publishing each component, retains
native topology/material/UV data and counts actual
component instances against the existing viewport budget. Unknown or unsupported
component mappings produce a diagnostic and no geometry; they never fall back
to the full normalized GLB. This is an authored bind-pose projection; canonical
selected-frame pose integration remains a separate adapter.


### Canonical viewport graph state

The saved viewport receives `SceneGraph.evaluate_base()` output tied to the exact
saved revision and hash. The browser's shared `applyNativeState` path applies the
native world matrices through the actual parent hierarchy and uses the native
effective editor visibility, selectability, locking and shadow flags. Collection
or layer visibility changes never overwrite the node's authored `visible` field.
The same application path is available to native sampled-frame adapters.

Authored transform channels remain distinct from evaluated matrices. Numeric
fields and copied channels describe the first selected root’s authored values.
Numeric edits and arrow nudges start from each selected root’s saved transform.
Align to ground applies the measured vertical displacement to that same transform.
When a parent and child are both selected, transform edits target the parent
and preserve the child’s local channels regardless of selection order.
Nodes controlled by constraints, socket attachments or a nonzero pivot are transform-read-only
in this viewport. Mixed selections containing such nodes cannot use numeric edits,
gizmos or arrow nudges. The central command boundary also rejects those edits.
Ordinary transform gestures retain live matrices and commit through the native
repository, then reload the canonical evaluated result.
World rotation turns the selection about the first selected root's origin.
If any root would need local shear, releasing the handle cancels the entire drag.
Scale always uses Local axes. Move and Rotate restore the previous space setting.

Unexpanded prefab instances have no raw-TRS fallback. Their saved scene remains
intact, while the viewport returns an explicit native expand-prefab diagnostic
and no ready/render-success state. A saved revision can be acknowledged while
its viewport capability is explicitly unavailable; this does not claim rendering
or animation evaluation. Canonical prefab expansion remains its native owner's
separate integration.

Read-only lookup uses exact native node IDs, including valid IDs such as
`constructor`; all direct and bulk selection routes honor native selectability.
History and WebGL restoration preserve an unavailable viewport diagnostic rather
than clearing it as a successful display. Unused/component-only asset documents
skip the generic geometry adapter. Cached native geometry and sampled component
vertices each have aggregate bounds, in addition to instance and resource-byte
limits; failed cache entries retain only diagnostic text, not exception frames.
