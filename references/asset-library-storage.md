# Durable asset storage and recovery

`AssetLibrary` remains the canonical asset registry. New libraries add immutable
records under `records/blobs` and `records/commits`; `library.sqlite3` is their
query projection. Existing SQLite-only libraries remain readable. Call
`upgrade_storage()` explicitly before using durable events, recovery, backups or
garbage collection on an old library. Migration preserves manifest and payload
bytes, exact references, and the latest annotation revision. A legacy annotation
checkpoint identifies the actual retained revision without inventing lost history.
After acquiring the SQLite writer lock, existing handles refresh canonical mode
before writing, recovering, backing up, or running GC. When a migration stopped
after renaming `records/READY`, the next writer syncs its directory before
proceeding. Rerunning `upgrade_storage()` verifies both directions and then records
the SQLite flag.

The library and its outputs need drives that support atomic exclusive rename.
If a drive cannot publish without risking replacement, choose folders on other
suitable drives; publication does not fall back to a replacing rename. See
[shared publication](atomic-publication.md) for the platform boundary.

## Publication and failure boundaries

Registration verifies the source files and semantic manifest through the existing
owner. A SQLite `BEGIN IMMEDIATE` transaction serializes all writers. New blob
bytes are staged in a private directory, flushed, exclusively renamed and read
back. A content-addressed immutable commit then binds the manifest. Only after
that durable commit does the SQLite transaction finish. Metadata and event writes
use the same ordering. POSIX directory entries are fsynced; Windows uses flushed
files and its exclusive rename semantics. Publication retries also sync the
directory when reusing matching bytes from an earlier attempt.

These are two explicit commit boundaries, not a claim of cross-filesystem/database
atomicity. A process killed between them leaves durable history ahead of the
index. `recover()` verifies all records and referenced blobs, then replaces index
rows within one SQLite transaction. A failed recovery rolls that transaction back.
Conflicting retries fail until recovery; they cannot silently overwrite the
durable revision. Partial files in `records/staging` are never interpreted as
committed assets or deleted by garbage collection.

If the SQLite file is lost, `AssetLibrary.rebuild_index(root)` builds a new index
in a temporary file from verified canonical records and publishes it exclusively.
It rejects an existing database, including a racing empty destination. Restore a
damaged but usable index with `recover()`. A damaged canonical blob is an error;
an intact cache does not make it ready. `recover_blob(digest, payload,
expected_bytes=...)` can repair only an already referenced missing/corrupt index
blob when the canonical bytes remain intact. It cannot introduce new assets or
replace canonical evidence.

## APIs and bounds

```python
library = AssetLibrary(private_root)
library.storage_status()                 # exact record snapshot and byte usage
library.recover()                        # verified index replay
library.backup(new_private_directory)    # portable, independently rebuilt copy
plan = library.analyze_gc()              # inspect exact immutable plan
library.apply_gc(plan)                   # fails if records/candidates changed
```

`backup()` verifies that existing index history is backed by canonical records,
including event revisions and documents. It copies verified committed records,
rebuilds the destination index, and publishes to a new directory. Move it elsewhere and reopen it with
`AssetLibrary`: no absolute source path or original library is required. Original
source files are never changed. All registered versions, dependencies, source and
license evidence, previews, annotation history and durable events remain protected.
The backup directory contains `backup.json`, a compact receipt with the canonical
record snapshot, distinct blob count, canonical payload bytes, and version count.
Keep a copy of this receipt separately when making the backup. Later, use
`verify_backup(backup_directory, receipt)` to compare the retained receipt with
the moved directory's `backup.json` and independently measure its canonical
contents. The receipt may be supplied as a mapping or a path to bounded JSON.
The check validates exact fields and types, bounds reads, and uses
`Storage.materialize()` and its integrity checks to verify records and payloads.
A damaged or missing canonical record/blob is reported as an integrity failure;
a sound backup with a different snapshot is reported as a mismatch. The check
does not repair the backup or rebuild a live index. Run
`python scripts/asset_library_backup.py BACKUP_DIRECTORY RECEIPT.json` for the
local command. A match shows that measured local contents agree with the supplied
receipt; by itself it cannot prove who created the receipt or where the backup
came from.

The conservative GC only deletes verified content-addressed blobs unreachable from
**every** committed version. There is no implicit retirement or old-version deletion;
project pins, shared users, rollback retention and active jobs cannot lose a
registered version through this collector. Staging data is reported and retained.
Index-only history (an indexed version, blob, annotation or event absent from
canonical records) blocks analysis and application exactly as it blocks writes
and `recover()`; no blob the index still stores is ever a candidate.

Limits retain the foundation's 64 MiB/file, 256 MiB/version and 4,096 versions.
Canonical payloads plus commit records fit within 1 GiB; each commit is at most
2 MiB, and history is at most 65,536 commits. Index reconstruction verifies its
bounded closure before changing indexed records. The implementation materializes
that bounded closure in memory; it does not claim arbitrary-size streaming.

In durable mode `resolve()`, `inspect()`, and the file readers require the exact
canonical version commit. `inspect(reference, verify_payloads=False)` still
verifies the commit. `inspect(reference, verify_payloads=True)` and
`read_own_file(reference, path)` verify the exact version's own content. Dependency-aware consumers must
perform their own closure admission before considering a production ready.
`list_references(limit=4096)` returns bounded exact references in stable ID/version
order. These APIs never resolve `latest` or silently substitute another library.

`append_event(stream, expected_revision=0, document={...})` appends a durable
consumer-owned event and returns `{stream, revision, document}`. `events(stream)`
verifies the index against immutable history. Streams use 1–96 lowercase ASCII
letters/digits/dots/hyphens; documents are JSON mappings up to 64 KiB. The first
event has revision 1, writes use optimistic revision checks, and history must be
contiguous. Consumers own the semantic event contracts; this generic store does
not confer lifecycle approval, asset readiness, licensing or review decisions.

The existing private owned-directory trust boundary remains required, including
equivalent private ACLs on Windows. Symlink/reparse and hardlink record aliases
fail closed. The storage does not provide a hostile same-user process sandbox.

## Executed acceptance

`tests/test_asset_library_storage.py` executes a real child-process exit after the
canonical commit and before SQLite commit; total index loss and relocation;
annotation/event replay; canonical corruption; exact cache repair; legacy
checkpoint migration; safe backup; stale/tampered GC plans; real symlink/hardlink
rejection; and protected source/dependency/staging retention. Existing
`test_asset_library.py` covers concurrent registration, annotation CAS, quota
rollback and legacy source preservation. Run:

```sh
PYTHONPATH=scripts:tests python -m unittest discover -s tests -p 'test_asset_library*.py' -v
```

Local Linux tests are implementation evidence, not hosted cross-platform results.
The broader job scheduler, library search, lifecycle policy and importer remain
their respective owners' responsibilities.

Successful migration is idempotent across handles. Staged recovered SQLite
indexes are synchronized through a writable descriptor, as required on Windows.
