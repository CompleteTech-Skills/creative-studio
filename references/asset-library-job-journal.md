# Cooperative asset job journal foundation

This bounded increment of #150 (parent #135 / #128 sections 20–24; dependency
#149) adds a local journal and injected Python adapter protocol. It does not
complete native import/conversion/preview/archive/index workflows, browser or
CLI operations, preemptive resource containment, or broad #150 acceptance.

## Ownership and operation

`JobManager(root, create=True)` explicitly creates a store; reopen with
`JobManager(root)`. Use `submit(kind, parameters, resources=('io',), key=...)`,
`list()`, `status(id)`, `cancel(id)`, `resume(id)` and synchronous
`run(id, adapter)`. Supplying an adapter is explicit execution/publication
authorization. Journal data cannot select or load executable adapters.
`JobAdapter` supplies `stage`, `verify`, `recover` and `publish`.
Adapters own native validation, token-aware idempotent publication and an
authoritative recovery probe; the journal never replaces those authorities.
Current AssetLibrary registration, SQLite writer transactions, canonical Storage
publication/recovery, native validators and existing acquisition/review owners
remain authoritative and unchanged. There is no production adapter in this lane.

The existing `rig_errors.job_lock` owns process locks and automatic exit release.
FIFO applies to queued jobs sharing a pool; OS slots bound cooperating workers.
The private store must use a physical path with no symlinks/reparse points.
This journal does not accept Linux procfd capability aliases; current scoped
directory-capability semantics remain unchanged. Tests resolve temporary roots
before use so macOS temporary-directory aliases do not weaken path checks.
The caller owns the private root and installed trusted adapter code. On POSIX,
`create=True` creates the root and owned subdirectories with mode `0700`, and
both creation and reopen verify owner-only permissions.

Defaults/hard ceilings: cpu/io/hash 2 slots, other named pools 1; runtime 300 s,
3 attempts, 4096 jobs, 1 MiB per journal record, 256 MiB / 4096 staged files.
Limits may only decrease and persist across reopen. `JobManager.limits` returns
a copy of the durable limits. Integral float counts are
normalized before range/read operations; booleans, fractions and oversized
numbers fail with typed diagnostics. Progress/cancellation/time/storage checks
are cooperative checkpoints, not sandboxing or process preemption. Adapters must
bound native operations independently. File-fsync/atomic replacement supports
process-exit recovery; no machine-power-loss durability claim is made.
Before replacement, admission measures the exact indented UTF-8 JSON plus newline
written by the existing atomic writer. An oversized stage result leaves the prior
record readable for failure recording and explicit resume. Public identifiers are
validated before constructing paths or taking locks, including JobContext IDs.
Job IDs exclude Windows device names such as `nul`, `con`, `com1` and `lpt1` on
every platform. Job kinds are labels and never form part of a journal path.
Under the journal lock, inventory scans recognize only the atomic writer's exact
record-temporary spelling, bounded size and single-link regular-file shape (plus
private ownership/mode on POSIX). They retain those bytes without interpreting
them as committed state or publication. Enumeration permits at most the configured
job count plus 4096 retained temporaries; other entries, links or unsafe temporary
shapes fail closed. No automatic cleanup deletes diagnostic evidence.

Retained staged bytes are hash checked before reuse and publication. Even at the
attempt ceiling, an authoritative published receipt can complete recovery without
a new attempt. Unknown state stays on hold; authoritative unpublished state cannot
republish at the ceiling. Exhausted unstaged work cannot resume. Verified work
requires publication-state recovery before cancellation.

## Concurrency and recovery limits

Submit, list and run parse a speculative snapshot before taking the journal
lock. They scan again under the lock and re-read new or replaced records.
This relies on atomic replacement and stable file identity in a private local
store. Public calls can return ASSET_JOB_BUSY immediately. On Windows the
underlying lock maps byte-lock errors to busy, so persistent errors may also
indicate a filesystem problem. Once running, workers retry a busy journal for
up to five seconds per write. Failure recording has its own five-second wait.
A longer blockage can leave active work for status to reconcile after exit.
Windows record replacement may retry permission errors for two seconds.

The worker holds its lease and pool slots across the recovery probe and
publication. Other jobs can publish concurrently. Adapters must coordinate
shared destinations and protect their own publication transactions. Workers
release slots and leases after the terminal write, before unlocking the journal.
An unlocked status read can see the write just before release. Progress belongs
to one run, including when probing again at the attempt ceiling. Cancellation
accepted before verification takes precedence over failure or worker exit.
When a cancellation marker is still pending, resume saves the cancellation
before removing the marker. If the process exits before it commits the queued
record, the job stays cancelled until another explicit resume.

History is expendable. The writer drops older entries to fit the byte and node
limits and can omit oversized diagnostics. Before committing verification and
authorizing publication, it reserves the smaller of 16 KiB and one quarter of
the record budget for a receipt. Adapters should bound the exact receipt at
its indentation inside the record and follow the journal JSON shape limits
(including maximum depth 32 from the record root). Larger receipts may fit
but cannot be guaranteed recoverable. Existing publishers must return the
same authoritative receipt on recovery.

New stored errors retain at most 64 diagnostic nodes to depth five, with
strings limited to 512 characters. A slash or backslash in the retained text
redacts the entire string, including object keys, long spaced names and paths
following `<`. This can hide harmless text and collapse keys. Bare filenames,
encoded paths and secrets without separators can survive. The filter does
not rewrite old records, adapter inputs, progress labels, receipts or exceptions
returned directly to trusted callers. Keep the store private.

## Preservation and evidence

Source owner: #351 / #432, frozen commit
`7b538c73426bd2fb112fedea2288e5fc97e5622a`.
Journal source blob: `9d4a511aa11f79eb560e3e68fc87767330b5667f`.
Original test blob: `773ee7c3e6d359d4fdc29310c3d1f3a160b24267`.
Fresh base: `e1258d26302d264c60dae017ef0617b251914540`.
All 13 standalone source cases/assertions are retained in
`tests/test_asset_library_job_journal.py`, with subprocess imports renamed and
the initial six additional regression cases (numeric limits, persisted byte admission,
atomic-write interruption, temporary recognition/bounds, and identifier safety).
There are no new skips.
The original 14-case suite and old branches/PRs are unchanged.
The exact deferred case is
`tests/test_asset_library_jobs.py::JobTests.test_actual_staged_library_verify_and_final_publication_keep_inventory`
at the frozen commit above. Its 25-line native staged-library/inventory assertions
remain owned by #351/#432 for the operations increment with `OperationAdapter`;
that implementation is absent here. This is an explicit scope split, not passed
native-integration evidence or removed coverage for delivered adapter code.

Run `PYTHONPATH=scripts:tests python -m unittest test_asset_library_job_journal -v`
and `python scripts/test_rig_gate.py compatibility`. The compatibility group
discovers the standalone suite, including process exits during atomic writes,
cancellation and publication, overlapping workers and receipt recovery.
Full #150 still needs executed native interruptions/recovery, CLI/API
diagnostics, geometry/texture/depth/storage admission and original-source receipts;
generalized native-document publication remains #149/#150, and active-job/package
reachability/GC stays with #141. Preserve exact commands, versions, source/output
hashes and limitations when recording that later evidence.
