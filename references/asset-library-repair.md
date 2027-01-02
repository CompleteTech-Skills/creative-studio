# Offline repair of a registered asset file

Use `asset_library_repair` when one exact registered file is damaged in the
local library index and a verified copy may exist in another library version
you explicitly provide. The workflow does not select or promote versions. It
preserves the destination's immutable manifest and all lifecycle selections.

The destination manifest is inspected with payload verification disabled so the
repair can identify the pinned logical path, byte length and SHA-256 without
reading the damaged payload. The requested path must appear in that exact
manifest. Candidate donors are limited to the supplied local library handles
and their bounded exact-version inventories. No directory discovery or network
retrieval occurs. A donor is eligible only when the same logical path has the
same recorded length and digest, and the donor's normal verified file reader
returns bytes that satisfy both values. A same-name file with different bytes
is not a match.

Only verified matching bytes are passed to `AssetLibrary.recover_blob()` with
the manifest's expected byte count. That operation repairs a referenced index
blob only; it cannot replace damaged canonical storage evidence. After repair,
the requested payload is checked independently, then the normal reader checks
the destination's dependency closure. The result distinguishes a repaired
requested file from a destination that still fails because another file or
dependency is damaged. A successful file repair does not establish complete
dependency readiness.

The search is bounded to 64 explicitly supplied donor libraries and at most 64
version manifests across the search by default. Callers may lower or raise the
version bound up to the library's version limit. Reaching a bound, finding no
exact donor, encountering a corrupt donor, or discovering
canonical destination corruption leaves the repair incomplete and reports the
reason. The operation does not run `recover()` or rebuild the index, edit
manifests, alter version history, modify selections, fetch remote content, or
change storage internals. Use the [durable storage and recovery
procedures](asset-library-storage.md) for index reconstruction and canonical
record recovery, and the [version lifecycle](asset-library-versions.md) owner
for selection changes.

This is an offline recovery aid, not an authorization or compatibility
judgment. Local donor bytes must already be present and verified; rights,
provenance, dependency closure and production readiness remain governed by
their existing owners.
