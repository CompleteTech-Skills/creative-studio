# Portable Render3D deliveries

`render3d_archive.archive_render(delivery_root, destination, *, request=None,
snapshot_root=None)` verifies and stages a complete delivery before publishing
a new ZIP exclusively. Supply the request and snapshot root when packaging a
JobStore materialization. Creation preserves an existing `request.json` byte for
byte when its canonical hash matches the supplied request. An existing
`snapshot/` cannot be replaced, even when empty. The output belongs outside
both source trees. On POSIX, the temporary directory used for verification
must also be outside both trees. Use physical directories for inputs and
destinations. The pinned readers recognize the standard macOS system aliases.
A directory named `request.json` cannot be replaced by a supplied request.
Each source frame and pass must have a single hard link before copying.
Payloads preserve the exact bytes of the request, result, source closure, images,
materialized logs, manifest and historical verification evidence. Creation
returns the size and SHA-256 of the ZIP it published. The inventory covers
files, including any additional materialized files in the supplied trees.
Restoration omits empty directories, timestamps and original permissions. The inventory
is self-declared. Compare the ZIP digest with a trusted receipt separately
when the identity of a particular export matters.

Both operations require exact inventory spelling for the request, result,
logs, manifest, verification evidence, images and all snapshot files, even
when the filesystem ignores case. Top-level `frames` and `passes` names must
use lowercase even when no image references them. The request may name the
snapshot metadata as `snapshot.json` relative to the snapshot root or
`snapshot/snapshot.json` relative to the delivery.

`restore_render(archive_path, destination)` captures the ZIP into bounded
temporary storage before checking its directory and reading its entries. It
checks the archive's own inventory and hashes, rejects unlisted or missing
entries, and requires the indexed local records to cover the entire area before
the central directory without gaps or overlaps. It verifies the restored source
and decoded images before exclusive publication. Existing and racing
destinations survive. Each member must be a regular stored file with a portable
name, consistent sizes and only the optional UTF-8 flag. Windows device names
are reserved on every platform. Payload paths may use up to 1,024 UTF-8 bytes
and each component may use up to 255 UTF-8 bytes. Limits are 500,000 payload
files and directory entries combined, 1 GiB per payload file, 8 GiB aggregate
payload and 128 MiB each for the inventory and central directory.

Both operations publish from private stages to held destination directories.
On POSIX, publication uses owner-only permissions (0600 for the ZIP and restored
files, 0700 for restored directories), subject to the process umask.
The POSIX verifier uses protected local temporary storage and restoration
copies the verified bytes into the destination stage with hash checks. A rename
of the destination parent during publication can move the published payload with
that parent. On Windows local drives, native handles hold the directory names
in place through publication. Empty private wrappers can remain in destination
parents.

If cleanup fails after publication, both operations raise
`RenderPublicationCleanupError` with `committed=True`. Its `receipt` holds
the normal return value, either the ZIP receipt or the fresh restore report.
The original cleanup exception is available as `__cause__`. The destination
has already been published, so avoid retrying at the same path.

Creation and restoration use the #534 verifier. They check that the original
passing report matches the recorded backend, verifier, request, snapshot and
settings, and that its frame, pass, path, byte count and SHA-256 match the result
for every image. When present, decoded counts, total image bytes, format,
bit depth and resolution must agree as well. The recorded engine and device
must satisfy the request.
Restoration preserves the original report and returns a fresh report, which may
identify a different verifier platform. It does not execute the recorded backend,
authenticate the original machine, grant visual approval, or establish GPU
availability. New renders require the optional rendering dependencies.

Tests cover decoded PNG fixtures, exact source restoration, malformed ZIP
members, historical evidence mismatches, a concurrent archive rewrite and racing
publication. Full-film and real Blender rendering acceptance remain open.
