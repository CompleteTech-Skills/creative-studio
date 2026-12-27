# Local artifact cache

`scripts/studio_artifact_cache.py` keeps finished build outputs, such as tessellated
meshes, evaluated geometry and baked textures, so that unchanged inputs are not rebuilt.
It needs only the Python standard library. No existing command uses it yet.

```python
from studio_artifact_cache import ArtifactCache, cache_key

cache = ArtifactCache(cache_dir, max_bytes=10 * 1024 ** 3, max_entries=2000)
key = cache_key('opencad.tessellate', {'model.step': step_sha256},
                {'linear_deflection_m': 0.0001}, 'FreeCAD 1.0.0; recipe 3')
if cache.fetch(key, output_dir) is None:
    build(output_dir)
    cache.put(key, {'model.glb': output_dir / 'model.glb'})
```

## Keys

The key is the SHA-256 of the operation, input digests, parameters and tool version in
canonical JSON. It is only as complete as the caller makes it: anything that changes the
output but is missing from the key, such as a seed, an add-on version or a dependency,
returns a stale artifact. `1`, `1.0` and `true` are different parameters.
The tool version must contain a non-whitespace character.

A field that is an absolute path is refused. A path differs between hosts, and its file can
change under an unchanged key, so put the file's digest in `input_hashes`. A path embedded
in a longer string is not detected. The cache stores the key but none of its fields.

## Storage

| Path | Contents |
| --- | --- |
| `index.json` | Entry keys, last-use numbers, and the name, size and SHA-256 of each file |
| `blobs/<sha256>` | File contents; identical files are stored once |
| `staging/` | Files of the transaction that holds the lock |
| `CACHEDIR.TAG` | Marks the directory as a cache of this version |

An operating-system lock serializes every operation, including the copy in `fetch`. It is
released when a process dies. Waiting longer than `lock_timeout` seconds raises a retryable
`CACHE_BUSY` error. Replacing `index.json` commits a cache change. If a process stops
before that replacement, the previous index still describes the cache. The next operation
clears abandoned files in `staging/` and blobs absent from the committed index.

Use one spelling for each directory within an artifact. Directory spellings that differ
only by case or Unicode normalization collide. Windows device names such as
`COM¹.txt` and `LPT²` are reserved in every directory.

`fetch` hashes each file while copying it, then publishes the whole directory at once. A
process killed during `fetch` can leave a `.artifact-*` directory beside the destination.
Remove that directory manually after the process has stopped. If a blob is missing or
differs, the result is a miss and every entry that uses the blob is evicted. The cache removes
an unreadable index before clearing its blobs. If removal fails or a read exhausts
system resources, the operation raises `CACHE_IO` and preserves the blobs.

Hashes detect damage. Anyone who can write to the directory can also recompute them. On
POSIX, the cache refuses a directory that other users own or can write to. Each published
index is accessible only to its owner through the file's permission bits.

## Limits

When a limit is exceeded, the least recently used entries are evicted first. Order comes
from a counter in the index, not from the clock. `put` returns `False` and changes nothing
when one artifact is larger than the cache. While `put` runs, the new files need disk space
in addition to `max_bytes`.

Only file contents are kept, not permissions or timestamps. The cache is for one machine and
is not evidence: a hit shows which bytes were stored, not that they passed review. Render3D
frames keep their own cache rules.
