# Named Animation3D clip library

`animation3d_clip_library` keeps validated Animation3D clip documents in a bounded in-memory collection. It follows the immutable lookup pattern used by `PoseLibrary`, while clip identity includes both the document ID and its exact semantic version.

```python
import json
from pathlib import Path

from animation3d_clip_library import Animation3DClipLibrary
from animation3d_registry import TargetRegistry, sample_track

registry = TargetRegistry.from_rig('output/rig', 'actor')
clip = json.loads(Path('examples/animation3d-contracts/clip.json').read_text(encoding='utf-8'))
library = Animation3DClipLibrary()
digest = library.add(clip)
stored = library.get(clip['id'], clip['version'], digest)
value = sample_track(stored['tracks'][0], {'frame': 12, 'subframe_ticks': 0}, registry)
```

The example's track targets a bone, so sampling it requires a `TargetRegistry` containing that real target. Registration validates the clip contract before storing it. The library returns detached documents: changing the input after registration or changing a returned value cannot change the stored entry. Add the same ID, version and content again is idempotent. A different version under the same ID remains independently selectable. Reusing an ID and version for different content is refused. Each lookup requires the exact digest, so a stale digest cannot select a changed or different entry.

`entries()` lists the registered ID/version pairs and their digests in deterministic ID/version order. `duplicate(id, version, digest, new_id, new_version)` copies the selected clip under a new ID and version while retaining its tracks, provenance/source history, dependencies and fixture status. It does not rewrite any referenced source or change the original entry.

The digest is SHA-256 of the canonical JSON document bytes: UTF-8, sorted object keys, compact separators and no nonfinite numbers. It identifies document content independently of whitespace or object-key order in a source file. It is **not** the SHA-256 of a file's original bytes. Asset references inside the clip carry their own file/source hashes; the library does not verify that those files exist or match those hashes.

The collection is in-memory only. `max_clips` and `max_bytes` can lower its defaults of 4,096 clips and 64 MiB of aggregate canonical-document bytes; exceeding either limit is refused. It does not provide persistence, mutable `latest` aliases, asset acquisition, dependency closure or changes to the pose library. Add entries from one thread at a time.
