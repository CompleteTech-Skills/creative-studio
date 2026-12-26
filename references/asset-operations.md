# Asset library command line

`python scripts/assets.py` works with one local [asset library](asset-library-foundation.md).
`python scripts/hatch.py assets ...` runs the same commands. Nothing here uses a
network, a paid provider or a background process, and selecting a version is never
a review or production approval.

`capabilities` lists every operation, and every command has `--help`. Results are
JSON on standard output: `{"ok": true, "operation": ..., "applied": ..., "result": ...}`.
Failures are JSON on standard error: `{"ok": false, "error": {"code", "message", ...}}`,
without local paths.

| Exit status | Meaning |
| --- | --- |
| 0 | Done |
| 1 | The operation failed, or the library has changed since you read it |
| 2 | The request was refused and nothing was changed |

## Commands

| Command | What it does |
| --- | --- |
| `library create` | Create a new private folder; its parent must exist |
| `library verify` | Check the content and dependencies of every version |
| `list [--asset ID] [--limit N]` | List exact references, with their total |
| `show`, `files`, `verify` | Read one exact version, checking its content and dependencies |
| `validate` | [Inspect the 3D content](asset-library-validation.md); needs the optional 3D packages |
| `register` | Register a sealed manifest and its files |
| `metadata show`, `metadata update` | Read tags, note and favorite; change the note or favorite |
| `tags add`, `tags remove` | Change tags; the note and favorite stay |
| `collections show`, `collections set` | Read or replace the collections of one version |
| `version list`, `version state` | List versions in numeric order; read the selection, its revision and history |
| `version compare`, `version promote`, `version rollback` | [Compare and select versions](asset-library-versions.md) |
| `storage stats`, `storage gc`, `storage upgrade`, `storage recover` | [Inspect and repair storage](asset-library-storage.md) |

One version is always named exactly, with `--asset`, `--version` and `--sha256`
together, as `list` prints them. There is no "latest".

## Making a change

Every command that changes something needs `--apply`. With `--dry-run` it checks
the request and the current state, then prints the proposed change and writes
nothing. For `register`, a dry run checks the manifest and the file list but does
not read the files. For `storage upgrade` and `storage recover` it prints the
current state.

Changes to tags, notes, collections and selections also need `--expected-revision`,
the revision you last read. If another process has changed the same record since
then, the command fails and changes nothing. Read again and repeat it.

```sh
python scripts/assets.py library create --library my-library --apply
python scripts/assets.py register --library my-library --request register.json --apply
python scripts/assets.py list --library my-library
python scripts/assets.py tags add --library my-library --asset lamp --version 1.0.0 \
  --sha256 DIGEST --expected-revision 0 --tag brass --tag kitchen --apply
python scripts/assets.py storage gc --library my-library --dry-run
python scripts/assets.py storage gc --library my-library --plan-sha256 DIGEST --apply
```

`--request FILE` gives the same fields as a JSON object of at most 2 MiB. Use it for
fields without a flag: `manifest` and `sources` for `register`, `previous` and
`candidate` for `version compare`, and `consumers` for a selection. A field given
both ways is refused.

```json
{
  "manifest": {"schema_version": 1, "kind": "asset-library-version"},
  "sources": {"mesh/lamp.glb": "models/lamp.glb", "license.txt": "models/license.txt"},
  "expected_identity_refs": []
}
```

The manifest above is shortened. Source paths are relative to the current folder.
`expected_identity_refs` is optional: it lists the versions of this asset that you
have seen, and an empty list means that the asset must be new.

`--output FILE` also writes the result to a new file outside the library. The file
is created before the operation runs, so an existing name is refused before
anything changes.

Paths may lead through linked folders, as temporary folders do on macOS. A link in
place of the library or of a source file is refused.

## After an interruption

Each change is written to the durable records before the index. If a process stops
in between, later changes fail with `LIBRARY_DURABILITY`; `storage recover --apply`
then finishes the recorded change. Read the revision again before you repeat a
command. An interrupted `library create` can leave an incomplete folder: delete it
and create the library again. A killed command can also leave its `--output` file
empty.

## Python

```python
from asset_library_operations import AssetOperations

owner = AssetOperations('my-library')
state = owner.execute('metadata.show', {'reference': reference})['result']
owner.execute('tags.add', {'reference': reference, 'tags': ['brass'],
                           'expected_revision': state['revision']}, apply=True)
```

`OPERATIONS` in `asset_library_operations.py` is the only list of operations. The
commands, their help, `capabilities` and `hatch.py doctor` all read it.

Not offered yet: import, export and preview jobs, dependency graphs, project
bindings, search and packages.
