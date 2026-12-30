# Local asset library CLI

The read-only `scripts/asset_library_cli.py` command lists exact versions in an
existing local library and inspects one exact ID and version. It never creates
or repairs a library. Give it the root of a library that has already been
initialized by `AssetLibrary`. An interrupted migration with an unsealed READY
marker is rejected; finish migration or recovery using the library owner.
The CLI does not wait for an exclusive database lock. Concurrent publication
may also cause a consistency error; retry after the writer finishes.

```bash
python scripts/asset_library_cli.py list ./my-library
python scripts/asset_library_cli.py list ./my-library --limit 20 --json
python scripts/asset_library_cli.py inspect ./my-library character.hero 1.2.0
python scripts/asset_library_cli.py inspect ./my-library character.hero 1.2.0 --verify-payloads --json
```

`list` has a bounded result count; `--limit` must be a positive integer no
greater than the library's maximum version count. Its default is 100. References are ordered by ID and version. `inspect` selects the exact
ID and version supplied; it does not silently substitute another version. Both
commands support `--json` for machine-readable output. Without it, output is
short human-readable text. Errors are reported with a nonzero exit status and
an actionable message; local filesystem paths are not included in library
errors.

Payload verification is opt-in with `--verify-payloads`. Without the flag,
inspection reads and validates the stored manifest and metadata only. With the
flag, it also checks inventoried payload presence, byte lengths and SHA-256
digests. A successful metadata read does not establish that payloads are
intact. Neither mode performs geometry, format, dependency-closure, native
application or production validation.

Output includes the exact reference (ID, version and manifest SHA-256), the
current lifecycle selection and deprecation status, mutable annotation tags,
and license data declared by the manifest. License text, allowed uses and
references to license evidence report recorded metadata; they do not establish
permission, review or distribution approval. The output states the verification
scope so a metadata-only read cannot be mistaken for payload verification.

Use the CLI only for discovery and inspection. Ranking, import, promotion,
recovery and technical validation remain with their existing owners.
