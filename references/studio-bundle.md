# Bundle built Studio outputs

Use `export_bundle` to publish a new local ZIP from a studio-project v1
dictionary. The function returns the same manifest it puts in the ZIP.
It needs `jsonschema` from `requirements-delivery.txt`. With `scripts/` on
the Python import path, an export of two existing targets looks like this.

```python
import json
from pathlib import Path
from studio_bundle import export_bundle

root = Path("work/hero")
project = json.loads((root / "studio-project.json").read_text(encoding="utf-8"))
manifest = export_bundle(
    project, root, Path("hero.zip"),
    receipts={"mesh": "records/mesh.jsonl", "atlas": "records/atlas.jsonl"},
    include=["mesh", "atlas"],
)
```

## Selection and evidence

`export_bundle(project, project_root, destination, *, receipts, include=None)`
validates the entire project with `studio_project_contracts.validate_project`.
Omit `include` for every target, or supply a nonempty list or tuple of distinct
target IDs. IDs are exact and case-sensitive. The validator's dependency
order determines the order in the manifest. Selecting a target includes
every declared output of that target. Dependencies are only bundled when
selected. An unselected target needs no receipt or build.

`receipts` maps target IDs to project-relative POSIX paths. Give each
selected target its own immutable JSONL ledger from
`studio_provenance_ledger.record`. Across all entries, the output paths must
match that target's declarations exactly, each once. Keep all recorded
references and outputs available under `project_root` during export.
The exporter verifies the ledger chain and rehashes its files with
`studio_provenance_ledger.verify`. It checks the copied output bytes against
the ledger again and packages the exact ledger it verified. All selected
entries must agree on the origin and SHA-256 of each reference path. If a
reference names a bundled output or receipt, its hash must also match the
bytes copied into the bundle.

The ledger is local and unsigned. Its hashes detect changes without
authenticating the author, build request or origin declarations.

The exporter raises `ValueError` for invalid selections, missing evidence,
stale files, conflicting labels or ambiguous paths. Use portable NFC paths
with consistent spelling, regular files without links and a separate path
for each receipt. The top-level name `bundle-manifest.json` and its portable
aliases are reserved, even as directories or for local references.
Choose a new destination in an existing directory. Publication uses an
exclusive rename. Existing destinations raise `FileExistsError` and other
filesystem errors can raise `OSError`.

## Reading the ZIP

Outputs and receipts keep their project-relative names. References are
checked locally and only shipped if selected as outputs or receipts.
The manifest has `schema_version` 1, `project_id`, ordered `targets` and a path-sorted
`members` list. Each member records `path`, `kind` (`artifact` or `receipt`),
`target`, `size` in bytes, lowercase hex `sha256`, `fixture` and
`review_status`. Artifacts also name their `receipt`. The manifest excludes
itself from the list. Its JSON uses sorted keys, compact separators, ASCII
escapes and a final newline.

An artifact's `fixture` is true if any direct reference in its ledger entry
has origin `fixture`. A receipt's flag covers all its entries. False means
no such reference was recorded. Every member is `unreviewed`. The exporter
requires null ledger `review` metadata. It reserves the keys `fixture`,
`fixture_mode`, `hatchFixture`, `review`, `review_status` and `approved` at
every level of transforms, regardless of case or value.

The exporter also checks known Studio fields for explicit acceptance,
approval or review claims at every level of transforms. For example, it
rejects `accepted`, `production_artwork_accepted`, `production_approved`,
`visual_approved` or `production_artwork_approved` set to true. The same
applies to `artistic_review`, `semantic_review`, `content_review`,
`independent_review`, `base_review` and `production_review`. It also rejects
`review_state` set to `approved` and `visual_review` set to
`recorded-production-review` or `current-fixture-gate`.

False flags, pending reviews and `visual_review` set to `not-performed`
leave the member `unreviewed`. A `semantic_review` checklist may contain
instructions, but an explicit claim such as `approved` in the list stops
the export.

`reproducible_archive.pack` writes the ZIP from private copies, with its
standard limits of 10,000 members and 1 GiB uncompressed including the
manifest. Set `SOURCE_DATE_EPOCH` to a fixed integer such as `946684800` to
repeat an export with identical inputs and compression environment.
The exporter preserves recorded bytes. For reproducible rebuilds, remove
volatile PNG metadata such as Blender's `RenderTime` before recording the
output. Changing it later invalidates the receipt.
