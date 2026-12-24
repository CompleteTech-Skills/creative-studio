# Studio QA contracts

Two strict, versioned documents support machine-checked acceptance. A `studio-qa-rubric`
states which measurable rules apply and their limits. A `provenance-ledger` links briefs,
seeds and reference assets to output files. This foundation validates both documents. It
does not measure an image or mesh, record a ledger entry or decide on artwork.

```sh
python scripts/studio_qa.py capabilities
python scripts/studio_qa.py validate --file FILE
python scripts/studio_qa.py validate --file LEDGER --root PROJECT_ROOT --outputs FOLDER
```

`capabilities` needs only the Python standard library and prints the same result on every
machine. `validate` needs `jsonschema`. Neither loads an image, numeric or 3D package.

`validate` checks the document alone and reports `payloads_verified: false`. With `--root`
it also compares files with their recorded SHA-256. With `--outputs`, a folder relative to
the root, it also refuses files there that no ledger entry records. Success describes the files as they
were read, not later changes. Failures print a JSON error to stderr and exit with status 2.

Definitions live in `scripts/studio_qa_contracts.py`. `python scripts/generate_schemas.py`
writes the matching files in `profiles/`, and CI runs it with `--check`. Both documents have
`schema_version`, `kind`, `id` and `version`, and may carry `extensions`, a list of
namespaced payload files as in the Model3D records.

## Rubric

`evidence_scope` is required and says what a pass may be reported as:

- `fixture_gate`: the gate behaves as intended on test material. It says nothing about
  production artwork.
- `production_visual_review`: the measurements support a production review. They do not
  replace the persisted visual review that the [QA rubric](qa-rubric.md) requires.

Each rule has an `id`, a `severity` and exactly its own `limits`. An `error` fails the gate;
a `warning` needs a specific note in visual review. A rubric lists each rule at most once and
may leave rules out, so a 2D rubric need not state 3D limits. Limits apply to every state.
Tolerances for one state stay in the profile's `validation` block.

| Rule | A target passes when |
| --- | --- |
| `transparent_zero_rgb` | At most `max_pixels` pixels with alpha 0 have nonzero RGB. The only valid limit is 0. |
| `cell_margin_bleed` | At most `max_pixels` pixels with alpha above 0 lie within `margin_px` of the cell edge. |
| `loop_diff_bounds` | The last-to-first frame difference is at most `floor_delta` or `max_median_ratio` times the median adjacent difference, whichever is larger. Differences run from 0 to 1. |
| `core_component_count` | The number of 8-connected components with alpha above `core_alpha_threshold` is from `minimum` to `maximum`. |
| `chroma_key_residue` | At most `max_pixels` visible pixels lie within `max_distance` of the key color. Distance is Euclidean in 8-bit RGB. |
| `foreground_coverage` | The share of pixels with alpha above 0 is from `minimum` to `maximum`. |
| `luminance_clipping` | At most `max_clipped_pct` percent of pixels with alpha above 0 have Rec. 709 luma, computed from stored sRGB values, at or above `clip_level`. This catches blown-out frames that pass coverage. |
| `manifold_watertight` | Boundary, nonmanifold and inconsistently wound edges each stay within their limit. |
| `texel_density` | Texture pixels per meter of surface are from `minimum_px_per_m` to `maximum_px_per_m`. |
| `bone_weight_norm` | No vertex's weights differ from a sum of 1 by more than `max_sum_error`. |
| `aabb_scale_m` | The bounding-box size on X, Y and Z, in meters, is from `minimum` to `maximum`. |

[`character-rubric.json`](../examples/studio-qa/character-rubric.json) states all eleven.
Its margin, loop, key-distance and weight limits follow the current extraction, inspection and
skinning defaults. The others are examples to adjust for your project.

## Ledger

Each entry records one step:

| Field | Meaning |
| --- | --- |
| `sequence`, `previous_sha256` | Position from 0, and the previous entry's `entry_sha256` (null for the first) |
| `brief_text_sha256` | Hash of the brief, or null without one. Use `studio_qa_contracts.brief_text_sha256`: NFC text, LF line ends, UTF-8. |
| `seed` | Integer from 0 to 2^32 - 1, or null when there was none or it is unknown |
| `reference_assets` | `path`, `sha256` and `origin_label` of each input file |
| `tool_versions` | Each tool's name and version. Null means that the version was not recorded. |
| `artifact_outputs` | `path` and `sha256` of each file the step wrote |
| `entry_sha256` | Hash of the entry, its position and the ledger `id` |

An entry needs at least one known input and one output. The hash of empty content is
rejected. Origin labels are `fixture`, `imported` (supplied from outside, whoever made it)
and `generated`. The same content keeps one label throughout a ledger, so a fixture cannot
be relabeled later. A later entry may record a path again, and the newest record is the one
that `--root` checks. Every recorded path must still exist for that check.

`entry_sha256` is the SHA-256 of sorted, compact ASCII JSON, as written by
`studio_qa_contracts.entry_sha256`. It covers the ledger `id`, but not the document's
`version` or `extensions`.

### What a ledger proves

Every ledger carries the same fixed `assurance` text, and `validate` prints it.

- **Proves:** if the last `entry_sha256` equals a copy kept outside the file, the ledger ID
  and every entry are unchanged since that copy was made. `validate` reports it as
  `head_sha256`. Without that copy, a ledger that someone rewrote or shortened and hashed
  again still validates.
- **Only claims:** the brief, seed, origin labels, tool versions and the link from inputs to
  outputs. The ledger is not signed. It does not show who wrote it, when, or that a tool ran.

### What a ledger must not reveal

There is no field for a machine, account, time or free text. Paths are relative with forward
slashes, and tool names and versions cannot contain a path or an `@`. Validation errors do
not repeat a rejected value, and file errors omit the local path. The contract cannot
recognize a private name inside a valid file name, ID or tool name, so check those before
publishing. A hash does not hide a short or guessable brief.

## Verification codes

Later ledger tools share these codes, listed by `capabilities`:

| Code | Meaning |
| --- | --- |
| `SHA_MISMATCH` | A file does not have its newest recorded SHA-256. |
| `SYMLINK_REJECTED` | A checked path or a scanned folder contains a symbolic link or Windows junction. Dangling links and links to folders are refused, never skipped. |
| `ORPHAN_OUTPUTS` | The scanned folder contains files that no entry records. |

Documents are read as strict JSON. `NaN`, `Infinity`, numbers such as `1e999` that overflow
to infinity, and duplicate keys are rejected.
