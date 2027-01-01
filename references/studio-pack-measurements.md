# Studio pack measurements

[`studio_pack_measurements.py`](../scripts/studio_pack_measurements.py) builds
the measured rows consumed by
[`studio_pack_regression.compare_pack`](../scripts/studio_pack_regression.py).
It does not compare a baseline, choose tolerances, route a command-line job, or
grant visual approval.

Call `measure_pack(characters)` with a nonempty, bounded collection of explicit
character mappings. Each mapping pairs one `identity`, `atlas`, `profile`,
`reference_palette`, `rig_root`, `ledger`, and `provenance_root`; it may also
include `rubric_failures`. The atlas can be a Pillow image or a path, the
profile can be a document or path, and palette entries are RGB or RGBA byte
sequences. The call accepts at most 64 characters, 256 palette colors per
character, 16,777,216 atlas pixels per character, and 4,096 used profile
frames per character. Identities and rubric finding strings are limited to
4,096 characters, and each character can carry at most 256 rubric findings.
`rig_root` names a native workspace accepted by
`rig_models.load_rig`. The ledger is checked locally with
`studio_provenance_ledger.verify` against `provenance_root`.

Every input must be paired and complete. Invalid or missing files, an invalid
profile or rig, malformed palette data, unsupported bounds, and incomplete
measurement inputs raise an error; absent values never become zero counts.
Rows preserve supplied rubric findings and add provenance diagnostics when
local verification is not `VALID`. The result contains `identity`, the exact
five-key `metrics` mapping expected by `compare_pack`, and the rubric and
provenance finding lists. Native rig counts come from the loaded rig's actual
mesh and bone inventories.

## Measurements

`bbox_area_ratio` is the total count of pixels with alpha greater than zero in
the used profile cells divided by `cell_width * cell_height * sum(state.frames)`.
Cells beyond each state's declared frame count are unused and are excluded
from both numerator and denominator. `palette_distance` is the mean, over
visible pixels, of each pixel's nearest-reference RGB Euclidean distance,
normalized by `sqrt(3 * 255^2)`. Fully transparent pixels do not contribute,
regardless of their stored RGB bytes.

`frame_diff_variance` is the population variance of the frame-difference
deltas returned by `measure_atlas` for declared active frames. Unused cells do
not participate. Loop states use adjacent-frame deltas; one-shot states use
all pairwise frame deltas without an artificial wrap from last to first.
Hidden RGB in fully transparent pixels is excluded from motion differences,
consistent with `measure_atlas`. If no declared state has a frame comparison,
the input is rejected because frame variance cannot be measured.

`mesh_count` and `bone_count` are the loaded native rig inventory counts, not
caller-supplied estimates. These measurements describe the supplied inputs;
they do not establish artistic correctness or reviewer approval.
