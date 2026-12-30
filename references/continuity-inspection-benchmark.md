# Local continuity inspection benchmark

`scripts/benchmark_continuity_inspection.py` measures the local cost of
`continuity_inspection.inspect_asset` and `compare_assets` against deterministic
generated GLB and glTF fixtures. The external-buffer glTF fixture pins its
buffer as an explicit dependency. Comparisons include a same-geometry GLB to
glTF pair and a controlled geometry change. The benchmark records outcomes only
after checking returned receipts and the expected geometry identity results.

The fixtures are generated before measurement. Their file contents are not
rewritten between samples, and the report includes their input byte counts,
geometry counts and pinned dependency hashes. The fixtures are evidence for
the inspector and comparator code path; they do not represent production art.

## Run

From the repository root, write the report to a local path:

```sh
python scripts/benchmark_continuity_inspection.py --quick --output reports/continuity-inspection-quick.json
python scripts/benchmark_continuity_inspection.py --output reports/continuity-inspection.json
```

Both modes generate GLB and external-buffer glTF grid fixtures. Quick mode uses
a 4 × 4 cell grid (25 vertices and 32 triangles) and one repeat. Standard mode
uses a 24 × 24 cell grid (625 vertices and 1,152 triangles) and five repeats.
The comparison uses GLBs and shifts one corner vertex for the controlled
geometry change. The report states fixture dimensions, repeat count and
runtime versions, so results can be interpreted without a machine-specific
speed threshold. Report paths are supplied by the caller and are not embedded
in the output.

The benchmark measures inspection of each source, comparison across GLB and
external-buffer glTF, and comparison of the controlled GLB pair. It checks
successful receipt structure and the expected geometry comparison before a
sample is counted. A changed external dependency
and a request with a resource limit below the fixture's needs must be rejected;
rejected cases are validation checks and are not included as successful timed
samples.

## Measurements and limits

Elapsed times use `time.perf_counter` with `tracemalloc` enabled. Median and
nearest-rank p95 are calculated by `benchmark_studio.summarize`; peak Python
allocation is the maximum traced peak across the samples. The shared
`benchmark_studio.measure` helper resets tracing for each sample. Fixture
creation, imports, initial fixture validation, report serialization and
temporary-file cleanup are outside the measured operation. Each timed sample
also verifies its returned receipt and expected geometry outcome; a failed
check aborts the run before that sample can be recorded.

`tracemalloc` covers Python-managed allocations only. It does not measure
native allocations made by NumPy, image or GLB parsing libraries, total process
resident memory, or memory used by other processes. These numbers are local
engineering measurements, not a process memory budget. Elapsed time includes
the tracing overhead and should be compared only with the reported repeat
count, fixture sizes and runtime versions in view.

This evidence is limited to inspection and comparison of generated pinned
assets. It does not measure replay, rendering or selective repair, and it does
not establish cross-platform performance. The full continuity acceptance run,
production asset review and any platform comparisons remain separate work.
