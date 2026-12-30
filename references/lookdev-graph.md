# CPU evaluation of typed material graphs

`lookdev_graph.py` evaluates the supported subset of a registered material
graph at caller supplied sample locations. It is a deterministic CPU contract
evaluator. It does not render a shader, decode texture files, claim renderer
support, or change graph/schema validation and render policy ownership in
`lookdev_contracts.py`.

## Resolution and compilation

Call `evaluate_material_graph(registry, material_reference, sample_locations,
sampler=None, max_depth=64, max_work=10000)`. It returns one surface dictionary
per location, in the supplied order. The evaluator obtains the effective
material via `Registry.effective_material()`, so an inherited instance or
variant's graph selection and surface overrides are respected. The registry continues to own
resource identity, byte/hash verification, inheritance, and graph structural
validation. Evaluation does not rewrite source resources or their original
serialized graph bytes.

Only nodes reachable from the selected graph's declared output are compiled.
Compilation checks the supported node and socket forms, visits dependencies
before their consumers, and records each reachable node once; shared inputs
therefore have one compiled operation. Both dependency depth and total work
are explicitly bounded. Cycles and malformed or unsupported reachable inputs
are reported as errors. Unreachable nodes do not affect a sample result.

## Evaluated values

The evaluator handles `constant-float` and `constant-color`, scalar
`multiply-float` and `clamp-float`, linear-light `mix-color`, texture samples,
and `principled-output`. Clamp limits a scalar to [0,1]. Color constants are
converted from their declared encoding to linear-sRGB; mixing uses linear
components. Principled output applies supplied graph inputs to the supported
surface fields and uses the effective material surface for other supported
fields. It returns data describing a surface; it does not shade or rasterize
it.

Texture nodes consume caller-provided verified samples through the optional
`sampler` callable. The callable receives `(texture_reference, location,
channels)` and returns the selected scalar or color sample. The evaluator does
not open paths or decode image bytes.
Each node's declared `channels` selects exactly one scalar channel (`r`, `g`,
`b`, or `a`) or a color tuple (`rgb` or `rgba`). A scalar sample feeds the
`value` socket and must be normalized to [0,1]. A color sample feeds
`color`; color selections require a declared color texture. Missing samples,
wrong channel shapes, or unsupported inputs are errors. The evaluator gathers
reachable graph errors before returning a surface, so it does not return a
partial result when a required sample is absent.

Arithmetic remains finite and within the contract's +/-1e9 intermediate
bound. Physical surface fields and mix factors must satisfy their declared
ranges; use an explicit clamp where needed. These checks complement the
registry's static graph range validation and do not replace it.

## Scope and coverage

This API evaluates values at provided locations; it does not generate
locations, apply UV transforms, sample a texture file, implement arbitrary
swizzles, or execute unsupported graph nodes. It does not alter compatibility
policy results or make renderer capability claims.

`tests/test_lookdev_graph.py` covers hand-calculated mixed colors, shared
subgraphs, inherited graph choice, bounded arithmetic, texture channel
selection, and missing texture data. Passing these tests establishes only
these CPU evaluator semantics. Blender rendering, baking, visual equivalence,
and production approval remain outside this offline evaluator.
