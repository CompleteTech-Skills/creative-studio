# Director local asset resolution

`AssetResolver.resolve` is a read-only local assessment for validated Director
asset specifications. It consumes a pinned registry snapshot whose entries bind
candidate artifacts to exact `AssetLibrary` references. It does not search the
filesystem or the network, acquire assets, call providers, generate derivatives,
change library admission policy, or edit a project.

## Supported policy subset

The resolver checks each specification against the pinned candidates and
rejects duplicate specification references at the request boundary.
It verifies a candidate by resolving its exact reference through the
`AssetLibrary` owner; the registry's claims alone are not trusted. Candidate
artifacts and their hashes are then checked with Director's artifact contracts.
The check covers identity, declared formats, units, required capabilities,
license and requested use constraints, provenance, and fixture status. A
candidate must satisfy the request's explicit constraints to be selected.
The supported `license_policy` is a single requested use token checked against
the asset's declared `allowed_uses`; this does not interpret legal language or
establish redistribution rights. Distribution requests also require a cleared
publication distribution state, which the current metadata contract does not
provide by default.

The supported result is a deterministic resolution plan with one outcome for
each request specification, ordered candidate evidence, and a reason for every
requirement. Equivalent candidate orderings produce the same plan. Duplicate
specification references are rejected as ambiguous. Reasons retain the
difference between:

- no matching candidate being present in the snapshot;
- candidate bytes being inaccessible or failing exact-byte verification;
- a record being present but incompatible with a requirement; and
- a technically compatible candidate lacking the required review.

Stale hashes and other record inconsistencies remain explicit failures; they are
not silently repaired or treated as absence. Prohibited uses, including license
or distribution conflicts, cannot be selected as reusable candidates. A fixture
is reported as a fixture and is not promoted to production evidence by
resolution.

The resolution plan is validated against the original request with
`director_contracts`. This establishes request/plan contract consistency, not
the truth of unsupported external claims or a completed production outcome.

## Review and authority

Asset Library metadata declares assets unreviewed. Successful byte and contract
verification establishes only that the referenced local records satisfy the
implemented technical checks. It does not grant use authorization, prove
redistribution rights, or establish artistic or human approval. A candidate
whose required review is absent stays explicitly unreviewed and requires the
appropriate owner or reviewer to supply that evidence through the existing
review process.

This slice does not implement acquisition claims or reconciliation, search
indexing, provider access, admission-policy changes, legal interpretation,
geometry revalidation beyond the existing owners' checks, or review recording.
Those remain with their existing authorities and reviewers.
