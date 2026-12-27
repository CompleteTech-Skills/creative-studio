# Vector 2D shared contracts: prerequisite status

At main revision `2438104e`, the vector rig and clip implementations required by
issue #995 are not present. In particular, the tree has no
`scripts/vector_rig2d_contracts.py`, `scripts/vector_rig2d.py`,
`scripts/vector_clip2d_contracts.py`, or `scripts/vector_clip2d.py`; it also has
no matching vector 2D contract tests. The schema generator does not import either
contract. The existing 3D rig contracts are a separate interface.

After the owners of #951 and #979 provide those prerequisites, the implementer
of #995 can extract their shared record schemas, validation and document reading,
then add the cross-contract easing and limit checks. The four schema byte
comparisons, command-specific errors and stages, and standard-library import
isolation must be verified against those implementations. This status does not
establish any of those acceptance criteria.
