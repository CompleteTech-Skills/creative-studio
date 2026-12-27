# Collider vertex limit prerequisite (#1054)

At main revision `2438104ee954df7c581f697d3ca8f06d05f35309`, the
collider generator from prerequisite #1051 is absent: there is no
`scripts/model3d_colliders.py` or `tests/test_model3d_colliders.py`. The existing
primitive generator can supply the dense cylinder and spheres in #1054, but it
has no `generate_colliders` API or collider command to extend. Physics contract
validation accepts supplied hull data; it is not a hull generator and does not
prove convexity or manifoldness.

Once #1051 is integrated, its maintainers can add the optional per-hull vertex
limit without changing the unlimited exact-hull default. The implementation
must record the requested limit, whether it was applied, and added volume, and
verify that capped hulls are closed, convex and enclose their source points
within `max_outside_m`. The three dense primitive cases in #1054 need explicit
regression coverage at a limit of 64, alongside the collider test suite and the
compatibility gate. Until then none of those collider acceptance criteria is
established; discovering zero tests is not a passing collider test suite.
