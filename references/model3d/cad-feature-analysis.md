# CAD feature analysis

`cad_feature_diag.analyze_cad_features(mesh, min_fillet_radius_mm=0.5,
thin_web_threshold_mm=1.0)` is a read-only diagnostic over a native indexed
triangle mesh. Native mesh positions are world-space meters. The
`thin_web_threshold_mm` distance is converted once to meters before comparison;
`min_fillet_radius_mm` is validated but does not set a radius or edge-detection
cutoff. The analyzer does not transform, weld, repair, or otherwise modify the
source mesh.

The returned report has `edges`, `unreliable_edges`, `thin_webs`, and
`thin_web_check` fields. `thin_web_check.status` is `checked` when the bounded
check ran, or `skipped_mesh_limit` when the mesh exceeds its 512-triangle
maximum.

## Edge classifications

The analyzer builds adjacency from indexed, oriented triangle edges. A shared
edge is eligible for a corner classification only when exactly two nondegenerate
triangles reference it in opposite directions. Their face normals and signed
dihedral determine whether the corner is convex or concave. A report includes
the source edge's world endpoints, the dihedral angle, and a categorical
severity (`moderate` or `high`) ranked by dihedral angle only. The validated
`min_fillet_radius_mm` input does not affect these categories and is not
evidence of a measured radius. These are mesh-edge
diagnostics; they do not fit a cylinder or estimate a fillet radius. A single
edge does not provide enough geometric evidence to claim a measured radius.

Boundary edges, edges with more than two incident triangles, and two-face edges
whose winding is inconsistent are reported as uncertain topology conditions.
They are not silently promoted to reliable convex or concave corners. A
degenerate face likewise cannot supply a reliable face normal for classification.
The analyzer does not infer whether a boundary is an intentional open surface
or a missing face.

## Thin-web check

The thin-web check looks for opposing planar patches whose projected footprints
overlap. It uses bounded candidate and overlap work and skips the check when
the mesh has more than 512 triangles. Nearby plates with disjoint projected
footprints do not form a web finding. This is a geometric
proximity diagnostic: it does not establish material connectivity, a solid
interior, manufacturability, or a physical stress result. Coplanarity and
overlap depend on the mesh tessellation and the analyzer's tolerances.

## Scope

This analysis does not fit holes, repair topology, alter subdivision behavior,
or change the existing `extract_subd_quad_cage` contract. Smoothly rounded
geometry can be used as a control for the edge detector, but tessellated
curvature, noisy normals, and coarse sampling can affect its findings. Review
the source geometry and units before treating any diagnostic as a production
decision.
