# Compare Director graph revisions

Use `scripts/director_graph_review.py` to compare two local Director bundles
created by `demonstrate_director_graph.py`. Each bundle must contain the
`request.json` and `graph.json` emitted by a successful compile, along with the
pinned plan, capability and resolution inputs and their referenced files. The
review revalidates each pinned plan and graph through `director_graph.traceability`
before comparing requirement bindings and graph impact.

## Runnable unchanged comparison

From the repository root, compile a synthetic local plan, copy that exact
compiled bundle to represent an unchanged branch, and compare the two:

```bash
python scripts/demonstrate_director_graph.py --destination output/director-review-old
cp -R output/director-review-old output/director-review-new
python scripts/director_graph_review.py --previous output/director-review-old --current output/director-review-new
```

The final command writes deterministic JSON to standard output. Requirements
show their test, evidence references and affected node IDs, with classifications
for removed requirements, changed test or evidence bindings, and unchanged
bindings. Nodes distinguish direct changes, downstream invalidation and
unaffected work. A downstream classification includes a dependency path derived
from both revisions' edges, so a removed or rewired edge remains visible in the
explanation. A requirement with no associated node is still represented.

For a real revision comparison, prepare and compile the revised plan in a
separate bundle using the same compiler input rules as
[`director-graph.md`](director-graph.md). Keep every ArtifactRef pinned to its
exact local bytes. Then pass the two bundle directories to the same review
command. A changed source file that no longer matches its pinned digest, a graph
that differs from a verified compilation, or another invalid bundle is rejected
rather than reported as a valid comparison.

This command is read only. It reports what compiled plans and their declared
dependencies imply for fresh evidence; it does not execute a native job, verify
runtime outputs, or approve a revision. Compilation and comparison do not claim
rendering, production completion or artistic acceptance. Execution and approval
remain with their existing native owners and reviewers.
