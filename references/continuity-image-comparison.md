# Continuity image comparison

`VisualComparisonOwner` registers the existing `visual_regression.compare_images`
measurement as the `visual-comparison` capability and the
`measured-image-comparison` implementation. It binds one reference image and
one candidate image to the exact pointers captured at registration. Both
sources must be present in each admitted check's `inputs`; a role cannot be
swapped or inferred from an untrusted request.

The owner reads verified source bytes and compares snapshots made from those
bytes. It checks the encoded byte and decoded pixel memory budgets before
comparison, and repeats the same comparison under the admission reservation.
Different dimensions are retained as a failed comparison input with the
measured dimensions and exact source identities. The recorded evidence is
bounded and includes both source identities, the threshold, Pillow and NumPy
versions, and the measured MAE, RMSE, SSIM, maximum channel delta, and percent
of pixels over threshold. The comparator measures straight RGBA channels,
including alpha. It does not decide whether the result is acceptable.

Constructing the owner runs a real probe and retains its evidence in the
caller-owned evidence directory. Admission runs the comparison again while
the owner's reservation is held. A successful measurement reports
`visual-metrics`; admission still returns `needs_visual_review`, keeps
`visual-approval` unsatisfied, and leaves `visual_approval` false even when
the images are identical. A source changed after probing fails its exact
pointer check. Resource or rights refusals remain admission gates, and other
checks in the same request can still run independently.

## Python registration

The trusted host creates the owner and supplies its pinned source pointers in
the check. `project.json` below represents the caller's exact project revision;
all paths are relative to the project root.

```python
from continuity_capabilities import Admission, Policy
from continuity_capability_owners import pointer
from continuity_image_comparison import VisualComparisonOwner

root = project_root
owner = VisualComparisonOwner(
    root, 'reference.png', 'candidate.png', 'evidence', threshold=0,
)
request = {
    'schema_version': '1.0.0',
    'kind': 'continuity-capability-request',
    'request_id': 'compare-local-masters',
    'project_revision': pointer(root, root / 'project.json', kind='project-revision'),
    'checks': [{
        'id': 'compare-reference-and-candidate',
        'capability': 'visual-comparison',
        'schema_version': '1.0.0',
        'inputs': list(owner.bound.values()),
        'input_types': ['reference-image', 'candidate-image'],
        'output_types': ['visual-metrics'],
        'resources': {
            'memory_bytes': 256 * 1024 * 1024,
            'disk_bytes': 8 * 1024 * 1024,
            'cpu_seconds': 30,
            'gpu_bytes': 0,
            'concurrency': 1,
        },
        'required_fields': ['visual-metrics'],
        'allow_fallback': True,
        'gpu_required': False,
        'needs_visual_approval': True,
    }],
}
admission = Admission(
    root,
    policy=Policy(asset_rights=True,
                  allowed_owners=frozenset({'hatch-visual-comparison'})),
    owners=[owner],
)
result = admission.run(request)
```

The host must provide rights for both image masters, the owner allowlist, an
offline policy, resource ceilings, and an existing evidence directory inside
the project boundary. Keep the request's role pointers identical to the values
in `owner.bound`. The result's metrics support review;
only the existing review authority can record visual approval.
