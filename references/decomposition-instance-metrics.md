# Decomposition visible-instance metrics

`decomposition_instance_metrics.instance_metrics` measures whether automatic
proposals identify the reviewed visible instances of each exact label. It
complements `decomposition_quality.semantic_label_metrics`: label counts alone
cannot tell whether two predicted eyes cover the same reviewed eye. It also
reuses `decomposition_quality.binary_mask_metrics` for source-space mask
measurements. This module measures supplied annotations; it does not decide
whether a label or mask is supported by an image, and it never grants semantic
approval.

## Inputs and matching

Call `instance_metrics(reference, proposal, threshold=..., max_pixels=...,
max_assignment_work=...)`. Each input is a mapping with a `source_identity`, a
`canvas_size` pair `(width, height)`, and a `parts` list. Each part has an exact
`label` and a binary grayscale PIL `L` `mask` on that canvas. The two source
identities and canvas dimensions must agree. Masks are not resized. Invalid,
non-binary, or mismatched masks are rejected, including masks on records that
would otherwise remain unmatched.

The caller declares an IoU threshold in the inclusive range `[0, 1]`. Within
each reviewed label, visible instances are paired one to one by mask IoU; only
pairs meeting the threshold can match. The assignment maximizes total IoU, with
stable deterministic tie resolution. Input order does not affect the result:
instances are canonically ordered by exact label and mask bytes, and the
`reference_index` and `proposal_index` in each match refer to these canonical
orders. A predicted instance can therefore never claim the same reviewed
instance twice. Labels are exact strings: instances
with different labels never match even when their pixels are identical.
Disconnected markings remain one instance when supplied as one mask; this
metric does not infer instances by splitting connected components.

The function bounds pixel work with `max_pixels`, counting validation of each
provided mask and each same-label candidate pair's overlap scan. It bounds
assignment work with `max_assignment_work`, charging the cube of the padded
matrix dimension (`reference count + proposal count`) per label before solving.
Inputs over either bound fail before candidate overlap or assignment work.
Callers should retain the module defaults unless they have a documented reason
to choose tighter limits.

The unscored label sentinels are `unknown` and `uncertain`, compared after
trimming and lowercasing. Other labels are exact categories. The module cannot
infer whether a new or misspelled label was intended to be unknown; callers
must use one of these sentinels for withheld labels.

## Results

The result reports matched pairs and their IoU, plus per-label and aggregate
counts for reviewed instances, proposed instances, matches, misses, and extra
predictions. Per-category precision and recall use the one-to-one matches as
true positives. `label_count_metrics` includes the repeated-label count
comparison from `decomposition_quality.semantic_label_metrics`; it is a
diagnostic and does not replace spatial matching. A zero prediction denominator
yields `null` precision; a zero reviewed-instance denominator yields `null`
recall. Empty masks do not count as perfect matches: the reused binary mask
metrics report an undefined IoU for an empty/empty pair. Unknown or uncertain
labels are reported in separate unscored totals and do not enter scored
denominators. The output is measurement only and has no semantic approval field
set to true.

## Tests and evaluation scope

Run the focused fixture suite from the repository root:

```bash
python -m unittest discover -s tests -p 'test_decomposition_instance_metrics.py'
```

These tests exercise metric behavior on constructed masks. Their results are
fixture measurements, not real-image evaluation or evidence that a model
understands character parts. Real-image evaluation needs independently reviewed
visible instances, a frozen threshold, rights-cleared held-out sources, and
separate reporting of unknowns and category coverage. Follow the
[automatic decomposition quality protocol](decomposition-quality-protocol.md);
do not mix fixture and real-image results or treat overlap as proof of semantic
correctness.
