# Analysis from the `decompose` command

The normal `decompose` command still creates a manual, source-bound run. Analysis
is opt-in: add `--analysis-backend` to prepare an analysis job as part of that
command. Conflicting options are rejected before the run directory is created.
No path applies proposals or grants semantic approval.

## Manual and disabled analysis

Omitting `--analysis-backend` preserves the established manual result and does
not load or run an analysis backend:

```bash
python scripts/hatch.py decompose --source photo.png --run-dir output/person \
  --origin 'Source attribution and permission' --background keep
python scripts/hatch.py decompose-status --run-dir output/person
python scripts/hatch.py decompose-review-ui --run-dir output/person \
  --destination output/person-review
```

The older `decompose-analyze` command without a backend remains a passive read
of `analysis-request.json`. Analysis job commands take the full job SHA-256
printed by preparation or status.

## Local face and eye proposals

Local inference requires both the backend selection and explicit permission.
Install the optional dependencies separately with
`python -m pip install -r requirements-analysis.txt` when they are available.

```bash
python scripts/hatch.py decompose --source photo.png --run-dir output/person \
  --origin 'Source attribution and permission' --background keep \
  --analysis-backend opencv-haar --enable-analysis
```

This runs the fixed local OpenCV frontal face and eye cascades only. The result
is limited to coarse `face/region` and `face/eye-region` proposals. It does not
segment a complete character or cover animals, robots, limbs, clothing, or
cartoon anatomy; detections can be wrong or absent. These limits are described
in [optional image analysis](decomposition-analysis.md). The offline manual
annotation and review workflow remains available without OpenCV or network
access.

If optional local tools are missing or unusable, the manual decomposition is
retained and can be reviewed as usual. Use the reported job ID and status to
inspect the analysis outcome. For a prepared but not yet run job, resume it
explicitly:

```bash
python scripts/hatch.py decompose-analysis-run --run-dir output/person --job JOB_SHA
python scripts/hatch.py decompose-analysis-status --run-dir output/person --job JOB_SHA
```

A failed or interrupted attempt needs an explicit retry after checking status:

```bash
python scripts/hatch.py decompose-analysis-retry --run-dir output/person --job JOB_SHA
```

Use the exact review or resume command printed by the CLI for the current job
state. Reviewing proposals uses the existing review desk. Applying them, if
wanted, is a separate explicit `decompose-analysis-apply` action and leaves
semantic review pending; it is never part of `decompose` or resume.

## External handoff

`external` only prepares a source-bound request and stops. It does not contact a
service, require a key, incur a charge, or claim that a provider ran. Example:

```bash
python scripts/hatch.py decompose --source photo.png --run-dir output/person \
  --origin 'Source attribution and permission' --background keep \
  --analysis-backend external --enable-analysis \
  --analysis-taxonomy face/region --analysis-taxonomy face/eye-region
python scripts/hatch.py decompose-analysis-status --run-dir output/person --job JOB_SHA
```

Pass the request to an independently authorized analyzer, then ingest its
strictly validated response receipt explicitly:

```bash
python scripts/hatch.py decompose-analysis-ingest --run-dir output/person \
  --job JOB_SHA --receipt response.json
python scripts/hatch.py decompose-analysis-status --run-dir output/person --job JOB_SHA
```

External response metadata is an attributed assertion, not cryptographic proof
of provider identity. Unknown or unsupported taxonomies must not be inferred;
requests and responses are source-bound and validated against the current
analysis taxonomy. The current local taxonomy covers only the coarse face and
eye regions above. No detector category provides semantic approval.

See [optional image analysis and resumable proposals](decomposition-analysis.md)
for response requirements, recovery behavior, and backend limits.
