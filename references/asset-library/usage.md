# Direct project version usage

`scripts/asset_library_usage.py` reports the current direct asset bindings for
an explicitly supplied, bounded list of project IDs. It reads each project's
current slot snapshot through `ScopedResolver.bindings()` from
`scripts/asset_library_versions.py`. Configure the project library and all
named asset libraries explicitly, then provide the project IDs to inspect. The
report does not infer projects from library contents or search for other
consumers.

```sh
python scripts/asset_library_usage.py \
  --library shared=/path/to/shared-library \
  --project-library shared \
  --project-id scene-a --project-id scene-b
```

Each binding records its project, slot, library name, exact asset reference
(including version and digest), and project binding revision. Entries are
grouped by exact reference so the projects and slots using one immutable
version can be reviewed together. Lifecycle information is read from the
corresponding configured library when available; it identifies the selected
version and whether that exact version is deprecated. A deprecation or a later
promotion does not rewrite a project's pinned reference.

When the supplied projects bind different exact versions of the same asset
identity, the report calls out that version split and preserves each binding
as recorded. It never silently upgrades or reselects a binding. A binding that
cannot be resolved from its named library is reported as unresolved, with the
project and slot retained for follow-up. An unresolved binding is not an
unused asset. The report describes only direct uses found in the supplied
projects; absence from this report does not prove that an asset is unused
elsewhere.

An empty project is represented as a supplied project with no current slot
bindings. The unused list compares all exact references in the configured
library roots with bindings in the supplied project set; it says nothing about
projects outside that set. Project IDs are explicit and bounded by the report
interface (up to 256 IDs) so a caller can choose the scope before reviewing or
sharing the result.

This is an inspection report. It does not traverse reverse dependencies,
propose replacements, collect or delete assets, or perform any write operation.
Use the existing project binding and asset lifecycle APIs separately when a
change is intended, with their revision checks and exact-reference rules.
