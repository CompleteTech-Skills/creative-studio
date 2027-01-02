# Offline asset credits

`scripts/asset_library_credits.py` creates an offline attribution snapshot from
exact references stored in an `AssetLibrary`. Give it the library folder and
one or more exact references in the form `ID@VERSION#SHA256`. It does not
resolve `latest` or fetch anything from a network.

```sh
python scripts/asset_library_credits.py ./asset-library \
  --reference pet-body@1.0.0#0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef \
  --reference pet-body@1.1.0#abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789 \
  --format json > credits.json

python scripts/asset_library_credits.py ./asset-library \
  --reference pet-body@1.0.0#0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef \
  --format text
```

The digest in each reference binds the selection to the immutable manifest. The
resolver verifies each selected root and its dependency closure. The report
follows declared dependency, provenance-parent, and style references, preserving
the relationship type and which selected roots use each entry. It deduplicates
by exact asset identity, version, and digest: shared entries appear once, while
different versions or digests remain distinct. JSON output is deterministic for
the same library contents and selections; text output presents credits from the
same verified report.

Each entry carries declared attribution, author, publisher, license, allowed
uses, retained evidence identities, and distribution restriction. These are
reproduced declarations, not a legal evaluation or permission inference. The
command does not alter publication state or create a package or archive.

Missing attribution or evidence declarations are reported separately from
verification failures. A missing declaration means the manifest did not provide
that field or evidence reference. An absent, corrupt, or mismatched payload is
a resolver/inspector failure and prevents a complete report; it is not turned
into a missing-declaration warning. The optional source-record field is also
reported when absent. Local source URIs, original source filenames, and private
mutable annotations are omitted; evidence is identified by its portable library
path, role, and digest. The report supports handoff review and does not replace
an owner's rights or publication decision.
