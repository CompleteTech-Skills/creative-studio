# Conservative rig and bind comparison

`compare_assets(root, left, right)` performs two fresh inspections and compares
only the skeleton and bind evidence projected into those receipts. The result
is tied to the canonical SHA-256 of each inspection. Reasons identify the
receipt side and the relevant compared evidence, so a caller can trace a
finding back to the exact inspected inputs. Caller supplied summaries or
previous comparison results do not replace either inspection.

## Meaning of compatibility

A positive exact result means the available inspected evidence establishes the
same skeleton structure and compatible bind data for the compared skins. The
comparison checks root and parent relationships, rest transforms, projected
role evidence, joint ordering, and inverse bind matrices. A bind matrix is
compared only when both records declare compatible coordinate spaces. The
current space labels distinguish normalized importer rest space from saved
native rest space; those labels do not authorize conversion between them.

Bone positions in the receipt are stable inspection indices, not identity
keys. Equal indices, names, mesh fingerprints, or descriptive metadata alone
never establish rig identity. The comparison uses structure and measured
transforms, with role fingerprints as supporting evidence. Ordering is
meaningful for skin joint lists and their corresponding inverse bind entries.
Geometry fingerprints pair skinned meshes across inspections. Bind compatibility
remains unverified if the sets of skinned mesh fingerprints differ or either
inspection contains duplicate mesh fingerprints. Moving a vertex can prevent
pairing even when the joint order and inverse bind matrices are unchanged.

The result distinguishes three cases:

- **Established match:** all required evidence is present and the compared
  hierarchy, rest, role evidence, order, and compatible-space binds agree.
- **Observed difference:** both sides provide comparable evidence and a
  checked property differs. Reasons identify that property and both inspection
  hashes.
- **Unknown or incomparable:** evidence is missing, there is no comparable
  skin/bind record, or bind spaces differ. This is not reported as an observed
  mismatch and cannot establish compatibility.

Skin weights are reported independently. A weight difference does not by
itself change skeleton or bind compatibility, and a compatible bind does not
establish equivalent deformation. Semantic equivalence stays `unverified`;
visual approval stays false and visual review remains required.

## Scope

Only saved rig inspections provide the source evidence fingerprints used to
pair bones. If either input is a direct GLB or glTF import, skeleton and bind
compatibility remain `unverified` even for identical files.

The comparison does not infer approved retarget mappings, convert between
bind spaces, assess animation playback, judge deformation quality, perform
visual review, or set capability policy. Those decisions require their own
interfaces and evidence.
