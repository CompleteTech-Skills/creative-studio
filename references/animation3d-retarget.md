# Animation3D native pose retargeting

The `animation3d_retarget.retarget_pose(document, source_pose,
base_directory=...)` adapter supports one rest-relative native pose. It resolves
both exact rig files through the native rig loader, checks each declared
skeleton signature against its canonical skeleton document, and requires
explicit source and target rest-pose identities. It verifies the document's
bone mapping, rotation offsets and scale policy against the native profile
model, then reuses `rig_retarget.build_retarget_profile` and
`rig_retarget.retarget_pose`.

## Supported case

Use native rigs with the same semantic archetype and a complete one-to-one
bone mapping. The root must map to the target root. Mapping weights must be
absent or exactly one; fractional weighting is not supported by the native
pose retargeter. Rotation offsets must match the profile's rest-relative
orientation offsets, and the scale policy must be the measured character
height ratio. Other root policies, explicit or leg-length scales, contacts,
end-effector preservation promises and IK correction are rejected because
the adapter does not execute them. Missing bones follow the document's
declared `missing_bone_policy`; permitted omissions are returned with the
result.

The result contains a validated, detached target pose and measured root
displacement. It does not alter either loaded rig, the native calibration, the
input pose or any source file. Clip formats and multi-frame retargeting are
outside this interface.

## Example and checks

The focused test builds two native fixture rigs with different measured
heights and a nontrivial rotation in the target rest pose. It retargets a
source pose, evaluates the target through native FK and skinning, then measures
and asserts a posed vertex displacement. It also supplies a changed skeleton
signature and an invalid mapping, and asserts that each is rejected. The test
snapshots the source pose, rigs and calibration to confirm these inputs remain
unchanged.

Run the focused contract suite in the repository's rig-test environment:

```sh
python -m unittest discover -s tests -p 'test_animation3d_retarget.py'
```

These tests exercise local native math and geometry. They do not establish
visual approval or production suitability; artistic review remains with the
project owner.
