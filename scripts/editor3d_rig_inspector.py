"""Read and edit a locally verified rig pose through native rig owners.

This is a Python editor adapter. It does not change a rig, project history, or
browser state; pose writes use the native pose writer and target a separate file.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

from editor3d_adapters import verify_native_reference
from rig_errors import RigError, require


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def _plain_transform(value):
    return {key: [float(v) for v in channel] for key, channel in value.items()}


class RigPoseInspector:
    """Stable hierarchy and guarded pose operations for one verified local rig."""

    @classmethod
    def open(cls, reference, root, pose=None):
        admission = verify_native_reference(reference, root)
        if admission['owner'] != 'rig' or reference['native_kind'] != 'Rig':
            raise RigError('EDITOR3D_KIND', 'Pose inspection requires a native Rig reference.', stage='editor3d')
        from rig_models import load_rig
        from rig_skeleton import neutral_pose
        instance = cls()
        instance.reference = deepcopy(reference)
        instance.root = Path(root)
        instance.source_sha256 = admission['sha256']
        instance.rig = load_rig(instance.root, verify_source=True,
                                expected_manifest_sha256=instance.source_sha256)
        if pose is None:
            pose = neutral_pose(instance.rig.skeleton)
        elif isinstance(pose, (str, Path)):
            from animation3d_poses import load_pose
            pose = load_pose(instance.rig, pose)
        from animation3d_poses import validate_pose
        instance.pose = validate_pose(instance.rig, pose)
        return instance

    @property
    def pose_sha256(self):
        return _digest(self.pose)

    def _fresh(self, expected_source_sha256, expected_pose_sha256):
        if expected_source_sha256 != self.source_sha256 or expected_pose_sha256 != self.pose_sha256:
            raise RigError('EDITOR3D_STALE', 'The rig or pose changed; reopen and reapply the edit.', stage='editor3d')
        admission = verify_native_reference(self.reference, self.root)
        if admission['sha256'] != self.source_sha256:
            raise RigError('EDITOR3D_STALE', 'The source rig changed; reopen before editing.', stage='editor3d')
        from rig_models import load_rig
        # Re-read all immutable source inventory and evidence before mutation.
        self.rig = load_rig(self.root, verify_source=True,
                            expected_manifest_sha256=self.source_sha256)

    def snapshot(self):
        from rig_skeleton import evaluate_fk
        world = evaluate_fk(self.rig.skeleton, self.pose)
        overrides = self.pose.get('bones', {})
        hierarchy = []
        for bone in self.rig.skeleton['bones']:
            local = {**bone['rest'], **overrides.get(bone['id'], {})}
            hierarchy.append({'id': bone['id'], 'parent': bone['parent'],
                              'local': _plain_transform(local),
                              'evaluated': world[bone['id']].tolist(),
                              'locked': False})
        constraints = self.rig.manifest.get('controllers', {}).get('constraints', [])
        controls = []
        for constraint in constraints:
            supported = constraint.get('type') in ('hinge', 'ball', 'swing-twist', 'locked', 'translation', 'scale')
            controls.append({'id': constraint['id'], 'bone': constraint['bone'],
                'type': constraint['type'], 'enabled': supported,
                'reason': None if supported else 'Constraint type is not editable by animation3d_poses.'})
        meshes = []
        for mesh in self.rig.geometry.meshes:
            morphs = []
            for name in mesh.morphs:
                morphs.append({'name': name,
                    'value': self.pose.get('morphs', {}).get(mesh.id, {}).get(name, mesh.morph_defaults.get(name, 0.)),
                    'enabled': True, 'reason': None})
            meshes.append({'id': mesh.id, 'name': mesh.name, 'morphs': morphs})
        return {'source_sha256': self.source_sha256, 'pose_sha256': self.pose_sha256,
                'rig_id': self.rig.manifest['id'], 'hierarchy': hierarchy,
                'meshes': meshes, 'constraints': controls}

    def _apply(self, operation, *, expected_source_sha256, expected_pose_sha256, **kwargs):
        self._fresh(expected_source_sha256, expected_pose_sha256)
        self.pose = operation(self.rig, self.pose, **kwargs)
        return self.snapshot()

    def edit(self, *, bones=None, morphs=None, locked_bones=(), symmetric=False, approved=False,
             expected_source_sha256, expected_pose_sha256):
        from animation3d_poses import edit_pose
        return self._apply(edit_pose, expected_source_sha256=expected_source_sha256,
            expected_pose_sha256=expected_pose_sha256, bones=bones, morphs=morphs,
            locked_bones=locked_bones, symmetric=symmetric, approved=approved)

    def mirror(self, *, approved=False, mapping=None, morph_mapping=None, locked_bones=(),
               expected_source_sha256, expected_pose_sha256):
        from animation3d_poses import mirror_pose
        return self._apply(mirror_pose, expected_source_sha256=expected_source_sha256,
            expected_pose_sha256=expected_pose_sha256, approved=approved, mapping=mapping,
            morph_mapping=morph_mapping, locked_bones=locked_bones)

    def reset(self, *, locked_bones=(), expected_source_sha256, expected_pose_sha256):
        from animation3d_poses import reset_pose
        return self._apply(reset_pose, expected_source_sha256=expected_source_sha256,
            expected_pose_sha256=expected_pose_sha256, locked_bones=locked_bones)

    def save(self, path, *, expected_source_sha256, expected_pose_sha256):
        self._fresh(expected_source_sha256, expected_pose_sha256)
        target = Path(path)
        rig_root = self.root.resolve()
        resolved_target = target.resolve()
        require(not resolved_target.is_relative_to(rig_root), 'EDITOR3D_POSE_PATH',
                'A pose must be saved outside the rig source directory.')
        from animation3d_poses import save_pose
        save_pose(self.rig, target, self.pose)
        return target
