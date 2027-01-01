"""Read-only impact reports for verified Scene3D snapshot closures."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from rig_errors import RigError
from scene3d_contracts import all_refs, canonical_bytes, load_project
from scene3d_example import build_example
import scene3d_snapshot
import scene3d_snapshot_impact


class Scene3DSnapshotImpactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / 'source'
        build_example(self.source)

    def tearDown(self):
        self.temp.cleanup()

    def snapshot(self, source, name):
        destination = self.root / name
        scene3d_snapshot.snapshot_project(source, destination)
        return destination

    def refresh_dependency_lock(self, source, project):
        """Rebuild the fixture lock from the exact refs in its current files."""
        def refresh_refs(value):
            if isinstance(value, dict):
                target = refs_by_path.get(value.get('path'))
                if target and value.get('kind') == target['kind']:
                    return deepcopy(target)
                return {key: refresh_refs(child) for key, child in value.items()}
            if isinstance(value, list):
                return [refresh_refs(child) for child in value]
            return value

        def current_refs():
            found = {}
            for path in source.rglob('*.json'):
                if path.name == 'project.json':
                    continue
                try:
                    document = json.loads(path.read_bytes())
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if document.get('kind', '').startswith('scene3d-'):
                    relpath = path.relative_to(source).as_posix()
                    found[relpath] = dict(
                        kind=document['kind'], id=document['id'], version=document['version'],
                        path=relpath, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            return found

        # Propagate immutable child hashes through each manifest layer until
        # every on-disk ref matches the bytes it names.
        for _ in range(1 + sum(1 for _ in source.rglob('*.json'))):
            refs_by_path = current_refs()
            changed = False
            for relpath in refs_by_path:
                path = source / relpath
                document = json.loads(path.read_bytes())
                refreshed = refresh_refs(document)
                if refreshed != document:
                    path.write_bytes(canonical_bytes(refreshed))
                    changed = True
            if not changed:
                break
        refs_by_path = current_refs()
        project = refresh_refs(project)
        unlocked = deepcopy(project)
        unlocked['dependency_lock'] = []
        refs = list(all_refs(unlocked))
        for path in source.rglob('*.json'):
            if path.name == 'project.json':
                continue
            try:
                document = json.loads(path.read_bytes())
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            refs.extend(all_refs(document))
        typed_refs = [r for r in refs if 'kind' in r]
        by_identity = {(r['kind'], r['id'], r['version']): r for r in typed_refs}
        project['dependency_lock'] = [by_identity[key] for key in sorted(by_identity)]
        return project

    def alter_shot_source(self, name, *, remove=False):
        """Prepare a valid source revision with one shot changed or removed."""
        source = self.root / name
        shutil.copytree(self.source, source)
        bundle = load_project(source)
        project = deepcopy(bundle['project'])
        original_ref = project['shots'][0]
        if remove:
            project['shots'] = []
            project['dependency_lock'] = [r for r in project['dependency_lock']
                                          if not (r.get('kind') == 'scene3d-shot' and
                                                  r.get('id') == original_ref['id'])]
            (source / original_ref['path']).unlink()
            render_refs = [r for r in project['dependency_lock'] if r.get('kind') == 'scene3d-render']
            project['dependency_lock'] = [r for r in project['dependency_lock']
                                          if r.get('kind') != 'scene3d-render']
            for render_ref in render_refs:
                (source / render_ref['path']).unlink(missing_ok=True)
            # Scene membership is part of the verified closure as well. Publish
            # its updated immutable reference so the source remains loadable.
            scene_ref = project['scenes'][0]
            scene = deepcopy(bundle['documents'][scene_ref['path']])
            scene['shots'] = []
            scene_payload = canonical_bytes(scene)
            updated_scene_ref = dict(scene_ref, sha256=hashlib.sha256(scene_payload).hexdigest())
            (source / scene_ref['path']).write_bytes(scene_payload)
            project['scenes'] = [updated_scene_ref]
            project['dependency_lock'] = [updated_scene_ref if r == scene_ref else r
                                          for r in project['dependency_lock']]
        else:
            shot = deepcopy(bundle['documents'][original_ref['path']])
            shot['name'] = 'Edited shot input'
            shot['version'] = '1.0.1'
            payload = canonical_bytes(shot)
            new_path = 'versions/example-shot/1.0.1.json'
            (source / new_path).parent.mkdir(parents=True)
            (source / new_path).write_bytes(payload)
            ref = dict(original_ref, version='1.0.1', path=new_path,
                       sha256=hashlib.sha256(payload).hexdigest())
            (source / original_ref['path']).unlink()
            project['shots'] = [ref]
            def replace_reference(value):
                if isinstance(value, dict):
                    if value == original_ref:
                        return deepcopy(ref)
                    return {key: replace_reference(child) for key, child in value.items()}
                if isinstance(value, list):
                    return [replace_reference(child) for child in value]
                return value
            for path, document in bundle['documents'].items():
                if path == original_ref['path']:
                    continue
                changed = replace_reference(document)
                if changed != document:
                    (source / path).write_bytes(canonical_bytes(changed))
            project = replace_reference(project)
            project['dependency_lock'] = [r for r in project['dependency_lock']
                                          if not (r.get('kind') == 'scene3d-shot' and
                                                  r.get('id') == original_ref['id'])]
        project = self.refresh_dependency_lock(source, project)
        (source / 'project.json').write_bytes(canonical_bytes(project))
        load_project(source)
        return source

    def edit_shared_asset_source(self, name):
        """Publish a new asset identity used by the scene, shot and prefab."""
        source = self.root / name
        shutil.copytree(self.source, source)
        bundle = load_project(source)
        old_ref = next(r for r in bundle['project']['assets'] if r['id'] == 'triangle')
        asset = deepcopy(bundle['documents'][old_ref['path']])
        asset['version'] = '1.0.1'
        asset['name'] = 'Edited shared triangle asset'
        payload = canonical_bytes(asset)
        new_path = 'versions/triangle/1.0.1.json'
        (source / new_path).parent.mkdir(parents=True)
        (source / new_path).write_bytes(payload)
        new_ref = dict(old_ref, version='1.0.1', path=new_path,
                       sha256=hashlib.sha256(payload).hexdigest())

        def replace_reference(value):
            if isinstance(value, dict):
                if value == old_ref:
                    return deepcopy(new_ref)
                return {key: replace_reference(child) for key, child in value.items()}
            if isinstance(value, list):
                return [replace_reference(child) for child in value]
            return value

        for path, document in bundle['documents'].items():
            if path == old_ref['path']:
                continue
            changed = replace_reference(document)
            if changed != document:
                (source / path).write_bytes(canonical_bytes(changed))
        project = replace_reference(bundle['project'])
        project = self.refresh_dependency_lock(source, project)
        (source / 'project.json').write_bytes(canonical_bytes(project))
        load_project(source)
        return source

    def test_identical_verified_snapshots_are_deterministic_and_read_only(self):
        before = self.snapshot(self.source, 'before')
        after = self.snapshot(self.source, 'after')
        before_bytes = {p.relative_to(before): p.read_bytes() for p in before.rglob('*') if p.is_file()}
        after_bytes = {p.relative_to(after): p.read_bytes() for p in after.rglob('*') if p.is_file()}
        first = scene3d_snapshot_impact.impact_report(before, after)
        second = scene3d_snapshot_impact.impact_report(before, after)
        self.assertEqual(first, second)
        self.assertEqual(first['changes'], [])
        self.assertEqual(before_bytes, {p.relative_to(before): p.read_bytes() for p in before.rglob('*') if p.is_file()})
        self.assertEqual(after_bytes, {p.relative_to(after): p.read_bytes() for p in after.rglob('*') if p.is_file()})

    def test_shot_only_edit_names_its_shot_and_typed_dependency_path(self):
        changed_source = self.alter_shot_source('shot-edited')
        before = self.snapshot(self.source, 'shot-before')
        after = self.snapshot(changed_source, 'shot-after')
        report = scene3d_snapshot_impact.impact_report(before, after)
        shot_changes = [c for c in report['changes'] if 'example-shot' in c['affected_shots']]
        self.assertTrue(shot_changes)
        self.assertTrue(any(c['dependency_paths'] for c in shot_changes))

    def test_removed_shot_is_reported_as_removed_for_that_shot(self):
        changed_source = self.alter_shot_source('shot-removed', remove=True)
        before = self.snapshot(self.source, 'removed-before')
        after = self.snapshot(changed_source, 'removed-after')
        report = scene3d_snapshot_impact.impact_report(before, after)
        removed = [c for c in report['changes'] if c['status'] == 'removed']
        self.assertTrue(any(c['path'].endswith('example-shot.json') and c['affected_shots'] == ['example-shot'] for c in removed))

    def test_shared_asset_edit_is_attributed_to_referencing_shot(self):
        changed_source = self.edit_shared_asset_source('shared-asset-edited')
        before = self.snapshot(self.source, 'asset-before')
        after = self.snapshot(changed_source, 'asset-after')
        report = scene3d_snapshot_impact.impact_report(before, after)
        asset_changes = [c for c in report['changes'] if c['path'].endswith('1.0.1.json')]
        self.assertTrue(asset_changes)
        self.assertTrue(any('example-shot' in c['affected_shots'] and c['dependency_paths']
                            for c in asset_changes))

    def test_corrupt_nested_bytes_refuse_incomplete_closure(self):
        before = self.snapshot(self.source, 'corrupt-before')
        after = self.snapshot(self.source, 'corrupt-after')
        asset_path = load_project(after)['documents']['example-scene.json']['dependencies'][0]['path']
        payload = (after / asset_path).read_bytes()
        (after / asset_path).write_bytes(payload + b'corrupt')
        with self.assertRaises(RigError):
            scene3d_snapshot_impact.impact_report(before, after)

    def test_project_manifest_only_change_does_not_invalidate_unrelated_scene(self):
        before = self.snapshot(self.source, 'manifest-before')
        changed_source = self.root / 'manifest-edit'
        shutil.copytree(self.source, changed_source)
        bundle = load_project(changed_source)
        project = deepcopy(bundle['project'])
        project['name'] = 'Renamed project only'
        (changed_source / 'project.json').write_bytes(canonical_bytes(project))
        after = self.snapshot(changed_source, 'manifest-after')
        report = scene3d_snapshot_impact.impact_report(before, after)
        self.assertFalse(any(c['affected_shots'] for c in report['changes']))


if __name__ == '__main__':
    unittest.main()
