"""Actual snapshot source revision binding, and what a snapshot leaves out after an edit."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from rig_errors import RigError
from scene3d_example import build_example
from scene3d_contracts import MAX_DOCUMENT_BYTES, canonical_bytes, load_project
from scene3d_graph import SceneGraph
import scene3d_snapshot

RIG_GATE = 'workflow:scene3d-service.yml'

class SourceRevisionSnapshots(unittest.TestCase):
    def test_expected_raw_root_hash_admits_exact_source_and_preserves_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';expected=build_example(source)
            digest=hashlib.sha256((source/'project.json').read_bytes()).hexdigest()
            receipt=scene3d_snapshot.snapshot_project(source,root/'published',expected_project_sha256=digest)
            self.assertEqual(load_project(root/'published')['status'],'hash-and-contract-verified')
            self.assertEqual(load_project(source)['inventory'],expected['inventory'])
            self.assertEqual(hashlib.sha256((source/'project.json').read_bytes()).hexdigest(),digest)
            self.assertEqual(receipt['status'],'complete-byte-and-contract-verified')

    def test_valid_foreign_root_rejected_before_copy_or_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';build_example(source)
            expected=hashlib.sha256((source/'project.json').read_bytes()).hexdigest()
            document=load_project(source)['project'];document['name']='Valid foreign revision'
            (source/'project.json').write_bytes(canonical_bytes(document));foreign=load_project(source)['inventory']
            with patch.object(scene3d_snapshot,'read_source_bytes',wraps=scene3d_snapshot.read_source_bytes) as reader:
                with self.assertRaises(RigError) as caught:
                    scene3d_snapshot.snapshot_project(source,root/'rejected',expected_project_sha256=expected)
                reader.assert_not_called()
            self.assertEqual(caught.exception.report['code'],'SCENE3D_SOURCE_CHANGED')
            self.assertFalse((root/'rejected').exists())
            self.assertEqual(load_project(source)['inventory'],foreign)
            self.assertEqual(sorted(p.name for p in root.iterdir()),['source'])

    def test_graph_requires_exact_source_digest_before_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'source'
            bundle = build_example(source)
            graph = SceneGraph.from_bundle(bundle, 'example-scene.json')

            with patch.object(scene3d_snapshot, 'load_project') as loader:
                with self.assertRaises(RigError) as caught:
                    scene3d_snapshot.snapshot_project(source, root/'rejected', graph, scene_path='example-scene.json')
                loader.assert_not_called()
            self.assertEqual(caught.exception.report['code'], 'SCENE3D_SOURCE_CHANGED')
            self.assertEqual(sorted(p.name for p in root.iterdir()), ['source'])

    def test_snapshot_preserves_scene3d_manifest_name_profile(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'source'
            bundle = build_example(source)
            project = bundle['project']
            animation = project['animations'][0]
            original_path = animation['path']
            path = 'example-\x7f-animation.json'
            (source/original_path).rename(source/path)
            for reference in [animation, *project['dependency_lock']]:
                if reference['path'] == original_path:
                    reference['path'] = path
            (source/'project.json').write_bytes(canonical_bytes(project))

            verified = load_project(source)
            receipt = scene3d_snapshot.snapshot_project(source, root/'published')
            self.assertEqual(receipt['inventory'][path], verified['inventory'][path])
            self.assertEqual((root/'published'/path).read_bytes(), (source/path).read_bytes())

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux staging admission')
    def test_unavailable_protected_staging_fails_before_copy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'source'
            build_example(source)

            with patch.object(scene3d_snapshot, 'private_stage_supported', return_value=False):
                with self.assertRaises(RigError) as caught:
                    scene3d_snapshot.snapshot_project(source, root/'rejected')
            self.assertEqual(caught.exception.report['code'], 'SCENE3D_STAGING_UNAVAILABLE')
            self.assertEqual(sorted(p.name for p in root.iterdir()), ['source'])

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux staging admission')
    def test_pinned_parent_must_match_admitted_identity_before_staging(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'source'
            build_example(source)
            destination = root/'rejected'
            _, (device, inode) = scene3d_snapshot._admit_destination(destination)

            with (
                patch.object(scene3d_snapshot, '_admit_destination', return_value=(destination, (device, inode + 1))),
                patch.object(scene3d_snapshot, 'private_stage') as stage,
            ):
                with self.assertRaises(RigError) as caught:
                    scene3d_snapshot.snapshot_project(source, destination)
                stage.assert_not_called()
            self.assertEqual(caught.exception.report['code'], 'SCENE3D_DESTINATION')
            self.assertEqual(sorted(p.name for p in root.iterdir()), ['source'])

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux staging admission')
    def test_missing_publication_entry_surfaces_integrity_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root/'source'
            build_example(source)
            destination = root/'rejected'

            with patch.object(scene3d_snapshot, '_rename_no_replace', side_effect=FileNotFoundError):
                with self.assertRaises(RigError) as caught:
                    scene3d_snapshot.snapshot_project(source, destination)
            self.assertEqual(caught.exception.report['code'], 'SCENE3D_SOURCE_CHANGED')
            self.assertFalse(destination.exists())

    def test_malformed_expected_hashes_rejected_without_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';build_example(source)
            for invalid in (True,'0'*63,'A'*64,'g'*64,[],0):
                with self.subTest(value=invalid),self.assertRaises(RigError):
                    scene3d_snapshot.snapshot_project(source,root/'rejected',expected_project_sha256=invalid)
                self.assertFalse((root/'rejected').exists())

class ReplacedVersionSnapshots(unittest.TestCase):
    """keep_replaced=False: repeated edits must not grow the project or lose what it still needs."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source = self.root/'source'
        build_example(self.source)

    def files(self, folder):
        return {path.relative_to(folder).as_posix(): path.read_bytes()
                for path in folder.rglob('*') if path.is_file()}

    def edit(self, source, name, *, scene='example-scene.json', x=3.0, default=False, **options):
        """Move the mesh, publish the result and check it as a reader would."""
        if not default:
            options['keep_replaced'] = False
        bundle = load_project(source)
        graph = SceneGraph.from_bundle(bundle, scene, source_root=source)
        transform = deepcopy(next(n for n in graph.document()['nodes'] if n['id'] == 'mesh')['transform'])
        transform['translation'] = [x, 0, 0]
        graph.set_transform('mesh', transform)
        saved = scene3d_snapshot.snapshot_project(
            source, self.root/name, graph, scene_path=scene,
            expected_project_sha256=bundle['inventory']['project.json']['sha256'], **options)
        published = {path: dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
                     for path, payload in self.files(self.root/name).items()}
        self.assertEqual(published, saved['inventory'])
        # The reader checks every file it can reach; only unreferenced caller payloads are not.
        unreached = set(published) - set(load_project(self.root/name)['inventory'])
        self.assertEqual(unreached, set(options.get('extra_payloads', ())) & unreached)
        return self.root/name, saved

    def rewrite(self, project, documents=()):
        """Add documents to the source project and lock them."""
        references = []
        for document in documents:
            path = f"{document['id']}-{document['version']}.json"
            payload = canonical_bytes(document)
            (self.source/path).write_bytes(payload)
            references.append(scene3d_snapshot._file_reference(document, payload, path))
        project['dependency_lock'].extend(references)
        project['scenes'].extend(r for r in references if r['kind'] == 'scene3d-scene')
        project['shots'].extend(r for r in references if r['kind'] == 'scene3d-shot')
        (self.source/'project.json').write_bytes(canonical_bytes(project))
        load_project(self.source)
        return references

    def remove_render(self):
        """The example's render manifest pins the first shot; without it nothing does."""
        project = load_project(self.source)['project']
        project['dependency_lock'] = [r for r in project['dependency_lock'] if r['kind'] != 'scene3d-render']
        (self.source/'example-render.json').unlink()
        self.rewrite(project)

    def add_second_scene(self):
        """A second scene with its own shot, next to the example's."""
        bundle = load_project(self.source)
        scene = dict(deepcopy(bundle['documents']['example-scene.json']), id='other-scene', shots=['other-shot'])
        payload = canonical_bytes(scene)
        shot = dict(deepcopy(bundle['documents']['example-shot.json']), id='other-shot',
                    scene=scene3d_snapshot._file_reference(scene, payload, 'other-scene-1.0.0.json'))
        self.rewrite(bundle['project'], [scene, shot])

    def test_forty_edits_need_no_more_files_than_the_first(self):
        folder, scene, folders = self.source, 'example-scene.json', [self.source]
        counts, contents = [], [self.files(self.source)]
        for save in range(1, 41):
            folder, saved = self.edit(folder, f'save-{save}', scene=scene, x=save)
            scene = saved['active_scene']['path']
            folders.append(folder)
            contents.append(self.files(folder))
            counts.append(len(saved['inventory']))
        self.assertEqual(set(counts), {10})
        # Every revision is still exactly what it was, and names the one before it.
        for number, folder in enumerate(folders):
            self.assertEqual(self.files(folder), contents[number])
            bundle = load_project(folder)
            newest = max(bundle['project']['scenes'], key=lambda r: [int(part) for part in r['version'].split('.')])
            document = bundle['documents'][newest['path']]
            mesh = next(n for n in document['nodes'] if n['id'] == 'mesh')
            self.assertEqual(mesh['transform']['translation'][0], number or 2)
            if number:
                before = load_project(folders[number-1])['inventory']
                self.assertEqual(bundle['project']['provenance']['tool'],
                                 'scene3d-complete-dependency-snapshot-v1 from sha256:'+before['project.json']['sha256'])
                self.assertEqual(document['provenance']['tool'],
                                 'scene3d-edit-snapshot-v1 from sha256:'+before[scene_before]['sha256'])
            scene_before = newest['path']

    def test_default_still_keeps_every_earlier_version_and_project(self):
        before = self.files(self.source)
        digest = hashlib.sha256(before['project.json']).hexdigest()
        folder, saved = self.edit(self.source, 'kept', default=True)
        after = self.files(folder)
        history = f'history/project-{digest}.json'
        self.assertEqual(set(after) - set(before), {
            'versions/example-scene/1.0.1.json', 'versions/example-shot/1.0.1.json', history})
        self.assertEqual(after[history], before['project.json'])
        self.assertEqual({p: after[p] for p in before if p != 'project.json'},
                         {p: before[p] for p in before if p != 'project.json'})
        bundle = load_project(folder)
        self.assertEqual(bundle['project']['provenance']['tool'], 'scene3d-complete-dependency-snapshot-v1')
        self.assertEqual(bundle['project']['provenance']['inputs'], [dict(path=history, sha256=digest)])
        scene = bundle['documents'][saved['active_scene']['path']]
        self.assertEqual(scene['provenance']['tool'], 'scene3d-edit-snapshot-v1')
        self.assertEqual(scene['provenance']['inputs'], [
            dict(path='example-scene.json', sha256=hashlib.sha256(before['example-scene.json']).hexdigest())])

    def test_replaced_scene_and_all_its_shots_leave_together(self):
        self.remove_render()
        bundle = load_project(self.source)
        scene = dict(deepcopy(bundle['documents']['example-scene.json']), version='1.0.1',
                     shots=['example-shot', 'second-shot'])
        reference = scene3d_snapshot._file_reference(scene, canonical_bytes(scene), 'example-scene-1.0.1.json')
        shots = [dict(deepcopy(bundle['documents']['example-shot.json']), id=identifier, version='1.0.1', scene=reference)
                 for identifier in scene['shots']]
        self.rewrite(bundle['project'], [scene, *shots])
        before = self.files(self.source)

        folder, _ = self.edit(self.source, 'saved', scene=reference['path'])
        after = self.files(folder)
        self.assertEqual(set(before) - set(after), {
            'example-scene-1.0.1.json', 'example-shot-1.0.1.json', 'second-shot-1.0.1.json'})
        self.assertEqual(set(after) - set(before), {
            'versions/example-scene/1.0.2.json', 'versions/example-shot/1.0.2.json', 'versions/second-shot/1.0.2.json'})
        # The older version is registered on its own and was not what this edit replaced.
        self.assertEqual({p: after[p] for p in ('example-scene.json', 'example-shot.json')},
                         {p: before[p] for p in ('example-scene.json', 'example-shot.json')})

    def test_other_scenes_shots_prefabs_and_assets_stay_byte_for_byte(self):
        self.remove_render()
        self.add_second_scene()
        before = self.files(self.source)
        folder, scene = self.source, 'example-scene.json'
        for save in range(1, 4):
            folder, saved = self.edit(folder, f'save-{save}', scene=scene, x=save)
            scene = saved['active_scene']['path']
            after = self.files(folder)
            self.assertEqual(set(before) - set(after), {'example-scene.json', 'example-shot.json'})
            self.assertEqual(set(after) - set(before),
                             {f'versions/example-scene/1.0.{save}.json', f'versions/example-shot/1.0.{save}.json'})
            for path in set(before) & set(after) - {'project.json'}:
                self.assertEqual(after[path], before[path], path)
        project = load_project(folder)['project']
        self.assertEqual(sorted((r['id'], r['version']) for r in project['scenes'] + project['shots']), [
            ('example-scene', '1.0.3'), ('example-shot', '1.0.3'), ('other-scene', '1.0.0'), ('other-shot', '1.0.0')])

        # Editing the other scene now leaves the first one's newest version alone.
        first = self.files(folder)
        folder, _ = self.edit(folder, 'other', scene='other-scene-1.0.0.json')
        self.assertEqual(self.files(folder)[scene], first[scene])
        self.assertNotIn('other-scene-1.0.0.json', self.files(folder))

    def test_replaced_versions_stay_while_something_else_refers_to_them(self):
        before = self.files(self.source)
        for name, path in (('render', 'example-shot.json'), ('validation', 'example-scene.json')):
            with self.subTest(reference=name):
                if name == 'validation':
                    self.remove_render()
                    project = load_project(self.source)['project']
                    project['validation'].append(dict(path=path, sha256=hashlib.sha256(before[path]).hexdigest()))
                    self.rewrite(project)
                folder, saved = self.edit(self.source, name)
                after = self.files(folder)
                for kept in ('example-scene.json', 'example-shot.json'):
                    self.assertEqual(after[kept], before[kept])
                project = load_project(folder)['project']
                self.assertEqual(len(project['scenes']), 2)
                self.assertEqual(len(project['shots']), 2)
                self.assertFalse([p for p in after if p.startswith('history/')])
                # The next edit replaces a version that nothing else refers to.
                folder, again = self.edit(folder, name+'-again', scene=saved['active_scene']['path'])
                self.assertEqual(len(again['inventory']), len(saved['inventory']))
                self.assertNotIn(saved['active_scene']['path'], again['inventory'])

    def test_independent_evidence_lock_keeps_replaced_scene_and_shot(self):
        self.remove_render()
        project = load_project(self.source)['project']
        before = self.files(self.source)
        for field in ('shots', 'scenes'):
            with self.subTest(field=field):
                pinned = deepcopy(project)
                evidence = dict(project[field][0], kind='evidence', id='approved-take')
                pinned['dependency_lock'].append(evidence)
                self.rewrite(pinned)
                folder, saved = self.edit(self.source, field)
                reopened = load_project(folder)['project']
                self.assertIn(evidence, reopened['dependency_lock'])
                for group in ('scenes', 'shots'):
                    original = project[group][0]
                    self.assertIn(original, reopened[group])
                    path = original['path']
                    self.assertNotIn(path, saved['left_out'])
                    self.assertEqual((folder/path).read_bytes(), before[path])

    def test_older_snapshot_with_its_history_opens_and_stops_growing(self):
        self.remove_render()
        folder, scene = self.source, 'example-scene.json'
        for save in range(1, 4):
            folder, saved = self.edit(folder, f'older-{save}', scene=scene, x=save, default=True)
            scene = saved['active_scene']['path']
        older = self.files(folder)
        # A file that only looks like recorded history belongs to the project.
        project = load_project(folder)['project']
        lookalike = f"history/project-{'0'*64}.json"
        (folder/lookalike).write_bytes(b'{}')
        project['provenance']['inputs'].append(dict(path=lookalike, sha256=hashlib.sha256(b'{}').hexdigest()))
        (folder/'project.json').write_bytes(canonical_bytes(project))
        source = self.files(folder)

        first, saved = self.edit(folder, 'compact-1', scene=scene)
        self.assertEqual(self.files(folder), source)
        after = self.files(first)
        self.assertEqual({p for p in after if p.startswith('history/')},
                         {p for p in source if p.startswith('history/')})
        self.assertEqual(set(older) - set(after), {
            'versions/example-scene/1.0.3.json', 'versions/example-shot/1.0.3.json'})
        _, again = self.edit(first, 'compact-2', scene=saved['active_scene']['path'])
        self.assertEqual(len(again['inventory']), len(saved['inventory']))

    def test_caller_payloads_and_derived_documents_are_never_left_out(self):
        self.remove_render()
        bundle = load_project(self.source)
        digest = bundle['inventory']['example-scene.json']['sha256']
        payload = (self.source/'example-scene.json').read_bytes()
        prefab = dict(deepcopy(bundle['documents']['example-prefab.json']), version='1.0.1')
        folder, saved = self.edit(
            self.source, 'saved', derived_documents={'prefabs/new.json': prefab},
            extra_payloads={'notes/unreferenced.txt': b'kept', 'example-scene.json': payload})
        after = self.files(folder)
        self.assertEqual(after['notes/unreferenced.txt'], b'kept')
        self.assertEqual(hashlib.sha256(after['example-scene.json']).hexdigest(), digest)
        self.assertEqual(after['prefabs/new.json'], canonical_bytes(prefab))
        self.assertNotIn('example-shot.json', after)
        self.assertIn('prefabs/new.json', [r['path'] for r in load_project(folder)['project']['prefabs']])

    def test_linked_2d_files_named_only_by_the_replaced_scene_stay(self):
        from production_contracts import load_project as load_legacy_project
        from production_fixture import build_fixture_project

        self.remove_render()
        build_fixture_project(self.source/'legacy')
        legacy = load_legacy_project(self.source/'legacy')
        linked = 'legacy/'+next(p for p in sorted(legacy['inventory']) if p != 'project.json')
        manifest = (self.source/'legacy/project.json').read_bytes()
        bundle = load_project(self.source)
        project = bundle['project']
        reference = dict(id=legacy['project']['id'], version=legacy['project']['version'], kind='project',
                         path='legacy/project.json', sha256=hashlib.sha256(manifest).hexdigest())
        project['linked_2d_project'] = reference
        project['dependency_lock'].append(reference)
        project['budgets'].update(max_files=512, max_bytes=64*1024*1024)
        scene = deepcopy(bundle['documents']['example-scene.json'])
        scene['recipes'] = [dict(path=linked, sha256=hashlib.sha256((self.source/linked).read_bytes()).hexdigest())]
        (self.source/'example-scene.json').write_bytes(canonical_bytes(scene))
        pinned = scene3d_snapshot._file_reference(scene, canonical_bytes(scene), 'example-scene.json')
        shot = dict(deepcopy(bundle['documents']['example-shot.json']), scene=pinned)
        (self.source/'example-shot.json').write_bytes(canonical_bytes(shot))
        fresh = {r['path']: r for r in (pinned, scene3d_snapshot._file_reference(
            shot, canonical_bytes(shot), 'example-shot.json'))}
        for field in ('scenes', 'shots', 'dependency_lock'):
            project[field] = [fresh.get(r['path'], r) for r in project[field]]
        self.rewrite(project)

        bundle = load_project(self.source)
        graph = SceneGraph.from_bundle(bundle, 'example-scene.json', source_root=self.source)
        scene = graph.document()
        scene['recipes'] = []
        graph.replace_document(scene, expected_revision=graph.revision)
        saved = scene3d_snapshot.snapshot_project(
            self.source, self.root/'hybrid', graph, scene_path='example-scene.json', keep_replaced=False,
            expected_project_sha256=bundle['inventory']['project.json']['sha256'])
        self.assertNotIn('example-scene.json', saved['inventory'])
        self.assertTrue((self.source/'.legacy.hatch.lock').is_file())
        self.assertEqual(self.files(self.root/'hybrid/legacy'), self.files(self.source/'legacy'))

    def test_project_budgets_still_apply_to_what_is_published(self):
        size = len(self.edit(self.source, 'measured')[1]['inventory'])
        for max_files in (size, size-1):
            project = load_project(self.source)['project']
            project['budgets']['max_files'] = max_files
            self.rewrite(project)
            if max_files == size:
                self.edit(self.source, 'fits')
                continue
            names = sorted(p.name for p in self.root.iterdir())
            before = self.files(self.source)
            with self.assertRaises(RigError) as refused:
                self.edit(self.source, 'refused')
            self.assertEqual(refused.exception.report['code'], 'SCENE3D_SNAPSHOT_LIMIT')
            self.assertEqual(sorted(p.name for p in self.root.iterdir()), names)
            self.assertEqual(self.files(self.source), before)

    @unittest.skipIf(sys.platform == 'win32', 'Windows publishes through its own handle')
    def test_interrupted_publication_keeps_the_source_and_can_be_repeated(self):
        before = self.files(self.source)
        with patch.object(scene3d_snapshot, '_rename_no_replace', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.edit(self.source, 'saved')
        self.assertFalse((self.root/'saved').exists())
        self.assertEqual(self.files(self.source), before)
        self.edit(self.source, 'saved')
        self.assertEqual(self.files(self.source), before)

    def test_unedited_snapshot_preserves_ambiguous_project_history(self):
        folder, _ = self.edit(self.source, 'older', default=True)
        saved = scene3d_snapshot.snapshot_project(folder, self.root/'plain', keep_replaced=False)
        self.assertIsNone(saved['active_scene'])
        self.assertEqual(set(load_project(folder)['inventory']), set(saved['inventory']))
        self.assertEqual(saved['left_out'], {})

    def test_older_pinned_scene_and_shot_get_versions_above_latest(self):
        folder, scene = self.source, 'example-scene.json'
        for n in range(1, 4):
            folder, saved = self.edit(folder, f'number-{n}', scene=scene)
            scene = saved['active_scene']['path']
        for default in (False, True):
            result, saved = self.edit(folder, f'old-{default}', default=default)
            self.assertEqual(saved['active_scene']['version'], '1.0.4')
            project = load_project(result)['project']
            self.assertIn(('example-shot', '1.0.4'), [(r['id'], r['version']) for r in project['shots']])

    def test_cli_empty_scene_version_selects_automatic_version(self):
        commands = self.root/'commands.json'
        commands.write_text(json.dumps(dict(schema_version=1, commands=[dict(
            operation='transform', parameters=dict(identifier='mesh', transform=dict(
                translation=[7, 0, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1])))])), encoding='utf-8')
        destination = self.root/'cli-edit'
        script = Path(__file__).resolve().parents[1]/'scripts/scene3d_edit.py'
        result = subprocess.run([sys.executable, str(script), '--project', str(self.source),
                                 '--scene', 'example-scene.json', '--commands', str(commands),
                                 '--destination', str(destination), '--scene-version', ''],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        active = json.loads(result.stdout)['active_scene']
        self.assertEqual(active['version'], '1.0.1')
        bundle = load_project(destination)
        self.assertIn(active, bundle['project']['scenes'])
        mesh = next(node for node in bundle['documents'][active['path']]['nodes'] if node['id'] == 'mesh')
        self.assertEqual(mesh['transform']['translation'], [7, 0, 0])

    def test_numbering_considers_scenes_only_in_dependency_lock(self):
        bundle = load_project(self.source)
        scene = dict(deepcopy(bundle['documents']['example-scene.json']), version='2.0.0')
        path = 'locked-scene.json'
        payload = canonical_bytes(scene)
        (self.source/path).write_bytes(payload)
        project = bundle['project']
        project['dependency_lock'].append(scene3d_snapshot._file_reference(scene, payload, path))
        self.rewrite(project)
        _, saved = self.edit(self.source, 'locked-new')
        self.assertEqual(saved['active_scene']['version'], '2.0.1')

    def test_scene_and_shot_with_shared_id_skip_occupied_paths(self):
        bundle = load_project(self.source)
        scene = dict(deepcopy(bundle['documents']['example-scene.json']), id='take', shots=['take'])
        newer = dict(deepcopy(scene), version='2.0.0', shots=[])
        ref = scene3d_snapshot._file_reference(scene, canonical_bytes(scene), 'take-1.0.0.json')
        shot = dict(deepcopy(bundle['documents']['example-shot.json']), id='take', version='2.0.0', scene=ref)
        payload = canonical_bytes(shot)
        (self.source/'take-shot.json').write_bytes(payload)
        shot_ref = scene3d_snapshot._file_reference(shot, payload, 'take-shot.json')
        bundle['project']['shots'].append(shot_ref)
        bundle['project']['dependency_lock'].append(shot_ref)
        self.rewrite(bundle['project'], [scene, newer])
        for default in (True, False):
            folder, saved = self.edit(self.source, f'shared-{default}', scene=ref['path'], default=default)
            self.assertEqual(saved['active_scene']['version'], '2.0.1')
            project = load_project(folder)['project']
            self.assertIn(('take', '2.0.2'), [(r['id'], r['version']) for r in project['shots']])

    def test_automatic_paths_skip_portable_file_and_directory_collisions(self):
        bundle = load_project(self.source)
        newer = dict(deepcopy(bundle['documents']['example-scene.json']), version='1.0.3', shots=[])
        self.rewrite(bundle['project'], [newer])
        for label, path in (
            ('alias', 'Versions/example-scene/1.0.4.json'),
            ('directory', 'versions/example-scene/1.0.4.json/kept.txt'),
            ('shot-alias', 'Versions/example-shot/1.0.1.json'),
            ('shot-directory', 'versions/example-shot/1.0.1.json/kept.txt'),
            ('parent-file', 'versions/example-scene'),
        ):
            with self.subTest(collision=label):
                project = load_project(self.source)['project']
                retained = deepcopy(project['validation'])
                target = self.source/path
                payload = b'{}'
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
                project['validation'].append(dict(path=path, sha256=hashlib.sha256(payload).hexdigest()))
                self.rewrite(project)
                try:
                    for default in (False, True):
                        with self.subTest(default=default):
                            folder, saved = self.edit(self.source, f'{label}-{default}', default=default)
                            self.assertEqual((folder/path).read_bytes(), payload)
                            expected_scene = '1.0.5' if label in ('alias', 'directory') else '1.0.4'
                            expected_shot = '1.0.2' if label.startswith('shot-') else '1.0.1'
                            self.assertEqual(saved['active_scene']['version'], expected_scene)
                            shots = load_project(folder)['project']['shots']
                            self.assertIn(expected_shot, [r['version'] for r in shots])
                finally:
                    target.unlink()
                    project['validation'] = retained
                    self.rewrite(project)
                    for parent in target.parents:
                        if parent == self.source:
                            break
                        parent.rmdir()

    def test_large_versions_support_explicit_and_automatic_paths(self):
        bundle = load_project(self.source)
        scene = dict(deepcopy(bundle['documents']['example-scene.json']), version='9'*4301+'.0.0')
        payload = canonical_bytes(scene)
        (self.source/'locked.json').write_bytes(payload)
        bundle['project']['dependency_lock'].append(scene3d_snapshot._file_reference(scene, payload, 'locked.json'))
        self.rewrite(bundle['project'])
        _, saved = self.edit(self.source, 'explicit', default=True, scene_version='1.0.1')
        self.assertEqual(saved['active_scene']['version'], '1.0.1')
        folder, saved = self.edit(self.source, 'automatic', default=True)
        self.assertEqual(saved['active_scene']['version'], '9'*4301+'.0.1')
        self.assertIn(saved['active_scene']['path'], load_project(folder)['documents'])
        self.assertGreater(scene3d_snapshot._version_key('9'*4301+'.0.0'),
                           scene3d_snapshot._version_key('1.999.999'))
        self.assertEqual(scene3d_snapshot.version_patch('1.0.'+'9'*4301), '1.0.1'+'0'*4301)

    def test_long_generated_component_reopens_with_a_collision_checked_path(self):
        bundle = load_project(self.source)
        scene = dict(deepcopy(bundle['documents']['example-scene.json']), version='9'*300+'.0.0')
        payload = canonical_bytes(scene)
        (self.source/'locked.json').write_bytes(payload)
        bundle['project']['dependency_lock'].append(scene3d_snapshot._file_reference(scene, payload, 'locked.json'))
        self.rewrite(bundle['project'])
        _, saved = self.edit(self.source, 'bounded', default=True)
        path = saved['active_scene']['path']
        target = self.source/path
        target.parent.mkdir(parents=True)
        target.write_bytes(b'{}')
        bundle['project']['validation'].append(dict(path=path, sha256=hashlib.sha256(b'{}').hexdigest()))
        self.rewrite(bundle['project'])
        folder, saved = self.edit(self.source, 'bounded-collision', default=True)
        active = saved['active_scene']
        self.assertEqual(active['version'], '9'*300+'.0.1')
        self.assertNotEqual(active['path'].casefold(), path.casefold())
        self.assertEqual(load_project(folder)['documents'][active['path']]['version'], active['version'])
        self.assertEqual((folder/path).read_bytes(), b'{}')

    def test_compact_rejects_reuse_of_omitted_version(self):
        folder, scene = self.source, 'example-scene.json'
        for n in range(1, 4):
            folder, saved = self.edit(folder, f'reuse-{n}', scene=scene)
            scene = saved['active_scene']['path']
        with self.assertRaises(RigError) as caught:
            self.edit(folder, 'rejected', scene=scene, scene_version='1.0.2')
        self.assertEqual(caught.exception.report['code'], 'SCENE3D_IMMUTABLE')
        self.assertFalse((self.root/'rejected').exists())
        bundle = load_project(folder)
        for kind, path in (('scene', scene), ('shot', next(r['path'] for r in bundle['project']['shots']
                                                           if r['version'] == '1.0.3'))):
            derived = deepcopy(bundle['documents'][path])
            derived['version'] = '1.0.2'
            if kind == 'scene':
                derived['shots'] = []
            for encoded in (False, True):
                value = canonical_bytes(derived) if encoded else derived
                name = f'derived-{kind}-{encoded}'
                with self.subTest(kind=kind, encoded=encoded), self.assertRaises(RigError) as caught:
                    self.edit(folder, name, scene=scene, derived_documents={f'{name}.json': value})
                self.assertEqual(caught.exception.report['code'], 'SCENE3D_IMMUTABLE')
                self.assertFalse((self.root/name).exists())
            payload = canonical_bytes(derived)
            payload_path = f'payload-{kind}.json'
            graph = SceneGraph.from_bundle(bundle, scene, source_root=folder)
            edited = graph.document()
            edited['dependencies'].append(scene3d_snapshot._file_reference(derived, payload, payload_path))
            graph.replace_document(edited, expected_revision=graph.revision)
            target = self.root/f'payload-{kind}'
            with self.subTest(kind=kind, route='typed payload'):
                with self.assertRaises(RigError) as caught:
                    scene3d_snapshot.snapshot_project(
                        folder, target, graph, scene_path=scene, keep_replaced=False,
                        expected_project_sha256=bundle['inventory']['project.json']['sha256'],
                        extra_payloads={payload_path: payload})
                self.assertEqual(caught.exception.report['code'], 'SCENE3D_IMMUTABLE')
                self.assertFalse(target.exists())

    def test_derived_documents_are_bounded_and_validated_before_version_checks(self):
        for value, message in (({}, 'Unknown scene3d document kind'),
                               (b' '* (MAX_DOCUMENT_BYTES + 1), '16 MiB')):
            for keep_replaced in (False, True):
                with self.subTest(message=message, keep_replaced=keep_replaced):
                    with self.assertRaisesRegex(RigError, message):
                        scene3d_snapshot.snapshot_project(
                            self.source, self.root/'invalid', keep_replaced=keep_replaced,
                            derived_documents={'derived.json': value})
                    self.assertFalse((self.root/'invalid').exists())
        prefab = dict(deepcopy(load_project(self.source)['documents']['example-prefab.json']), version='1.0.1')
        payload = b' \n' + canonical_bytes(prefab)
        folder, _ = self.edit(self.source, 'derived-bytes', derived_documents={'derived.json': payload})
        self.assertEqual((folder/'derived.json').read_bytes(), payload)

    def test_authored_digest_named_history_is_preserved(self):
        payload = b'authored evidence'
        digest = hashlib.sha256(payload).hexdigest()
        path = f'history/project-{digest}.json'
        (self.source/'history').mkdir()
        (self.source/path).write_bytes(payload)
        project = load_project(self.source)['project']
        project['provenance']['inputs'].append(dict(path=path, sha256=digest))
        self.rewrite(project)
        saved = scene3d_snapshot.snapshot_project(self.source, self.root/'evidence', keep_replaced=False)
        self.assertEqual((self.root/'evidence'/path).read_bytes(), payload)
        self.assertNotIn(path, saved['left_out'])

    def test_receipt_reports_payload_reachable_only_from_replaced_scene(self):
        self.remove_render()
        bundle = load_project(self.source)
        payload = b'only in old scene'
        path = 'old-recipe.txt'
        (self.source/path).write_bytes(payload)
        scene = deepcopy(bundle['documents']['example-scene.json'])
        scene['recipes'] = [dict(path=path, sha256=hashlib.sha256(payload).hexdigest())]
        (self.source/'example-scene.json').write_bytes(canonical_bytes(scene))
        scene_ref = scene3d_snapshot._file_reference(scene, canonical_bytes(scene), 'example-scene.json')
        shot = dict(deepcopy(bundle['documents']['example-shot.json']), scene=scene_ref)
        (self.source/'example-shot.json').write_bytes(canonical_bytes(shot))
        shot_ref = scene3d_snapshot._file_reference(shot, canonical_bytes(shot), 'example-shot.json')
        project = bundle['project']
        refs = {r['path']: r for r in (scene_ref, shot_ref)}
        for field in ('scenes', 'shots', 'dependency_lock'):
            project[field] = [refs.get(r['path'], r) for r in project[field]]
        receipt_text = b'old-recipe.txt is mentioned here'
        (self.source/'receipt.txt').write_bytes(receipt_text)
        project['validation'].append(dict(path='receipt.txt', sha256=hashlib.sha256(receipt_text).hexdigest()))
        self.rewrite(project)
        before = self.files(self.source)
        bundle = load_project(self.source)
        graph = SceneGraph.from_bundle(bundle, 'example-scene.json', source_root=self.source)
        edited = graph.document()
        edited['recipes'] = []
        graph.replace_document(edited, expected_revision=graph.revision)
        saved = scene3d_snapshot.snapshot_project(
            self.source, self.root/'pruned', graph, scene_path='example-scene.json', keep_replaced=False,
            expected_project_sha256=bundle['inventory']['project.json']['sha256'])
        omitted = set(before) - set(saved['inventory'])
        self.assertEqual(omitted, {'example-scene.json', 'example-shot.json', path})
        self.assertEqual(saved['left_out'], {p: dict(bytes=len(before[p]), sha256=hashlib.sha256(before[p]).hexdigest())
                                             for p in omitted})
        self.assertEqual((self.root/'pruned/receipt.txt').read_bytes(), receipt_text)

        # The recipe becomes an input of a typed manifest reached via another
        # supplied manifest. A file-only reference to it also precedes discovery.
        prefab = deepcopy(bundle['documents']['example-prefab.json'])
        nested = dict(deepcopy(prefab), id='nested-prefab')
        nested['provenance']['inputs'].append(scene['recipes'][0])
        nested_path = 'nested-prefab.json'
        nested_bytes = b' \n' + canonical_bytes(nested)
        prefab['id'] = 'supplied-prefab'
        prefab['dependencies'].append(scene3d_snapshot._file_reference(nested, nested_bytes, nested_path))
        prefab_path = 'supplied-prefab.json'
        prefab_bytes = canonical_bytes(prefab)
        edited['recipes'] = [dict(path=nested_path, sha256=hashlib.sha256(nested_bytes).hexdigest())]
        edited['dependencies'].append(scene3d_snapshot._file_reference(prefab, prefab_bytes, prefab_path))
        graph.replace_document(edited, expected_revision=graph.revision)
        saved = scene3d_snapshot.snapshot_project(
            self.source, self.root/'retained', graph, scene_path='example-scene.json', keep_replaced=False,
            expected_project_sha256=bundle['inventory']['project.json']['sha256'],
            extra_payloads={prefab_path: prefab_bytes, nested_path: nested_bytes})
        result = load_project(self.root/'retained')
        self.assertEqual(set(saved['left_out']), {'example-scene.json', 'example-shot.json'})
        self.assertEqual(result['inventory'][path], dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()))
        self.assertEqual((self.root/'retained'/nested_path).read_bytes(), nested_bytes)

    def test_derived_render_and_registered_animations_stay(self):
        bundle = load_project(self.source)
        animations = deepcopy(bundle['project']['animations'])
        render = dict(deepcopy(bundle['documents']['example-render.json']), id='new-render')
        folder, saved = self.edit(self.source, 'render-added', derived_documents={'render/new.json': render})
        project = load_project(folder)['project']
        self.assertEqual(project['animations'], animations)
        self.assertEqual((folder/'render/new.json').read_bytes(), canonical_bytes(render))
        self.assertIn('render/new.json', saved['inventory'])
        self.assertIn('render/new.json', [r['path'] for r in project['dependency_lock']])

    def test_derived_render_can_pin_scene_and_shot_generated_by_the_same_save(self):
        source = load_project(self.source)
        render_path = 'render/new.json'
        for default in (True, False):
            folder, first = self.edit(self.source, f'first-{default}', default=default)
            active = first['active_scene']
            shot = next(r for r in load_project(folder)['project']['shots'] if r['version'] == active['version'])
            render = dict(deepcopy(source['documents']['example-render.json']), id='new-render',
                          shot=shot, dependencies=[active])
            render_bytes = canonical_bytes(render)
            render_ref = scene3d_snapshot._file_reference(render, render_bytes, render_path)
            prefab = dict(deepcopy(source['documents']['example-prefab.json']), id='new-prefab',
                          dependencies=[render_ref])
            for nested in (False, True):
                with self.subTest(default=default, nested=nested):
                    if nested:
                        options = dict(derived_documents={'prefabs/new.json': prefab},
                                       extra_payloads={render_path: render_bytes})
                    else:
                        options = dict(derived_documents={render_path: render})
                    result, saved = self.edit(self.source, f'with-render-{default}-{nested}', default=default, **options)
                    reopened = load_project(result)
                    self.assertEqual(saved['active_scene'], active)
                    self.assertIn(shot, reopened['project']['shots'])
                    self.assertIn(render_ref, reopened['project']['dependency_lock'])
                    self.assertEqual((result/render_path).read_bytes(), render_bytes)

    def test_derived_render_with_missing_or_wrong_generated_shot_is_rejected(self):
        source = load_project(self.source)
        folder, first = self.edit(self.source, 'first')
        shot = next(r for r in load_project(folder)['project']['shots'] if r['version'] == first['active_scene']['version'])
        bad_shots = (dict(shot, path='missing.json', version='1.0.2'), dict(shot, sha256='0'*64))
        for index, bad_shot in enumerate(bad_shots):
            name = f'invalid-render-{index}'
            render = dict(deepcopy(source['documents']['example-render.json']), id='bad-render', shot=bad_shot)
            with self.subTest(shot=bad_shot), self.assertRaises(RigError):
                self.edit(self.source, name, derived_documents={'render/bad.json': render})
            self.assertFalse((self.root/name).exists())

    def test_choice_must_be_a_boolean(self):
        for invalid in (None, 0, 1, 'no'):
            with self.subTest(value=invalid), self.assertRaises(RigError):
                scene3d_snapshot.snapshot_project(self.source, self.root/'rejected', keep_replaced=invalid)
            self.assertFalse((self.root/'rejected').exists())


if __name__=='__main__':unittest.main()
