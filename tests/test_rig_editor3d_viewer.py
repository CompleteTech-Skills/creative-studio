"""Real native-geometry and HTTP admission tests for the editor bridge.

The read-only repository below is a test transport for an unchanged, validated
native fixture. Persistence acceptance uses EditorRepository integration tests.
"""
import hashlib
import json
import os
from pathlib import Path
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from editor3d_viewer import EditorServer, asset_identity, preview_snapshot
from rig_errors import RigError
from scene3d_contracts import load_project

ROOT = Path(__file__).resolve().parents[1]


class NativeReadRepository:
    def __init__(self):
        self.root = ROOT / 'examples/scene3d-contracts'
        self.value = load_project(self.root)
        self.value.update(revision=0, sha256=hashlib.sha256(
            json.dumps(self.value['project'], sort_keys=True).encode()).hexdigest(),
            scene=next(d for d in self.value['documents'].values() if d.get('kind') == 'scene3d-scene'))

    def check_identity(self):
        """This fixture has no mutable repository metadata."""

    def snapshot(self):
        return self.value

    def read_file(self, path, snapshot_sha256):
        if snapshot_sha256 != self.value['sha256']:
            raise RigError('EDITOR3D_STALE', 'Unknown snapshot.')
        return (self.root / path).read_bytes()


def versioned_repository(root, *, extra_first_instance=False, shared_glb=None):
    """Load two validated immutable revisions of one real native mesh."""
    from copy import deepcopy
    from scene3d_example import build_example
    from scene3d_contracts import all_refs
    build_example(root)
    def read(name):
        return json.loads((root / name).read_text())
    def write(name, value):
        (root / name).write_text(json.dumps(value))
    asset = read('triangle.json')
    asset['version'] = '2.0.0'
    geometry = (root / 'triangle.obj').read_bytes().replace(b'v 1 0 0', b'v 2 0 0')
    (root / 'triangle2.obj').write_bytes(geometry)
    for field in ('content', 'source'):
        asset[field] = dict(path='triangle2.obj', sha256=hashlib.sha256(geometry).hexdigest())
    asset['meshes'] = [dict(asset['content'])]
    asset['resources']['bytes'] = len(geometry)
    asset['bounds']['maximum'][0] = 2
    if shared_glb is not None:
        (root / 'shared.glb').write_bytes(shared_glb)
        shared = dict(path='shared.glb', sha256=hashlib.sha256(shared_glb).hexdigest())
        asset.update(content=shared, source=shared, meshes=[shared])
        asset['resources']['bytes'] = len(shared_glb)
        write('triangle.json', dict(asset, version='1.0.0'))
    write('triangle2.json', asset)
    reference = dict(id='triangle', version='2.0.0', path='triangle2.json',
                     sha256=hashlib.sha256((root / 'triangle2.json').read_bytes()).hexdigest(), kind='scene3d-asset')
    project = read('project.json')
    project['assets'].append(reference)
    project['dependency_lock'].append(reference)
    write('project.json', project)
    scene = read('example-scene.json')
    if extra_first_instance:
        first_instance = deepcopy(scene['nodes'][1])
        first_instance.update(id='mesh-extra', name='Extra first mesh')
        scene['nodes'].append(first_instance)
    node = deepcopy(scene['nodes'][1])
    node.update(id='mesh2', asset=reference)
    node['transform']['translation'] = [4, 0, 0]
    scene['nodes'].append(node)
    scene['dependencies'].append(reference)
    write('example-scene.json', scene)
    for _ in range(6):
        for path in root.glob('*.json'):
            document = read(path.name)
            for ref in all_refs(document):
                if (root / ref['path']).is_file():
                    ref['sha256'] = hashlib.sha256((root / ref['path']).read_bytes()).hexdigest()
            write(path.name, document)
    repository = NativeReadRepository()
    repository.root = root
    repository.value = load_project(root)
    repository.value.update(revision=0, sha256='0' * 64,
        scene=repository.value['documents']['example-scene.json'])
    return repository


class EditorViewportTests(unittest.TestCase):
    def setUp(self):
        self.repository = NativeReadRepository()

    def test_real_geometry_is_decoded_and_snapshot_bound(self):
        value = preview_snapshot(self.repository, self.repository.snapshot())
        geometry = value['viewport_assets'][asset_identity(value['scene']['nodes'][1]['asset'])]
        self.assertEqual(geometry['format'], 'geometry')
        self.assertEqual(len(geometry['meshes'][0]['positions']), 3)
        self.assertEqual(len(geometry['meshes'][0]['triangles']), 1)
        self.assertEqual(value['preview']['source_sha256'], value['sha256'])
        self.assertFalse(value['preview']['offline_render'])

    def test_preview_snapshot_resolves_symlinked_temp_root(self):
        import subprocess
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            real = base / 'real-tmp'
            real.mkdir()
            alias = base / 'linked-tmp'
            if os.name == 'nt':
                subprocess.run(['cmd', '/d', '/c', 'mklink', '/J', str(alias), str(real)],
                               check=True, capture_output=True)
            else:
                alias.symlink_to(real, target_is_directory=True)
            with patch.object(tempfile, 'tempdir', str(alias)):
                value = preview_snapshot(self.repository, self.repository.snapshot())
        geometry = value['viewport_assets'][asset_identity(value['scene']['nodes'][1]['asset'])]
        self.assertEqual(geometry['format'], 'geometry')
        self.assertEqual(len(geometry['meshes'][0]['positions']), 3)
        self.assertEqual(len(geometry['meshes'][0]['triangles']), 1)
        self.assertTrue(value['viewport_state']['available'])

    def test_distinct_asset_versions_keep_geometry_and_instance_budgets(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        with TemporaryDirectory() as directory:
            repository = versioned_repository(Path(directory) / 'native')
            value = preview_snapshot(repository, repository.snapshot())
            first, second = [node['asset'] for node in value['scene']['nodes'] if node.get('asset')]
            self.assertNotEqual(asset_identity(first), asset_identity(second))
            self.assertEqual(len(value['viewport_assets']), 2)
            self.assertEqual(value['viewport_assets'][asset_identity(first)]['meshes'][0]['positions'][1][0], 1)
            self.assertEqual(value['viewport_assets'][asset_identity(second)]['meshes'][0]['positions'][1][0], 2)
            # Each three-vertex mesh is instantiated once; ID-only counting would count both twice.
            with patch('editor3d_viewer.MAX_PREVIEW_VERTICES', 6):
                limited = preview_snapshot(repository, repository.snapshot())
            self.assertTrue(all(asset['format'] == 'geometry' for asset in limited['viewport_assets'].values()))

    def test_asset_exceeding_instance_budget_leaves_room_for_the_next_asset(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        with TemporaryDirectory() as directory:
            repository = versioned_repository(Path(directory) / 'native', extra_first_instance=True)
            with patch('editor3d_viewer.MAX_PREVIEW_VERTICES', 4):
                value = preview_snapshot(repository, repository.snapshot())
            by_node = {node['id']: node for node in value['scene']['nodes']}
            first = value['viewport_assets'][asset_identity(by_node['mesh']['asset'])]
            second = value['viewport_assets'][asset_identity(by_node['mesh2']['asset'])]
            self.assertEqual(first['format'], 'unavailable')
            self.assertIn('Instanced geometry', first['message'])
            self.assertEqual(second['format'], 'geometry')
            self.assertEqual(len(second['meshes'][0]['positions']), 3)

    def test_restoring_same_content_retains_new_revision_and_redo_state(self):
        from tempfile import TemporaryDirectory
        from editor3d_repository import EditorRepository
        with TemporaryDirectory() as directory:
            repository = EditorRepository.create(ROOT / 'examples/scene3d-contracts', Path(directory) / 'saved')
            server = EditorServer(repository)
            try:
                initial = server.snapshot()
                commands = dict(schema_version=1, commands=[dict(operation='transform', parameters=dict(
                    identifier='mesh', transform=dict(translation=[3, 0, 0], rotation=[0, 0, 0, 1], scale=[1, 1, 1])))])
                repository.apply(0, commands, 'move-1', expected_sha256=initial['sha256'])
                edited = server.snapshot()
                repository.undo(1, 'undo-1', expected_sha256=edited['sha256'])
                restored = server.snapshot()
                self.assertEqual(restored['sha256'], initial['sha256'])
                self.assertEqual(restored['revision'], 2)
                self.assertTrue(restored['redo_available'])
                self.assertFalse(restored['undo_available'])
            finally:
                server.server_close()

    def test_reload_retries_unavailable_projection_of_the_same_revision(self):
        from unittest.mock import patch
        server = EditorServer(self.repository)
        try:
            with patch('editor3d_viewer.preview_snapshot', side_effect=OSError('Preview staging unavailable')):
                unavailable = server.snapshot()
            self.assertFalse(unavailable['viewport_state']['available'])
            self.assertEqual(unavailable['viewport_state']['error']['code'], 'EDITOR3D_VIEW_PROJECTION')
            reloaded = server.snapshot()
            self.assertTrue(reloaded['viewport_state']['available'])
            self.assertEqual((reloaded['revision'], reloaded['sha256']),
                             (unavailable['revision'], unavailable['sha256']))
        finally:
            server.server_close()

    def test_native_read_interruption_preserves_the_verification_error(self):
        from unittest.mock import patch
        server = EditorServer(self.repository)
        try:
            with patch.object(self.repository, 'read_file', side_effect=OSError('Native snapshot read interrupted')):
                with self.assertRaises(RigError) as caught:
                    server.snapshot()
            self.assertEqual(caught.exception.report['code'], 'EDITOR3D_VIEW_HASH')
            self.assertTrue(server.snapshot()['viewport_state']['available'])
        finally:
            server.server_close()

    def test_corrupt_native_bytes_fail_before_preview(self):
        original = self.repository.read_file
        self.repository.read_file = lambda path, sha: original(path, sha) + b' '
        with self.assertRaises(RigError) as caught:
            preview_snapshot(self.repository, self.repository.snapshot())
        self.assertEqual(caught.exception.report['code'], 'EDITOR3D_VIEW_HASH')

    def test_repeated_textures_are_charged_before_base64_encoding(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from editor3d_components import preview_resources
        image = SimpleNamespace(mime_type='image/png', data=b'1234')
        geometry = SimpleNamespace(materials=[], images=[image], textures=[{'source': 0}] * 2)
        images, size = preview_resources(geometry, 1024)
        self.assertEqual(size, len(json.dumps(dict(materials=[], images=images), separators=(',', ':'))))
        with patch('editor3d_components.base64.b64encode') as encode, self.assertRaises(RigError) as error:
            preview_resources(geometry, size - 1)
        self.assertEqual(error.exception.report['code'], 'EDITOR3D_VIEW_LIMIT')
        encode.assert_not_called()

    def test_preview_size_is_bounded_before_any_read(self):
        value = self.repository.snapshot()
        next(iter(value['inventory'].values()))['bytes'] = 65 * 1024 * 1024
        self.repository.read_file = lambda *args: self.fail('Oversize snapshot read bytes')
        with self.assertRaises(RigError):
            preview_snapshot(self.repository, value)

    def test_unrepresentable_exposure_is_rejected_before_read(self):
        value = self.repository.snapshot()
        value['scene']['world']['exposure'] = 1000
        self.repository.read_file = lambda *args: self.fail('Unsupported exposure read bytes')
        with self.assertRaises(RigError) as error:
            preview_snapshot(self.repository, value)
        self.assertEqual(error.exception.report['code'], 'EDITOR3D_VIEW_EXPOSURE')

    def test_upstream_transform_controls_is_pinned(self):
        manifest = json.loads((ROOT / 'assets/editor3d/vendor.json').read_text())
        for item in manifest['files']:
            path = ROOT / 'assets/editor3d' / item['path']
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), item['sha256'])
        self.assertEqual(manifest['version'], '0.180.0')


class EditorHttpTests(unittest.TestCase):
    def setUp(self):
        self.server = EditorServer(NativeReadRepository())
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f'http://127.0.0.1:{self.server.server_port}'

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def fetch(self, route, *, token=True, headers=None, data=None):
        all_headers = dict(headers or {})
        if token:
            all_headers['Authorization'] = 'Bearer ' + self.server.token
        request = Request(self.base + route, headers=all_headers, data=data)
        return urlopen(request, timeout=10)

    def test_stale_writes_report_the_revision_compared_under_lock(self):
        from contextlib import contextmanager
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from editor3d_repository import EditorRepository

        with TemporaryDirectory() as directory:
            repo = EditorRepository.create(ROOT / 'examples/scene3d-contracts', Path(directory) / 'saved',
                                           identifier='shared-scene')
            self.server.repository = repo
            with self.fetch('/api/snapshot') as response:
                base = json.load(response)
            other = EditorRepository(repo.root)
            commands = dict(schema_version=1, commands=[dict(operation='configure-world',
                parameters=dict(properties=dict(exposure=1)))])
            current = other.apply(0, commands, 'first')
            writer = repo._writer

            @contextmanager
            def advance_after_unlock():
                try:
                    with writer():
                        yield
                finally:
                    # A later HEAD lookup would now report a different revision.
                    other.undo(1, 'second')

            for route in ('commands', 'undo', 'redo'):
                body = dict(expected_revision=base['revision'], expected_sha256=base['sha256'],
                            transaction_id='stale-' + route)
                if route == 'commands':
                    body['commands'] = commands
                if route == 'redo':
                    body.update(expected_revision=current['revision'], expected_sha256='0' * 64)
                with self.subTest(route=route):
                    with patch.object(repo, '_writer', advance_after_unlock if route == 'commands' else writer), \
                            self.assertRaises(HTTPError) as caught:
                        self.fetch('/api/' + route, data=json.dumps(body).encode(),
                                   headers={'Content-Type': 'application/json'})
                    self.assertEqual(caught.exception.code, 409)
                    error = json.load(caught.exception)['error']
                    self.assertEqual(error['code'], 'EDITOR3D_STALE')
                    self.assertEqual(error.get('current'), dict(repository_id='shared-scene',
                                     revision=current['revision'], sha256=current['sha256']))
                current = other.snapshot()
            self.assertEqual(current['revision'], 2)

    def test_mutations_require_exact_hash_before_dispatch(self):
        from editor3d_repository import EditorRepository
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            repository = EditorRepository.create(ROOT / 'examples/scene3d-contracts', Path(directory) / 'saved')
            self.server.repository = repository
            commands = dict(schema_version=1, commands=[dict(operation='configure-world',
                parameters=dict(properties=dict(exposure=1)))])
            for route in ('commands', 'undo', 'redo'):
                before = repository.snapshot()
                for digest in (None, 42, 'A' * 64, 'a' * 63, 'g' * 64, 'a' * 64 + '\n'):
                    request = dict(expected_revision=before['revision'], expected_sha256=digest, transaction_id=route)
                    if route == 'commands':
                        request['commands'] = commands
                    with self.subTest(route=route, digest=digest), self.assertRaises(HTTPError) as caught:
                        self.fetch('/api/' + route, data=json.dumps(request).encode(),
                                   headers={'Content-Type': 'application/json'})
                    self.assertEqual(json.load(caught.exception)['error']['code'], 'EDITOR3D_VIEW_FIELDS')
                self.assertEqual(repository.snapshot(), before)
                if route == 'commands':
                    repository.apply(0, commands, 'edit')
                elif route == 'undo':
                    repository.undo(1, 'back')

    def test_snapshot_rejects_replacement_on_reload_and_cache_hit(self):
        from editor3d_repository import EditorRepository
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / 'saved'
            repo = EditorRepository.create(ROOT / 'examples/scene3d-contracts', root)
            self.server.repository = repo
            original = repo.snapshot()
            with self.fetch('/api/snapshot') as response:
                self.assertTrue(json.load(response)['viewport_state']['available'])
            root.rename(base / 'original')
            source = versioned_repository(base / 'native')
            replacement = EditorRepository.create(source.root, root)
            self.assertNotEqual(original['sha256'], replacement.snapshot()['sha256'])
            with self.assertRaises(HTTPError) as caught:
                self.fetch('/api/snapshot')
            self.assertEqual(json.load(caught.exception)['error']['code'], 'EDITOR3D_PATH')
            with self.assertRaises(RigError) as cached:
                self.server.snapshot(original)
            self.assertEqual(cached.exception.report['code'], 'EDITOR3D_PATH')

    def test_snapshot_keeps_native_io_paths_private(self):
        from editor3d_repository import EditorRepository
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        with TemporaryDirectory() as directory:
            repo = EditorRepository.create(ROOT / 'examples/scene3d-contracts', Path(directory) / 'saved')
            self.server.repository = repo
            original = os.open
            def deny(path, *args, **kwargs):
                if Path(path).name == 'triangle.obj':
                    raise PermissionError(str(path))
                return original(path, *args, **kwargs)
            with patch('os.open', side_effect=deny):
                with self.assertRaises(RigError) as caught:
                    repo.snapshot()
                self.assertEqual(caught.exception.report['code'], 'EDITOR3D_FILE')
                self.assertNotIn(directory, str(caught.exception))
                with self.assertRaises(HTTPError) as response:
                    self.fetch('/api/snapshot')
                self.assertNotIn(Path(directory).name, str(json.load(response.exception)))
            for error in (OSError(directory), RigError('EDITOR3D_FILE', directory, asset=directory)):
                with patch.object(repo, 'snapshot', side_effect=error), self.assertRaises(HTTPError) as response:
                    self.fetch('/api/snapshot')
                self.assertNotIn(Path(directory).name, str(json.load(response.exception)))

    def test_actual_http_snapshot_and_offline_assets(self):
        with self.fetch('/api/snapshot') as response:
            snapshot = json.load(response)
        self.assertEqual(snapshot['viewport_assets'][asset_identity(snapshot['scene']['nodes'][1]['asset'])]['format'], 'geometry')
        for path in ('/', '/editor/editor.js', '/editor/TransformControls.js', '/vendor/build/three.module.min.js'):
            with self.fetch(path, token=False) as response:
                self.assertEqual(response.status, 200)
                self.assertIn("object-src 'none'", response.headers['Content-Security-Policy'])
                self.assertEqual(response.headers['X-Content-Type-Options'], 'nosniff')

    def test_shared_glb_budget_stops_encoding_and_acknowledges_saved_revision(self):
        import base64
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from editor3d_repository import EditorRepository

        with TemporaryDirectory() as directory:
            payload = (ROOT / 'examples/rig-3d/demo-humanoid-input.glb').read_bytes()
            source = versioned_repository(Path(directory) / 'source', shared_glb=payload)
            repo = EditorRepository.create(source.root, Path(directory) / 'saved')
            self.server.repository = repo
            body = dict(expected_revision=0, expected_sha256=repo.snapshot()['sha256'], transaction_id='edit',
                        commands=dict(schema_version=1, commands=[dict(operation='configure-world',
                            parameters=dict(properties=dict(exposure=1)))]))
            # Both manifests point at one native file. Only one encoded copy fits.
            with patch('editor3d_viewer.MAX_ENCODED_PREVIEW_BYTES', 2 * len(payload)), \
                 patch('editor3d_viewer.base64.b64encode', wraps=base64.b64encode) as encode:
                with self.fetch('/api/commands', headers={'Content-Type': 'application/json'},
                                data=json.dumps(body).encode()) as response:
                    edited = json.load(response)
                self.assertEqual(encode.call_count, 1)
                self.assertEqual(edited['viewport_state']['error']['code'], 'EDITOR3D_VIEW_LIMIT')
                self.assertTrue(edited['undo_available'])
                saved = EditorRepository(repo.root).snapshot()
                self.assertEqual((edited['revision'], edited['sha256']), (1, saved['sha256']))
                with self.fetch('/api/snapshot') as response:
                    self.assertEqual(json.load(response), edited)
            with self.fetch('/api/snapshot') as response:
                assets = json.load(response)['viewport_assets']
            self.assertEqual(len(assets), 2)
            self.assertTrue(all(asset['format'] == 'glb' for asset in assets.values()))

    def test_saved_edit_acknowledged_when_exposure_exceeds_preview_range(self):
        from tempfile import TemporaryDirectory
        from editor3d_repository import EditorRepository

        def snapshot():
            with self.fetch('/api/snapshot') as response:
                return json.load(response)

        def mutate(route, base, transaction_id, **fields):
            request = dict(expected_revision=base['revision'], expected_sha256=base['sha256'],
                           transaction_id=transaction_id, **fields)
            with self.fetch('/api/' + route, headers={'Content-Type': 'application/json'},
                            data=json.dumps(request).encode()) as response:
                self.assertEqual(response.status, 200)
                return json.load(response)

        source = ROOT / 'examples/scene3d-contracts'
        with TemporaryDirectory() as directory:
            repository = EditorRepository.create(source, Path(directory) / 'saved')
            self.server.repository = repository
            before = snapshot()
            commands = dict(schema_version=1, commands=[dict(operation='configure-world',
                parameters=dict(properties=dict(exposure=21)))])
            edited = mutate('commands', before, 'high-exposure', commands=commands)
            native = EditorRepository(repository.root).snapshot()
            self.assertEqual(native['scene']['world']['exposure'], 21)
            self.assertEqual((edited['revision'], edited['sha256']), (native['revision'], native['sha256']))
            self.assertTrue(edited['undo_available'])
            state = edited['viewport_state']
            self.assertFalse(state['available'])
            self.assertEqual((state['revision'], state['sha256']), (edited['revision'], edited['sha256']))
            self.assertEqual(state['error']['code'], 'EDITOR3D_VIEW_EXPOSURE')
            self.assertEqual(snapshot(), edited)

            restored = mutate('undo', edited, 'undo-exposure')
            self.assertTrue(restored['viewport_state']['available'])
            self.assertTrue(restored['redo_available'])
            self.assertEqual(restored['sha256'], before['sha256'])
            replayed = mutate('commands', before, 'high-exposure', commands=commands)
            self.assertEqual(replayed, edited)
            self.assertEqual(snapshot(), restored)
            self.assertEqual(len(repository.history()), 3)
            redone = mutate('redo', restored, 'redo-exposure')
            self.assertEqual(redone['sha256'], edited['sha256'])
            self.assertEqual(redone['revision'], 3)
            self.assertFalse(redone['viewport_state']['available'])
            newest = mutate('undo', redone, 'undo-again')
            # Exercise a fresh cache so old history controls must come from
            # the acknowledged revision even with a newer HEAD on disk.
            with self.server.cache_lock:
                self.server.cache.clear()
            self.assertEqual(mutate('undo', edited, 'undo-exposure'), restored)
            self.assertEqual(mutate('redo', restored, 'redo-exposure'), redone)
            self.assertEqual(snapshot(), newest)

    def test_auth_origin_and_static_path_boundaries(self):
        for route, options in (
            ('/api/snapshot', dict(token=False)),
            ('/api/snapshot', dict(token=False, headers={'Authorization': 'Bearer wrong'})),
            ('/api/snapshot', dict(headers={'Origin': 'https://evil.invalid'})),
            ('/api/snapshot', dict(headers={'Host': 'evil.invalid'})),
            ('/editor/../../scripts/editor3d_viewer.py', {}),
            ('/vendor/../index.html', {}),
            ('/api/snapshot?token=secret', {}),
        ):
            with self.subTest(route=route, options=options), self.assertRaises(HTTPError):
                self.fetch(route, **options)

    def test_uploads_are_opaque_bound_and_preserve_original_bytes(self):
        payload = b'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n'
        with self.fetch('/api/uploads', data=payload, headers={
            'Content-Type':'application/octet-stream', 'X-Filename':'triangle.obj'}) as response:
            receipt=json.load(response)
        self.assertEqual(receipt['sha256'],hashlib.sha256(payload).hexdigest())
        path=self.server.upload_path(receipt['upload_id'])
        self.assertEqual(path.read_bytes(),payload)
        path.write_bytes(payload+b'changed')
        with self.assertRaises(RigError):self.server.upload_path(receipt['upload_id'])
        for name in ('dir/source.obj','../source.obj','%2e%2e%2fsource.obj','C:%5csource.obj'):
            with self.subTest(name=name),self.assertRaises(HTTPError):
                self.fetch('/api/uploads',data=payload,headers={'Content-Type':'application/octet-stream','X-Filename':name})

    def test_body_encoding_and_unexpected_fields_fail_before_mutation(self):
        for data, headers in ((b'{}', {'Content-Type': 'text/plain'}),
                              ('{}'.encode('utf-16'), {'Content-Type': 'application/json'}),
                              (b'{"unexpected":true}', {'Content-Type': 'application/json'})):
            with self.subTest(data=data), self.assertRaises(HTTPError):
                self.fetch('/api/commands', data=data, headers=headers)


@unittest.skipUnless(os.environ.get('HATCH_EDITOR_BROWSER_TEST') == '1', 'Enable actual editor browser acceptance explicitly.')
class EditorBrowserTests(EditorHttpTests):
    def test_two_native_asset_versions_render_distinct_meshes(self):
        from tempfile import TemporaryDirectory
        from playwright.sync_api import sync_playwright
        from browser_runtime import launch_chromium
        with TemporaryDirectory() as directory:
            self.server.repository = versioned_repository(Path(directory) / 'native')
            with sync_playwright() as runtime:
                browser = launch_chromium(runtime)
                try:
                    page = browser.new_page(viewport={'width': 1400, 'height': 900})
                    page.goto(self.server.url)
                    page.wait_for_function('() => window.editorReady === true')
                    widths = page.evaluate("""() => ['mesh', 'mesh2'].map(id => {
                        const object = window.hatchEditor.objects.get(id);
                        let maximum = 0;
                        object.traverse(child => {
                            if (child.geometry) {
                                child.geometry.computeBoundingBox();
                                maximum = Math.max(maximum, child.geometry.boundingBox.max.x);
                            }
                        });
                        return maximum;
                    })""")
                    self.assertEqual(widths, [1, 2])
                    self.assertEqual(page.evaluate('() => window.hatchEditor.errors'), [])
                finally:
                    browser.close()

    def test_real_webgl_geometry_selection_and_navigation(self):
        from playwright.sync_api import sync_playwright
        from browser_runtime import launch_chromium
        with sync_playwright() as runtime:
            browser = launch_chromium(runtime)
            try:
                page = browser.new_page(viewport={'width': 1400, 'height': 900})
                errors = []
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.goto(self.server.url)
                page.wait_for_function('() => window.editorReady === true')
                # The scene is installed before requestAnimationFrame draws it.
                page.wait_for_function('() => window.hatchEditor.renderer.info.render.calls > 0')
                self.assertGreater(page.evaluate('() => window.hatchEditor.renderer.info.render.calls'), 0)
                page.locator('[data-id="mesh"]').click()
                self.assertEqual(page.evaluate('() => window.hatchEditor.selection'), ['mesh'])
                self.assertEqual(page.get_by_label('translation X', exact=True).input_value(), '2')
                for view in ('top', 'left', 'front', 'perspective'):
                    page.select_option('#view', view)
                    page.wait_for_timeout(50)
                    self.assertEqual(page.locator('#view-label').inner_text(), view)
                page.select_option('#shading', 'wireframe')
                page.get_by_label('axes overlay').uncheck()
                page.get_by_label('Filter scene objects').fill('mesh')
                self.assertEqual(page.locator('#outliner button').count(), 1)
                self.assertEqual(errors, [])
                self.assertEqual(page.evaluate('() => window.hatchEditor.errors'), [])
            finally:
                browser.close()


@unittest.skipUnless(os.environ.get('HATCH_EDITOR_BROWSER_TEST') == '1', 'Enable actual editor browser acceptance explicitly.')
class EditorPersistentBrowserTests(unittest.TestCase):
    def test_offline_drag_restores_acknowledged_viewport_and_inspector(self):
        from tempfile import TemporaryDirectory
        from editor3d_repository import EditorRepository
        from playwright.sync_api import sync_playwright, expect
        from browser_runtime import launch_chromium

        with TemporaryDirectory() as directory:
            repository = EditorRepository.create(ROOT / 'examples/scene3d-contracts', Path(directory) / 'saved')
            before = repository.snapshot()
            with EditorServer(repository) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    with sync_playwright() as runtime:
                        browser = launch_chromium(runtime)
                        try:
                            page = browser.new_page(viewport={'width': 1400, 'height': 900})
                            errors = []
                            page.on('pageerror', lambda error: errors.append(str(error)))
                            page.goto(server.url)
                            page.wait_for_function('() => window.editorReady')
                            page.locator('[data-id="mesh"]').click()
                            x = page.get_by_label('translation X', exact=True)
                            position = "window.hatchEditor.objects.get('mesh').position.x"
                            original = page.evaluate(position)
                            methods = []

                            def disconnect(route):
                                methods.append(route.request.method)
                                route.abort('internetdisconnected')

                            page.route('**/api/**', disconnect)
                            page.evaluate("""() => {
                                const {gizmo, objects} = window.hatchEditor;
                                gizmo.dispatchEvent({type: 'dragging-changed', value: true});
                                const mesh = objects.get('mesh');
                                mesh.position.x += 5;
                                mesh.updateMatrixWorld(true);
                                gizmo.dispatchEvent({type: 'objectChange'});
                            }""")
                            self.assertEqual(page.evaluate(position), original + 5)
                            page.evaluate("""window.hatchEditor.gizmo.dispatchEvent(
                                {type: 'dragging-changed', value: false})""")
                            expect(page.locator('#status')).to_have_text('Showing last acknowledged revision 0.')
                            expect(x).to_be_enabled()
                            self.assertEqual(page.evaluate(position), original)
                            self.assertEqual(float(x.input_value()), original)
                            self.assertEqual(repository.snapshot(), before)
                            self.assertEqual(methods, ['POST', 'GET'])
                            self.assertEqual(errors, [])
                        finally:
                            browser.close()
                finally:
                    server.shutdown()
                    thread.join(timeout=5)

    def test_pending_and_consecutive_numeric_edits_preserve_control_state(self):
        from tempfile import TemporaryDirectory
        from editor3d_repository import EditorRepository
        from playwright.sync_api import sync_playwright, expect
        from browser_runtime import launch_chromium
        with TemporaryDirectory() as directory:
            repository = EditorRepository.create(ROOT / 'examples/scene3d-contracts', Path(directory) / 'saved')
            server = EditorServer(repository)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with sync_playwright() as runtime:
                    browser = launch_chromium(runtime)
                    try:
                        page = browser.new_page(viewport={'width': 1400, 'height': 900})
                        page.goto(server.url)
                        page.wait_for_function('() => window.editorReady === true')
                        page.locator('[data-id="mesh"]').click()
                        pending = []
                        page.route('**/api/commands', lambda route: pending.append(route))
                        x = page.get_by_label('translation X', exact=True)
                        y = page.get_by_label('translation Y', exact=True)
                        x.fill('3'); x.press('Tab')
                        page.wait_for_timeout(100)
                        self.assertEqual(len(pending), 1)
                        self.assertTrue(x.is_disabled())
                        self.assertTrue(y.is_disabled())
                        self.assertTrue(page.locator('#undo').is_disabled())
                        self.assertTrue(page.locator('#group').is_disabled())
                        self.assertFalse(page.locator('[data-id="mesh"]').evaluate('(node) => node.draggable'))
                        page.locator('body').focus()
                        page.keyboard.press('ArrowRight')
                        self.assertIn('retry this edit', page.locator('#status').inner_text())
                        pending.pop().continue_()
                        page.unroute('**/api/commands')
                        page.wait_for_function('() => window.hatchEditor.snapshot.revision === 1')
                        expect(y).to_be_enabled()
                        expect(page.locator('#group')).to_be_enabled()
                        y.fill('1'); y.press('Tab')
                        page.wait_for_function('() => window.hatchEditor.snapshot.revision === 2')
                        expect(x).to_be_enabled()
                        saved = EditorRepository(repository.root).snapshot()
                        self.assertEqual(next(n for n in saved['scene']['nodes'] if n['id'] == 'mesh')['transform']['translation'], [3, 1, 0])
                        page.click('#undo')
                        page.wait_for_function('() => window.hatchEditor.snapshot.revision === 3')
                        expect(y).to_be_enabled()
                        self.assertEqual(y.input_value(), '0')
                        page.click('#redo')
                        page.wait_for_function('() => window.hatchEditor.snapshot.revision === 4')
                        expect(y).to_be_enabled()
                        self.assertEqual(y.input_value(), '1')
                    finally:
                        browser.close()
            finally:
                server.shutdown(); server.server_close(); thread.join(timeout=5)

    def test_mixed_axis_rotation_and_history_conflicts_in_two_windows(self):
        from math import pi
        from tempfile import TemporaryDirectory
        from editor3d_repository import EditorRepository
        from editor3d_adapters import euler_to_quaternion
        from playwright.sync_api import sync_playwright, expect
        from browser_runtime import launch_chromium

        with TemporaryDirectory() as directory, sync_playwright() as runtime:
            repo = EditorRepository.create(ROOT / 'examples/scene3d-contracts', Path(directory) / 'saved')
            with EditorServer(repo) as server:
                browser = launch_chromium(runtime)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    def open_window():
                        page = browser.new_page(viewport={'width': 1400, 'height': 900})
                        page.goto(server.url)
                        page.wait_for_function('() => window.editorReady === true')
                        page.locator('[data-id="mesh"]').click()
                        return page

                    def edit(page, axis, revision):
                        field = page.get_by_label('rotation ' + axis, exact=True)
                        field.fill('90')
                        field.press('Tab')
                        expect(page.locator('#status')).to_have_text(f'Saved revision {revision}')

                    first = open_window()
                    edit(first, 'X', 1)
                    other = open_window()
                    edit(first, 'Z', 2)
                    expected = euler_to_quaternion([pi / 2, 0, pi / 2])
                    for repository in (repo, EditorRepository(repo.root)):
                        mesh = next(n for n in repository.snapshot()['scene']['nodes'] if n['id'] == 'mesh')
                        for actual, target in zip(mesh['transform']['rotation'], expected, strict=True):
                            self.assertAlmostEqual(actual, target)
                    other.click('#undo')
                    expect(other.locator('#diagnostic')).to_contain_text('Reload and reapply')
                    self.assertEqual(other.evaluate('window.hatchEditor.snapshot.revision'), 2)
                    for page in (other, open_window()):
                        for axis, angle in zip('XYZ', ('90', '0', '90')):
                            expect(page.get_by_label('rotation ' + axis, exact=True)).to_have_value(angle)
                    other.click('#undo')
                    other.wait_for_function('() => window.hatchEditor.snapshot.revision === 3')
                    expect(other.locator('#redo')).to_be_enabled()
                    first.click('#refresh')
                    first.wait_for_function('() => window.hatchEditor.snapshot.revision === 3')
                    first.click('#redo')
                    first.wait_for_function('() => window.hatchEditor.snapshot.revision === 4')
                    other.route('**/api/snapshot', lambda route: route.abort())
                    other.click('#redo')
                    expect(other.locator('#diagnostic')).to_contain_text('Could not refresh')
                    expect(other.locator('#diagnostic')).to_contain_text('Reload and reapply')
                    other.unroute('**/api/snapshot')
                    other.click('#redo')
                    expect(other.locator('#redo')).to_be_disabled()
                    other.wait_for_function('() => window.hatchEditor.snapshot.revision === 4')
                    self.assertEqual(repo.snapshot()['revision'], 4)
                finally:
                    browser.close()
                    server.shutdown()
                    thread.join(timeout=5)

    def test_numeric_group_undo_redo_and_reopen_are_real_native_edits(self):
        from tempfile import TemporaryDirectory
        from editor3d_repository import EditorRepository
        from playwright.sync_api import sync_playwright
        from browser_runtime import launch_chromium
        with TemporaryDirectory() as directory:
            repository = EditorRepository.create(ROOT / 'examples/scene3d-contracts', Path(directory) / 'saved')
            server = EditorServer(repository)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with sync_playwright() as runtime:
                    browser = launch_chromium(runtime)
                    try:
                        page = browser.new_page(viewport={'width': 1400, 'height': 900})
                        errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
                        page.goto(server.url)
                        page.wait_for_function('() => window.editorReady === true')
                        page.locator('[data-id="mesh"]').click()
                        page.get_by_label('translation X',exact=True).fill('3')
                        page.get_by_label('translation X',exact=True).press('Tab')
                        page.wait_for_function('() => window.hatchEditor.snapshot.revision === 1')
                        saved=EditorRepository(repository.root).snapshot()
                        self.assertEqual(next(n for n in saved['scene']['nodes'] if n['id']=='mesh')['transform']['translation'],[3,0,0])
                        page.click('#undo')
                        page.wait_for_function('() => window.hatchEditor.snapshot.revision === 2')
                        self.assertEqual(page.get_by_label('translation X',exact=True).input_value(),'2')
                        page.click('#redo')
                        page.wait_for_function('() => window.hatchEditor.snapshot.revision === 3')
                        self.assertEqual(page.get_by_label('translation X',exact=True).input_value(),'3')
                        page.click('#group')
                        page.wait_for_function('() => window.hatchEditor.snapshot.revision === 4')
                        saved=EditorRepository(repository.root).snapshot()
                        node=next(n for n in saved['scene']['nodes'] if n['id']=='mesh')
                        self.assertTrue(node['parent'].startswith('group-'))
                        # The app strips the bearer fragment; navigating to the same
                        # path with a fragment is only an in-document navigation.
                        page.goto('about:blank')
                        page.goto(server.url)
                        page.wait_for_function('() => window.editorReady === true && window.hatchEditor.snapshot.revision === 4')
                        page.locator('[data-id="mesh"]').click()
                        self.assertEqual(page.get_by_label('translation X',exact=True).input_value(),'3')
                        self.assertIn('Loaded saved revision 4',page.locator('#status').inner_text())
                        self.assertEqual(errors,[])
                        self.assertEqual(page.evaluate('() => window.hatchEditor.errors'),[])
                    finally:
                        browser.close()
            finally:
                server.shutdown();server.server_close();thread.join(timeout=5)
