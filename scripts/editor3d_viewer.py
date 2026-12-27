"""Authenticated local WebGL editor transport over an authoritative repository.

The repository owns every mutation and native scene validation. This bridge only
serves verified snapshot resources and turns supported native geometry into a
bounded preview. WebGL output is not represented as an offline render.
"""
from __future__ import annotations
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import mimetypes
from pathlib import Path
import re
import secrets
import stat
import uuid
import tempfile
import threading
import time
from urllib.parse import urlsplit, unquote

from editor3d_repository import EditorRepository, StaleRevision
from rig_errors import RigError, decode_json, require, safe_path

MAX_BODY = 4 * 1024 * 1024
MAX_PREVIEW_BYTES = 64 * 1024 * 1024
MAX_ENCODED_PREVIEW_BYTES = 3 * MAX_PREVIEW_BYTES
MAX_PREVIEW_VERTICES = 500_000
MAX_PREVIEW_DECODED_VERTICES = 500_000
MAX_COMPONENT_RESOURCE_BYTES = 64 * 1024 * 1024
ROOT = Path(__file__).resolve().parents[1]


def _public_error(error):
    if isinstance(error, RigError):
        code = error.report['code']
        message = error.report['message']
        if re.search(r'(?<!\w)/', message) or '\\' in message or isinstance(error.__cause__, OSError):
            message = 'Could not access or validate editor data.'
        report = dict(code=code, message=message)
        if isinstance(error, StaleRevision):
            report['current'] = error.current
        return report
    return dict(code='EDITOR3D_VIEW_INPUT', message='Could not process the editor request.')


def asset_identity(reference):
    """Exact immutable native reference used by both producer and browser."""
    return json.dumps([reference['id'], reference['version'], reference['path'],
                       reference['sha256']], ensure_ascii=False, separators=(',', ':'))


def preview_snapshot(repository, snapshot):
    """Bind a real viewport payload to an immutable native repository snapshot."""
    from editor3d_components import base64_size, preview_resources, project_components
    from rig_import import load_character_model
    from rig_contracts import DEFAULT_LIMITS
    result = dict(snapshot)
    # No absolute filesystem roots or private repository internals reach a browser.
    result.pop('root', None)
    assets = {}
    scene = snapshot['scene']
    require(-20 <= scene['world']['exposure'] <= 20, 'EDITOR3D_VIEW_EXPOSURE',
            'WebGL preview exposure is supported from -20 to +20 stops.')
    require(len(scene['nodes']) <= 1000, 'EDITOR3D_VIEW_LIMIT',
            'The interactive preview supports at most 1,000 scene nodes.')
    # Inventory counts unique paths. The response repeats resources for each
    # referenced manifest, so reserve their encoded bytes separately.
    remaining = MAX_ENCODED_PREVIEW_BYTES
    projected_vertices = 0
    decoded_vertices = 0
    inventory = snapshot['inventory']
    total = sum(item['bytes'] for item in inventory.values())
    require(total <= MAX_PREVIEW_BYTES, 'EDITOR3D_VIEW_LIMIT',
            'Snapshot exceeds the 64 MiB WebGL preview budget.')
    with tempfile.TemporaryDirectory(prefix='hatch-editor-preview-') as temporary:
        root = Path(temporary).resolve()
        for name, entry in inventory.items():
            try:
                payload = repository.read_file(name, snapshot['sha256'])
            except RigError:
                raise
            except (OSError, ValueError, TypeError) as error:
                raise RigError('EDITOR3D_VIEW_HASH', 'Could not read exact native snapshot bytes.') from error
            require(isinstance(payload, bytes) and len(payload) == entry['bytes'] and
                    hashlib.sha256(payload).hexdigest() == entry['sha256'],
                    'EDITOR3D_VIEW_HASH', 'Native snapshot bytes changed.')
            path = safe_path(root, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        for document_path, document in snapshot['documents'].items():
            if document.get('kind') != 'scene3d-asset':
                continue
            identifier = asset_identity(dict(id=document['id'], version=document['version'],
                path=document_path, sha256=inventory[document_path]['sha256']))
            instances = sum(asset_identity(node['asset']) == identifier
                            for node in scene['nodes'] if node.get('asset') and
                            'source_component' not in node.get('metadata', {}))
            if not instances:
                continue
            path = safe_path(root, document['content']['path'], exists=True)
            try:
                require(path.suffix.lower() in ('.obj', '.glb'), 'EDITOR3D_VIEW_FORMAT',
                        'Preview currently supports verified GLB and OBJ geometry.')
                limits = dict(DEFAULT_LIMITS)
                require(decoded_vertices < MAX_PREVIEW_DECODED_VERTICES, 'EDITOR3D_VIEW_LIMIT', 'Decoded geometry exceeds the viewport budget.')
                limits['vertices'] = min(limits['vertices'], MAX_PREVIEW_VERTICES, MAX_PREVIEW_DECODED_VERTICES-decoded_vertices)
                imported = load_character_model(path, limits=limits)
                vertex_count = imported.geometry.vertex_count
                decoded_vertices += vertex_count
                instance_vertices = vertex_count * instances
                require(projected_vertices + instance_vertices <= MAX_PREVIEW_VERTICES, 'EDITOR3D_VIEW_LIMIT',
                        'Instanced geometry exceeds the 500,000-vertex viewport budget.')
                for dependency in imported.source_files:
                    relative = Path(dependency).resolve().relative_to(root).as_posix()
                    require(relative in inventory, 'EDITOR3D_VIEW_DEPENDENCY',
                            'Geometry contains a dependency outside the verified snapshot.')
                if path.suffix.lower() == '.glb':
                    # GLB loading remains embedded-only in the browser; external
                    # dependencies require conversion by the authoritative importer.
                    require(len(imported.source_files) == 1, 'EDITOR3D_VIEW_DEPENDENCY',
                            'Embed external GLB resources before browser preview.')
            except (RigError, ValueError, OSError) as error:
                assets[identifier] = dict(format='unavailable', message=_public_error(error)['message'])
                continue

            if path.suffix.lower() == '.glb':
                remaining -= base64_size(inventory[document['content']['path']]['bytes'])
                require(remaining >= 0, 'EDITOR3D_VIEW_LIMIT', 'Encoded preview exceeds its budget.')
                assets[identifier] = dict(format='glb', data=base64.b64encode(path.read_bytes()).decode('ascii'))
            else:
                geometry = imported.geometry
                images, size = preview_resources(geometry, remaining)
                remaining -= size
                meshes = []
                for mesh in geometry.meshes:
                    meshes.append(dict(id=mesh.id, name=mesh.name, positions=mesh.positions.tolist(),
                        triangles=mesh.triangles.tolist(), material=mesh.material,
                        normals=mesh.attributes.get('NORMAL').tolist() if 'NORMAL' in mesh.attributes else None,
                        uv=mesh.attributes.get('TEXCOORD_0').tolist() if 'TEXCOORD_0' in mesh.attributes else None))
                assets[identifier] = dict(format='geometry', meshes=meshes,
                                         materials=geometry.materials, images=images)
            projected_vertices += instance_vertices
        components, _ = project_components(root, snapshot, max_vertices=MAX_PREVIEW_VERTICES-projected_vertices,
            max_resource_bytes=min(remaining, MAX_COMPONENT_RESOURCE_BYTES),
            max_decoded_vertices=MAX_PREVIEW_DECODED_VERTICES-decoded_vertices)
        from editor3d_state import project_editor_state
        try:
            result['viewport_state'] = project_editor_state(snapshot, root)
        except RigError as error:
            result['viewport_state'] = dict(schema_version=1, available=False, revision=snapshot['revision'],
                sha256=snapshot['sha256'], error=_public_error(error))
    result['viewport_nodes'] = components
    result['viewport_assets'] = assets
    result['preview'] = dict(backend='three-0.180.0', offline_render=False,
                             source_sha256=snapshot['sha256'])
    # Count the complete compact ASCII JSON without building a second response.
    encoder = json.JSONEncoder(allow_nan=False, separators=(',', ':'))
    size = 0
    for chunk in encoder.iterencode(result):
        size += len(chunk)
        if size > MAX_ENCODED_PREVIEW_BYTES:
            raise RigError('EDITOR3D_VIEW_LIMIT', 'Encoded preview exceeds its budget.')
    return result


class EditorServer(HTTPServer):
    """Bounded loopback HTTP service; the supplied repository owns transactions."""
    def __init__(self, repository, *, port=0, token=None, workers=4, routes=None):
        require(isinstance(workers, int) and 1 <= workers <= 8, 'EDITOR3D_VIEW_WORKERS', 'Use 1–8 workers.')
        self.repository = repository
        self._checkpoint_writer_guard = threading.Lock()
        self.routes = dict(routes or {})
        self.upload_directory = tempfile.TemporaryDirectory(prefix="hatch-editor-uploads-")
        self.uploads = {}
        self.upload_lock = threading.Lock()
        self.token = token or secrets.token_urlsafe(32)
        require(isinstance(self.token, str) and len(self.token) >= 24,
                'EDITOR3D_VIEW_TOKEN', 'Use a bearer token of at least 24 characters.')
        # Keep execution bounded while a browser's module burst can wait for
        # requests from its previous document to finish. At most one request
        # per execution worker may queue; excess requests receive HTTP 503.
        self.slots = threading.BoundedSemaphore(workers * 2)
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='editor-http')
        self.cache = OrderedDict()
        self.cache_lock = threading.Lock()
        self._checkpoint_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='editor-checkpoint')
        self._checkpoint_future = None
        self._checkpoint_retry_after = 0.0
        self._checkpoint_failed = False
        super().__init__(('127.0.0.1', port), EditorHandler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            try:
                # Admission has not parsed a Host, body or bearer token. Return
                # no content and spend at most 250 ms reporting overload.
                request.settimeout(.25)
                request.sendall(b'HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\nRetry-After: 1\r\nCache-Control: no-store\r\n\r\n')
            except OSError:
                pass
            finally:
                request.close()
            return
        try:
            future = self.executor.submit(self._handle, request, client_address)
            future.add_done_callback(lambda completed: self._cancel_queued(request) if completed.cancelled() else None)
        except BaseException:
            self.slots.release()
            request.close()
            raise

    def _cancel_queued(self, request):
        """An executor-cancelled request never enters _handle's finalizer."""
        try:
            self.shutdown_request(request)
        finally:
            self.slots.release()

    def _handle(self, request, client_address):
        try:
            self.finish_request(request, client_address)
        except Exception:
            self.handle_error(request, client_address)
        finally:
            self.shutdown_request(request)
            self.slots.release()

    def snapshot(self, snapshot=None):
        if snapshot is None:
            snapshot = self.repository.snapshot()
        key = (snapshot['revision'], snapshot['sha256'])
        with self.cache_lock:
            if key in self.cache:
                self.repository.check_identity()
                return self.cache[key]
            try:
                preview = preview_snapshot(self.repository, snapshot)
            except (RigError, ValueError, OSError, TypeError) as error:
                # Persisted native state still supplies the revision, even when
                # the optional WebGL projection cannot be built or encoded.
                if isinstance(error, RigError):
                    report = _public_error(error)
                    if report['code'] not in ('EDITOR3D_VIEW_LIMIT', 'EDITOR3D_VIEW_EXPOSURE'):
                        raise
                    diagnostic = dict(code=report['code'], message=report['message'])
                else:
                    diagnostic = dict(code='EDITOR3D_VIEW_PROJECTION', message='Could not build the WebGL preview.')
                self.repository.check_identity()
                return dict(revision=snapshot['revision'], sha256=snapshot['sha256'],
                            undo_available=snapshot.get('undo_available', False),
                            redo_available=snapshot.get('redo_available', False),
                            viewport_state=dict(schema_version=1, available=False, revision=snapshot['revision'],
                                                sha256=snapshot['sha256'], error=diagnostic))
            self.repository.check_identity()
            if preview['viewport_state']['available']:
                self.cache[key] = preview
                while len(self.cache) > 2:
                    self.cache.popitem(last=False)
            return preview

    def service_actions(self):
        if self._checkpoint_future is not None and not self._checkpoint_future.done():
            return
        if time.monotonic() < self._checkpoint_retry_after:
            return
        due = getattr(self.repository, 'autosave_due', None)
        if due is not None and due():
            self._checkpoint_future = self._checkpoint_executor.submit(self._write_checkpoint)

    def _write_checkpoint(self):
        # Checkpoint verification reads the native closure. Keep it off both
        # the accept loop and the bounded request pool, even with one HTTP worker.
        try:
            self.repository.autosave(_writer_guard=self._checkpoint_writer_guard)
        except (RigError, OSError) as exc:
            self._checkpoint_retry_after = time.monotonic() + 0.5
            if isinstance(exc, RigError) and exc.report['code'] == 'RIG_BUSY':
                return
            if not self._checkpoint_failed:
                logging.getLogger(__name__).warning('Editor autosave checkpoint failed and will retry: %s', exc)
            self._checkpoint_failed = True
        else:
            self._checkpoint_failed = False

    def upload_path(self, identifier):
        """Resolve a live service upload by opaque identity, never a caller path."""
        with self.upload_lock:
            require(identifier in self.uploads, 'EDITOR3D_VIEW_UPLOAD', 'Unknown upload token.')
            record = self.uploads[identifier]
        path = record['path']
        require(not path.is_symlink() and stat.S_ISREG(path.stat().st_mode),
                'EDITOR3D_VIEW_UPLOAD', 'Uploaded source is no longer a regular file.')
        payload = path.read_bytes()
        require(len(payload) == record['bytes'] and hashlib.sha256(payload).hexdigest() == record['sha256'],
                'EDITOR3D_VIEW_UPLOAD', 'Uploaded source bytes changed.')
        return path

    @property
    def url(self):
        return f'http://127.0.0.1:{self.server_port}/#{self.token}'

    def server_close(self):
        super().server_close()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self._checkpoint_executor.shutdown(wait=True, cancel_futures=True)
        self.upload_directory.cleanup()


class EditorHandler(BaseHTTPRequestHandler):
    server_version = 'HatchEditor/1'

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, *_args):
        pass

    def respond(self, status, payload, media='application/json'):
        if not isinstance(payload, bytes):
            payload = json.dumps(payload, allow_nan=False, separators=(',', ':')).encode()
        self.send_response(status)
        self.send_header('Content-Type', media)
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self' data: blob:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def checked_header(self, name, required=True):
        values = self.headers.get_all(name, [])
        require(len(values) == 1 if required else len(values) <= 1,
                'EDITOR3D_VIEW_HEADER', 'Missing or duplicate ' + name + ' header.')
        return values[0] if values else None

    def body(self):
        require(self.checked_header('Content-Type').split(';')[0].strip().lower() == 'application/json',
                'EDITOR3D_VIEW_CONTENT_TYPE', 'Use application/json.')
        require(self.headers.get('Transfer-Encoding') is None, 'EDITOR3D_VIEW_BODY', 'Chunked bodies are unsupported.')
        length = self.checked_header('Content-Length')
        require(length.isascii() and length.isdigit() and 0 < int(length) <= MAX_BODY,
                'EDITOR3D_VIEW_BODY', 'Content-Length must be 1 byte to 4 MiB.')
        payload = self.rfile.read(int(length))
        require(len(payload) == int(length), 'EDITOR3D_VIEW_BODY', 'Request body was incomplete.')
        try:
            value = decode_json(payload.decode('utf-8', errors='strict'))
        except UnicodeError as exc:
            raise RigError('EDITOR3D_VIEW_BODY', 'Use UTF-8 JSON.') from exc
        require(isinstance(value, dict), 'EDITOR3D_VIEW_BODY', 'Expected a JSON object.')
        return value

    def run(self):
        try:
            origin = f'http://127.0.0.1:{self.server.server_port}'
            require(self.checked_header('Host') == origin.removeprefix('http://'),
                    'EDITOR3D_VIEW_HOST', 'Use the exact loopback service origin.')
            request_origin = self.checked_header('Origin', required=False)
            require(request_origin in (None, origin), 'EDITOR3D_VIEW_ORIGIN', 'Cross-origin requests are refused.')
            route = urlsplit(self.path)
            require(not route.query and not route.fragment, 'EDITOR3D_VIEW_PATH', 'Queries are unsupported.')
            if route.path.startswith('/api/'):
                auth = self.checked_header('Authorization')
                require(hmac.compare_digest(auth.encode('utf-8'), ('Bearer ' + self.server.token).encode('utf-8')),
                        'EDITOR3D_VIEW_AUTH', 'A valid local bearer token is required.')
                return self.api(route.path[5:])
            require(self.command == 'GET', 'EDITOR3D_VIEW_METHOD', 'Static assets are read-only.')
            if route.path in ('/', '/index.html'):
                path = ROOT / 'assets/editor3d/index.html'
            elif route.path.startswith('/editor/'):
                relative = route.path.removeprefix('/editor/')
                require(relative in ('editor.js', 'editor.css', 'TransformControls.js', 'asset-browser.js', 'inspectors.js', 'timeline.js', 'render-panel.js'), 'EDITOR3D_VIEW_PATH', 'Unknown editor asset.')
                path = ROOT / 'assets/editor3d' / relative
            elif route.path.startswith('/vendor/'):
                path = safe_path(ROOT / 'assets/rig-viewer/vendor', route.path.removeprefix('/vendor/'), exists=True)
                require(path.suffix == '.js', 'EDITOR3D_VIEW_PATH', 'Unknown vendor asset.')
            else:
                raise RigError('EDITOR3D_VIEW_PATH', 'Unknown local route.')
            payload = path.read_bytes()
            if path.name == 'index.html':
                extensions = []
                for filename, symbol, container in (('asset-browser.js','mountAssetBrowser','asset-browser'),
                        ('inspectors.js','mountInspectors','native-inspectors'),
                        ('timeline.js','mountTimeline','timeline'),('render-panel.js','mountRenderPanel','render-panel')):
                    if (ROOT / 'assets/editor3d' / filename).is_file():
                        extensions.append(f"const {{{symbol}}} = await import('/editor/{filename}'); window.hatchEditor.registerExtension({symbol}, document.getElementById('{container}'));")
                if extensions:
                    boot = "<script type='module'>await import('/editor/editor.js');" + ''.join(extensions) + "</script>"
                    payload = payload.replace(b'</body>', boot.encode() + b'</body>')
            self.respond(200, payload, mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        except (BrokenPipeError, ConnectionResetError):
            return  # The document was closed; _handle still owns all cleanup.
        except (RigError, ValueError, OSError, TypeError) as exc:
            report = _public_error(exc)
            status = 401 if report['code'] == 'EDITOR3D_VIEW_AUTH' else 409 if any(word in report['code'] for word in ('STALE', 'CONFLICT')) else 400
            self.respond(status, dict(error=report))

    def upload(self):
        require(self.checked_header('Content-Type') == 'application/octet-stream',
                'EDITOR3D_VIEW_CONTENT_TYPE', 'Upload raw bytes as application/octet-stream.')
        require(self.headers.get('Transfer-Encoding') is None, 'EDITOR3D_VIEW_BODY', 'Chunked bodies are unsupported.')
        name = unquote(self.checked_header('X-Filename'), errors='strict')
        require(name and '/' not in name and '\\' not in name,
                'EDITOR3D_VIEW_UPLOAD', 'Upload name must be a portable basename.')
        upload_root = Path(self.server.upload_directory.name).resolve(strict=True)
        safe_path(upload_root, name)
        length = self.checked_header('Content-Length')
        require(length.isascii() and length.isdigit() and 0 < int(length) <= MAX_PREVIEW_BYTES,
                'EDITOR3D_VIEW_UPLOAD', 'Upload must contain 1 byte to 64 MiB.')
        identifier = uuid.uuid4().hex
        folder = upload_root / identifier
        folder.mkdir(mode=0o700)
        path = folder / name
        digest = hashlib.sha256()
        remaining = int(length)
        try:
            with path.open('xb') as stream:
                while remaining:
                    payload = self.rfile.read(min(remaining, 1024 * 1024))
                    require(payload, 'EDITOR3D_VIEW_UPLOAD', 'Upload ended before Content-Length.')
                    stream.write(payload); digest.update(payload); remaining -= len(payload)
            record = dict(path=path, name=name, bytes=int(length), sha256=digest.hexdigest())
            with self.server.upload_lock:
                require(len(self.server.uploads) < 64, 'EDITOR3D_VIEW_UPLOAD', 'Upload count limit reached; restart the service.')
                require(sum(item['bytes'] for item in self.server.uploads.values()) + record['bytes'] <= 256*1024*1024,
                        'EDITOR3D_VIEW_UPLOAD', 'Upload storage budget reached; restart the service.')
                self.server.uploads[identifier] = record
        except BaseException:
            path.unlink(missing_ok=True)
            folder.rmdir()
            raise
        return self.respond(200, dict(upload_id=identifier, **{key:record[key] for key in ('name', 'bytes', 'sha256')}))

    def api(self, route):
        if self.command == 'POST' and route == 'uploads':
            return self.upload()
        if self.command == 'POST' and route in self.server.routes:
            return self.respond(200, self.server.routes[route](self.server, self.body()))
        if self.command == 'GET' and route == 'snapshot':
            return self.respond(200, self.server.snapshot())
        require(self.command == 'POST' and route in ('commands', 'undo', 'redo'),
                'EDITOR3D_VIEW_METHOD', 'Unsupported editor operation.')
        body = self.body()
        expected = {'expected_revision', 'expected_sha256', 'transaction_id'} | ({'commands'} if route == 'commands' else set())
        require(set(body) == expected, 'EDITOR3D_VIEW_FIELDS', 'Unexpected or missing command envelope fields.')
        require(isinstance(body['expected_sha256'], str) and re.fullmatch('[0-9a-f]{64}', body['expected_sha256']),
                'EDITOR3D_VIEW_FIELDS', 'Expected a lowercase SHA-256 digest.')
        # Only the checkpoint's short writer sections share this gate. Native
        # closure verification stays independent of new browser mutations.
        with self.server._checkpoint_writer_guard:
            if route == 'commands':
                committed = self.server.repository.apply(body['expected_revision'], body['commands'], body['transaction_id'],
                                                         expected_sha256=body['expected_sha256'], schedule_autosave=True)
            else:
                committed = getattr(self.server.repository, route)(body['expected_revision'], body['transaction_id'],
                                                                   expected_sha256=body['expected_sha256'], schedule_autosave=True)
        return self.respond(200, self.server.snapshot(committed))

    do_GET = run
    do_POST = run


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', type=Path)
    parser.add_argument('--port', type=int, default=8767)
    args = parser.parse_args(argv)
    server = EditorServer(EditorRepository(args.repository), port=args.port)
    print(json.dumps(dict(status='listening', url=server.url, host='127.0.0.1')), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
